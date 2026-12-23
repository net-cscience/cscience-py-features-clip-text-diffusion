"""Frozen text tower with the same pooling, masks and projection as Core."""

from collections.abc import Sequence
from threading import RLock

import torch
from torch import Tensor, nn

from .contracts import ClipTextDiffusionConfig


def device_for(config: ClipTextDiffusionConfig) -> torch.device:
    requested = torch.device(config.preferred_device)
    if requested.type == "cuda" and (
        not torch.cuda.is_available() or (requested.index or 0) >= torch.cuda.device_count()
    ):
        if config.force_device:
            raise RuntimeError(f"Requested device {requested} is unavailable.")
        return torch.device("cpu")
    return requested


class OpenClipEncoder:
    """Use OpenCLIP's own encode_text for both scoring and differentiation."""

    @classmethod
    def load(cls, config: ClipTextDiffusionConfig) -> "OpenClipEncoder":
        import open_clip

        device = device_for(config)
        model = open_clip.create_model(config.model_name, pretrained=config.pretrained)
        # The decoder never needs the vision tower, even for image-derived targets.
        del model.visual
        return cls(model.to(device), open_clip.get_tokenizer(config.model_name))

    def __init__(self, model: nn.Module, tokenizer) -> None:
        self.model = model.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self._lock = RLock()
        self._hf = getattr(tokenizer, "tokenizer", None)
        if self._hf is None:
            self.lookup = model.token_embedding
            self.bos, self.eos, self.pad = tokenizer.sot_token_id, tokenizer.eot_token_id, 0
            vocab = set(tokenizer.decoder).difference(tokenizer.all_special_ids)
        else:
            self.lookup = model.text.transformer.get_input_embeddings()
            self.bos, self.eos, self.pad = (
                self._hf.bos_token_id,
                self._hf.eos_token_id,
                self._hf.pad_token_id,
            )
            vocab = set(self._hf.get_vocab().values()).difference(self._hf.all_special_ids)
        self.device = self.lookup.weight.device
        self.max_length = tokenizer.context_length - 2
        self.vocab = tuple(sorted(vocab))
        if len(vocab) < 2 or min(vocab) < 0 or max(vocab) >= self.lookup.num_embeddings:
            raise ValueError("Tokenizer vocabulary does not match input embeddings.")
        self.valid_ids = frozenset(vocab)
        self.vocab_tensor = torch.tensor(self.vocab, device=self.device)
        # Probe the actual projected width. The model's transformer width can differ.
        with torch.no_grad():
            self.dimension = self.encode(tokenizer([""])).shape[1]

    def content(self, text: str) -> tuple[int, ...]:
        """Tokenize without silent truncation or structural tokens."""
        if self._hf is None:
            ids = self.tokenizer.encode(text)
        else:
            ids = self._hf.encode(self.tokenizer.clean_fn(text), add_special_tokens=False)
        return tuple(ids)

    def render(self, ids: Sequence[int]) -> str:
        if self._hf is None:
            return self.tokenizer.decode(list(ids)).strip()
        return self._hf.decode(list(ids), skip_special_tokens=False).strip()

    def pack(self, content: Tensor) -> Tensor:
        """Insert structural tokens and fixed padding around a batch of content IDs."""
        n, width = content.shape
        if not 1 <= width <= self.max_length:
            raise ValueError(f"Expected 1 to {self.max_length} editable tokens.")
        ids = content.new_full((n, self.max_length + 2), self.pad)
        ids[:, 0] = self.bos
        ids[:, 1 : width + 1] = content
        ids[:, width + 1] = self.eos
        return ids

    def encode(self, ids: Tensor) -> Tensor:
        with self._lock:
            return self.model.encode_text(ids.to(self.device), normalize=True).float()

    def encode_embeddings(self, ids: Tensor, embeddings: Tensor) -> Tensor:
        """Substitute only the lookup output so OpenCLIP still sees the original IDs."""
        with self._lock:
            hook = self.lookup.register_forward_hook(lambda module, args, output: embeddings)
            try:
                return self.encode(ids)
            finally:
                hook.remove()

    @torch.enable_grad()
    def gradient(self, content: Tensor, target: Tensor) -> Tensor:
        ids = self.pack(content[None, :])
        embeddings = self.lookup.weight[ids].detach().requires_grad_(True)
        value = self.encode_embeddings(ids, embeddings)[0].dot(target)
        (grad,) = torch.autograd.grad(value, embeddings)
        return grad[0, 1 : 1 + len(content)].float()
