"""Small differentiable text tower shared by the offline package tests."""

import pytest
import torch
from cscience.features.api.feature.feature_base import FeatureBase
from cscience.features.clip_text_diffusion.encoder import OpenClipEncoder
from torch import nn


class TinyTokenizer:
    sot_token_id, eot_token_id, context_length = 6, 7, 10
    all_special_ids = [0, 6, 7]
    decoder = {0: "", 1: "a", 2: "b", 3: "c", 4: "aa", 5: "\ufffd", 6: "<", 7: ">"}

    def encode(self, text):
        return [{"a": 1, "b": 2, "c": 3, "<": 6, ">": 7}[char] for char in text]

    def decode(self, ids):
        return "".join(self.decoder[i] for i in ids)

    def __call__(self, texts):
        sequences = [[6, *self.encode(text), 7] for text in texts]
        return torch.tensor([ids + [0] * (self.context_length - len(ids)) for ids in sequences])


class TinyTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding.from_pretrained(
            torch.tensor(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [-0.3, 0.2, 0.7],
                    [0.0, 0.0, 1.0],
                    [0.0, -1.0, 0.0],
                    [0.1, 0.1, 0.1],
                    [0.2, 0.0, 0.1],
                ]
            ),
            freeze=False,
        )

    def encode_text(self, ids, normalize=True):
        x = self.token_embedding(ids)
        position = torch.arange(1, ids.shape[1] + 1, device=ids.device)
        vectors = (x * position[None, :, None]).sum(1)
        return nn.functional.normalize(vectors, dim=1) if normalize else vectors


@pytest.fixture
def tiny(monkeypatch):
    # Core's feature cache is shared by every connector class in the interpreter.
    monkeypatch.setattr(FeatureBase, "_instances", {})
    encoder = OpenClipEncoder(TinyTower(), TinyTokenizer())
    monkeypatch.setattr(OpenClipEncoder, "load", lambda config: encoder)
    return encoder
