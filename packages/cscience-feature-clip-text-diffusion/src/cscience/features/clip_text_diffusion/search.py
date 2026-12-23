"""Single-token search in a frozen OpenCLIP embedding space."""

from bisect import bisect_left
from dataclasses import dataclass
from random import Random
from time import perf_counter

import torch
from torch import Tensor

from .contracts import DecodeOptions, DecodeResult, Edit
from .encoder import OpenClipEncoder


@dataclass(frozen=True, slots=True)
class Swap:
    position: int
    token: int
    gain: float | None


def start_ids(encoder: OpenClipEncoder, options: DecodeOptions) -> tuple[int, ...]:
    if options.initial_text is not None:
        ids = encoder.content(options.initial_text)
    elif options.initial_token_ids is not None:
        ids = options.initial_token_ids
    else:
        if options.length > encoder.max_length:
            raise ValueError("Requested length exceeds the tokenizer context.")
        ids = tuple(Random(options.seed).choices(encoder.vocab, k=options.length))
    if not 1 <= len(ids) <= encoder.max_length:
        raise ValueError(f"Expected 1 to {encoder.max_length} editable tokens.")
    if not encoder.valid_ids.issuperset(ids):
        raise ValueError("Start includes special or out-of-vocabulary tokens.")
    return ids


def gradient_swaps(
    encoder: OpenClipEncoder,
    content: Tensor,
    gradient: Tensor,
    count: int,
    chunk_size: int,
    excluded: set[tuple[int, int]],
) -> list[Swap]:
    """Rank over every content position and valid token, bounding the score matrix."""
    current = (gradient * encoder.lookup.weight[content].float()).sum(dim=1, keepdim=True)
    best = gradient.new_empty(0)
    indices = content.new_empty(0)
    width = len(encoder.vocab)
    blocked = [(pos, bisect_left(encoder.vocab, token)) for pos, token in excluded]
    for start in range(0, width, chunk_size):
        vocab = encoder.vocab_tensor[start : start + chunk_size]
        gains = gradient @ encoder.lookup.weight[vocab].float().T - current
        gains.masked_fill_(content[:, None] == vocab, -torch.inf)
        for pos, column in blocked:
            if start <= column < start + len(vocab):
                gains[pos, column - start] = -torch.inf
        scores, local = gains.flatten().topk(min(count, gains.numel()))
        flat = (local // len(vocab)) * width + start + local % len(vocab)
        combined = torch.cat((best, scores))
        best, keep = combined.topk(min(count, len(combined)))
        indices = torch.cat((indices, flat))[keep]

    return [
        Swap(index // width, encoder.vocab[index % width], gain)
        for index, gain in zip(indices.tolist(), best.tolist(), strict=True)
        if gain != -torch.inf
    ]


def random_swaps(
    vocab: tuple[int, ...],
    content: list[int],
    count: int,
    rng: Random,
    excluded: set[tuple[int, int]],
) -> list[Swap]:
    """Uniformly sample unique substitutions without materializing the search space."""
    width = len(vocab) - 1
    skip = [bisect_left(vocab, token) for token in content]
    size = width * len(content)
    proposals = []
    for index in rng.sample(range(size), min(size, count + len(excluded))):
        pos, column = divmod(index, width)
        token = vocab[column + (column >= skip[pos])]
        if (pos, token) not in excluded:
            proposals.append(Swap(pos, token, None))
            if len(proposals) == count:
                break
    return proposals


@dataclass
class _BestText:
    text: str | None = None
    score: float | None = None
    failures: int = 0
    changes: int = 0

    def consider(
        self, encoder: OpenClipEncoder, content: Tensor, target: Tensor, raw_scores: Tensor
    ) -> None:
        """Measure reusable queries independently, including rejected raw candidates."""
        strings, indices = [], []
        for index, row in enumerate(content.tolist()):
            try:
                text = encoder.render(row)
                if not text or "\ufffd" in text:
                    raise ValueError("Empty or undecodable byte sequence.")
                ids = encoder.content(text)
                if (
                    not ids
                    or len(ids) > encoder.max_length
                    or not encoder.valid_ids.issuperset(ids)
                ):
                    raise ValueError("Invalid round trip.")
            except (UnicodeError, ValueError, KeyError):
                self.failures += 1
                continue
            strings.append(text)
            indices.append(index)
        if not strings:
            return
        # If re-tokenization yields identical model inputs, reuse their exact score.
        # Changed sequences still go through the full text tower, including padding.
        verified = encoder.tokenizer(strings).to(encoder.device)
        changed = (verified != encoder.pack(content[indices])).any(dim=1)
        scores = raw_scores[indices]
        count = int(changed.sum())
        if count:
            self.changes += count
            scores[changed] = encoder.encode(verified[changed]) @ target
        index = int(scores.argmax())
        score = float(scores[index])
        if self.score is None or score > self.score:
            self.text, self.score = strings[index], score


@torch.no_grad()
def optimize(encoder: OpenClipEncoder, target: Tensor, options: DecodeOptions) -> DecodeResult:
    """Optimize one normalized target. Only exact raw-score improvements move the start."""
    started = perf_counter()
    initial = start_ids(encoder, options)
    current = torch.tensor(initial, device=encoder.device)
    initial_scores = encoder.encode(encoder.pack(current[None])) @ target
    raw = initial_raw = float(initial_scores[0])
    reusable = _BestText()
    reusable.consider(encoder, current[None], target, initial_scores)
    initial_score = reusable.score
    rng = Random(options.seed)
    trace = []
    excluded: set[tuple[int, int]] = set()
    iterations = evaluations = 0
    reason = "budget"

    for step in range(1, options.steps + 1):
        if options.method == "gradient":
            swaps = gradient_swaps(
                encoder,
                current,
                encoder.gradient(current, target),
                options.candidates,
                options.vocab_chunk_size,
                excluded,
            )
        else:
            swaps = random_swaps(encoder.vocab, current.tolist(), options.candidates, rng, excluded)
        if not swaps:
            reason = "exhausted"
            break

        scores = []
        for offset in range(0, len(swaps), options.batch_size):
            batch = swaps[offset : offset + options.batch_size]
            trials = current.repeat(len(batch), 1)
            trials[range(len(batch)), [s.position for s in batch]] = current.new_tensor(
                [s.token for s in batch]
            )
            scores.append(encoder.encode(encoder.pack(trials)) @ target)
            reusable.consider(encoder, trials, target, scores[-1])

        measured = torch.cat(scores)
        index = int(measured.argmax())
        swap = swaps[index]
        old = int(current[swap.position])
        score = float(measured[index])
        gain = score - raw
        iterations = step
        evaluations += len(swaps)
        if gain > 0:
            current[swap.position] = swap.token
            raw = score
            excluded.clear()
        elif not options.stop_on_plateau:
            # Continue a fixed-budget comparison without repeating the same shortlist.
            excluded.update((s.position, s.token) for s in swaps)
        if options.trace:
            trace.append(
                Edit(
                    step,
                    swap.position,
                    old,
                    swap.token,
                    swap.gain,
                    gain,
                    gain > 0,
                    raw,
                    reusable.score,
                    evaluations,
                    perf_counter() - started,
                )
            )
        if gain <= 0 and options.stop_on_plateau:
            reason = "plateau"
            break

    return DecodeResult(
        text=reusable.text,
        score=reusable.score,
        raw_token_ids=tuple(current.tolist()),
        raw_score=raw,
        initial_token_ids=initial,
        initial_raw_score=initial_raw,
        initial_score=initial_score,
        iterations=iterations,
        stop_reason=reason,
        evaluations=evaluations,
        conversion_failures=reusable.failures,
        retokenized_changes=reusable.changes,
        trace=tuple(trace),
    )
