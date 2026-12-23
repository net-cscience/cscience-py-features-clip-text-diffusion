from random import Random

import pytest
import torch
from cscience.features.clip_text_diffusion import DecodeOptions
from cscience.features.clip_text_diffusion.search import (
    gradient_swaps,
    optimize,
    random_swaps,
    start_ids,
)


def test_position_gradient_matches_central_differences(tiny):
    ids = torch.tensor([1, 1, 2])
    target = tiny.encode(tiny.tokenizer(["bc"]))[0]
    grad = tiny.gradient(ids, target)
    packed = tiny.pack(ids[None])
    embeddings = tiny.lookup(packed)
    eps = 0.002
    for pos in range(3):
        for channel in range(3):
            delta = torch.zeros_like(embeddings)
            delta[0, pos + 1, channel] = eps
            plus = tiny.encode_embeddings(packed, embeddings + delta)[0]
            minus = tiny.encode_embeddings(packed, embeddings - delta)[0]
            estimate = (plus - minus).dot(target) / (2 * eps)
            assert float(grad[pos, channel]) == pytest.approx(float(estimate), abs=5e-5)
    assert not torch.equal(grad[0], grad[1])
    assert not tiny.lookup._forward_hooks
    assert all(not p.requires_grad and p.grad is None for p in tiny.model.parameters())


@pytest.mark.parametrize("chunk_size", [1, 2, 17])
def test_chunked_shortlist_and_full_rescoring(tiny, chunk_size):
    ids = torch.tensor([1, 1, 2])
    target = tiny.encode(tiny.tokenizer(["acc"]))[0]
    grad = tiny.gradient(ids, target)
    ranked, measured = {}, {}
    for i, old in enumerate(ids.tolist()):
        for token in tiny.vocab:
            if token == old:
                continue
            candidate = ids.clone()
            candidate[i] = token
            ranked[i, token] = float(
                grad[i] @ (tiny.lookup.weight[token] - tiny.lookup.weight[old])
            )
            measured[i, token] = float(tiny.encode(tiny.pack(candidate[None]))[0] @ target)
    swaps = gradient_swaps(tiny, ids, grad, 5, chunk_size, set())
    assert [(s.position, s.token) for s in swaps] == sorted(ranked, key=ranked.get, reverse=True)[
        :5
    ]
    for swap in swaps:
        assert swap.gain == pytest.approx(ranked[swap.position, swap.token], abs=1e-6)
    result = optimize(
        tiny,
        target,
        DecodeOptions(
            initial_text="aab", steps=1, candidates=99, batch_size=2, vocab_chunk_size=chunk_size
        ),
    )
    assert result.evaluations == len(measured)
    assert result.raw_score == pytest.approx(max(measured.values()), abs=1e-6)


@pytest.mark.parametrize("method", ["random", "gradient"])
def test_trace_and_budget(tiny, method):
    options = DecodeOptions(
        method=method,
        initial_text="aa",
        candidates=2,
        steps=4,
        batch_size=1,
        trace=True,
        stop_on_plateau=False,
    )
    target = tiny.encode(tiny.tokenizer(["bc"]))[0]
    result = optimize(tiny, target, options)
    assert result.evaluations == 8
    previous = result.initial_raw_score
    for edit in result.trace:
        assert edit.accepted == (edit.measured_gain > 0)
        assert edit.raw_score == pytest.approx(previous + max(0, edit.measured_gain))
        assert (edit.predicted_gain is None) == (method == "random")
        previous = edit.raw_score
    assert result.raw_score == previous
    assert result.score == pytest.approx(
        float(tiny.encode(tiny.tokenizer([result.text]))[0] @ target)
    )


def test_raw_winner_and_reusable_winner_differ(tiny):
    target = tiny.encode(tiny.pack(torch.tensor([[4]])))[0]
    result = optimize(tiny, target, DecodeOptions(initial_text="b", candidates=10, steps=2))
    assert result.raw_token_ids == (4,)
    assert result.raw_score == pytest.approx(1.0)
    assert result.text == "c"
    assert result.score < result.raw_score
    assert result.retokenized_changes > 0 and result.conversion_failures > 0
    assert result.stop_reason == "plateau"
    failed = optimize(tiny, target, DecodeOptions(initial_token_ids=(5,), steps=0))
    assert failed.text is failed.score is None
    assert failed.conversion_failures == 1


def test_uniform_swaps_exclude_identity_and_previous_attempts(tiny):
    swaps = random_swaps(tiny.vocab, [1, 1], 50, Random(5), {(1, 2)})
    assert len(swaps) == 7
    assert {(s.position, s.token) for s in swaps} == {
        (i, t) for i in (0, 1) for t in tiny.vocab if t != 1
    } - {(1, 2)}


def test_structural_tokens_and_repeated_ids(tiny):
    start = start_ids(tiny, DecodeOptions(initial_text="aa"))
    assert tiny.pack(torch.tensor([start])).tolist() == [[6, 1, 1, 7, 0, 0, 0, 0, 0, 0]]
    assert start_ids(tiny, DecodeOptions(seed=123)) == start_ids(tiny, DecodeOptions(seed=123))
    for ids in [(), (0,), (7,), (6,), (-1,), (8,), (1,) * 9]:
        with pytest.raises(ValueError):
            start_ids(tiny, DecodeOptions(initial_token_ids=ids))
