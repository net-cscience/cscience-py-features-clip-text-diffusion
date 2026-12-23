"""Opt-in checks against Core using actual weights. Run one model per process on small hosts."""

import os

import numpy as np
import pytest
import torch
from cscience.features.clip_text_diffusion import (
    CHECKPOINTS,
    ClipTextDiffusionConfig,
    ClipTextDiffusionConnector,
    DecodeOptions,
    EmbeddingSpace,
)
from cscience.features.clip_text_diffusion_experiments.gallery import core_connector

pytestmark = [
    pytest.mark.checkpoint,
    pytest.mark.skipif(
        os.getenv("CLIP_TEXT_CHECKPOINTS") != "1", reason="opt in to pretrained weights"
    ),
]


def decoder(name, device):
    return ClipTextDiffusionConnector(
        ClipTextDiffusionConfig.load_defaults(
            namespace=f"parity-{name}-{device}",
            overrides={
                "model_name": name,
                "pretrained": CHECKPOINTS[name],
                "preferred_device": device,
                "force_device": True,
            },
        )
    )


@pytest.mark.parametrize("name", CHECKPOINTS)
def test_core_parity_and_single_replacement(name):
    space = EmbeddingSpace(name, CHECKPOINTS[name])
    reference = core_connector(space, "cpu")
    connector = decoder(name, "cpu")
    phrase = "a red kettle"
    vector = reference.text(phrase)
    initial = "a blue kettle"
    expected = np.dot(reference.text(initial), vector)
    result = connector.decode(
        vector,
        space=space,
        options=DecodeOptions(initial_text=initial, steps=1, candidates=8, trace=True),
    )
    assert result.initial_raw_score == pytest.approx(expected, abs=1e-5)
    assert result.raw_score >= result.initial_raw_score
    assert result.score == pytest.approx(np.dot(reference.text(result.text), vector), abs=1e-5)
    assert result.evaluations == 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("name", CHECKPOINTS)
def test_cpu_cuda_scores(name):
    space = EmbeddingSpace(name, CHECKPOINTS[name])
    vector = core_connector(space, "cpu").text("a red kettle")
    options = DecodeOptions(initial_text="a blue kettle", steps=0)
    cpu = decoder(name, "cpu").decode(vector, options=options, space=space)
    gpu = decoder(name, "cuda").decode(vector, options=options, space=space)
    assert cpu.raw_token_ids == gpu.raw_token_ids
    assert cpu.score == pytest.approx(gpu.score, abs=1e-4)
