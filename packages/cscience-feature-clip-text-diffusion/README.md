# CLIP Text Diffusion feature

## Overview

`cscience-feature-clip-text-diffusion` reconstructs candidate text queries for one OpenCLIP embedding space. It registers `clip_text_diffusion` in the `cscience.features` entry-point group.

## Architecture

The connector uses Core's `FunctionConnector` and typed conversions. `ClipTextDiffusionFeature` owns one frozen OpenCLIP text encoder per configuration namespace. It removes the vision tower after loading and uses the original `encode_text` path for attention masks, pooling and projection. A temporary embedding hook exposes position-specific gradients, including repeated tokens.

## Public API

| Call | Result |
| --- | --- |
| `decode(vector, *, options=None, space=None)` | One `DecodeResult` |
| `decode_batch(vectors, *, options=None, space=None)` | Results keyed by original integer ID or list position |
| `get_service_info()` | Operation metadata without loading weights |
| `get_feature_info()` | Active configuration, namespace and actual device |

Targets are processed in Core's canonical order. Each target uses the same start settings. Candidate evaluations are batched within each target.

## Datatypes

Supply a nonempty list of Python floats per vector, e.g. `array.astype(float).tolist()`. Inputs are normalized. Zero, nonfinite and wrong-width inputs fail. Supply `EmbeddingSpace(model_name, pretrained)` to catch metadata mismatches. Equal vector widths alone cannot identify a checkpoint.

`raw_token_ids` excludes structural tokens and padding. `raw_score` measures those IDs. `text` and `score` track the best reusable string across the initial state and all evaluated candidates, including rejected raw swaps. A string that yields identical tokens reuses the measured score. Changed token sequences pass through the encoder again. Empty, malformed or unrepresentable strings increment `conversion_failures`. If none survive, both text fields are `None`.

## Configuration

| Model | Pretrained tag | Tokenizer |
| --- | --- | --- |
| `ViT-B-32` (default) | `openai` | OpenCLIP byte-pair encoding |
| `xlm-roberta-base-ViT-B-32` | `laion5b_s13b_b90k` | XLM-RoBERTa |

Use `ClipTextDiffusionConfig.load_defaults()` for in-memory configuration. Set a unique namespace per model and device. Reusing a namespace with different fields raises an error. The default device preference is CUDA with CPU fallback. Set `force_device=True` to require the requested device.

## Usage

```python
from cscience.features.clip_text_diffusion import (
    ClipTextDiffusionConfig, ClipTextDiffusionConnector, DecodeOptions,
)

config = ClipTextDiffusionConfig.load_defaults(
    namespace="scire-decoder",
    overrides={
        "model_name": "xlm-roberta-base-ViT-B-32",
        "pretrained": "laion5b_s13b_b90k",
        "preferred_device": "cpu",
    },
)
decoder = ClipTextDiffusionConnector(config)
options = DecodeOptions(length=8, seed=42, steps=25, candidates=32, trace=True)


def recover(first: list[float], second: list[float]):
    single = decoder.decode(first, options=options, space=config.space)
    batch = decoder.decode_batch({18: second, 3: first}, options=options, space=config.space)
    return single.text, batch[18].text
```

Use `initial_text` or `initial_token_ids` to override the random start. Explicit starts set the content length. The default search stops on a plateau. With `stop_on_plateau=False` it tries unseen replacements for the current sequence until the budget or search space is exhausted. Lower `batch_size` or `vocab_chunk_size` to bound working memory.

## Development

Run `uv run --locked pytest packages/cscience-feature-clip-text-diffusion/tests` from the repository root. Tests include finite differences, exhaustive substitutions, namespace conflicts and invalid inputs.

## Design Notes

For each position, the dot product of the score gradient and a candidate embedding difference estimates the effect of one replacement. The search ranks all valid positions and tokens in chunks. Each step accepts the best measured strict improvement. Structural tokens remain fixed. The random baseline samples valid swaps uniformly without replacement within a step. The trace records the strongest measured proposal per step, with zero-based content positions and cumulative evaluation counts.

The implementation follows the token replacement idea in [AutoPrompt](https://aclanthology.org/2020.emnlp-main.346/) and [Prompt Recovery](https://arxiv.org/abs/2408.06502). For parity with Core, the native model uses OpenCLIP's default activation settings even when OpenCLIP warns about QuickGELU. Use the exact same encoder settings when creating stored vectors.
