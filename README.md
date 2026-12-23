# CLIP Text Diffusion

Can a text query reconstructed from a stored OpenCLIP vector retrieve its source image? This repository implements discrete token search and a paired evaluation against random substitutions. The search needs the target vector and the matching frozen text encoder. It requires no training, source image or language model.

| Package | Purpose |
| --- | --- |
| [Feature](packages/cscience-feature-clip-text-diffusion/) | Core connector, OpenCLIP adapters, gradient and random search |
| [Experiments](packages/cscience-feature-clip-text-diffusion-experiments/) | Reference embeddings, retrieval metrics, replay and cross-model evaluation |

## First run

Use Python 3.13 and uv. The workspace pins [CScience Core](https://github.com/net-cscience/cscience-py-features-core/tree/1d95229d7e457af30ae807a6675cd6e8b9a96146) and uses Core's CUDA 13.0 Torch index on Linux and Windows. The same wheels can run on CPU. The first model-backed call downloads weights and tokenizer resources.

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked clip-text-experiment --help
```

Try one edit from a known phrase. The target can also be a list of floats loaded from storage.

```python
from cscience.features.clip import ClipConnector
from cscience.features.clip.clip_config import ClipConfig
from cscience.features.clip_text_diffusion import (
    ClipTextDiffusionConnector, DecodeOptions, EmbeddingSpace,
)

space = EmbeddingSpace("ViT-B-32", "openai")
clip = ClipConnector(ClipConfig.load_defaults(overrides={
    "model_name": space.model_name, "pretrained": space.pretrained,
}))
target = clip.text("a red kettle")
decoder = ClipTextDiffusionConnector()
result = decoder.decode(
    target, space=space,
    options=DecodeOptions(initial_text="a blue kettle", steps=1, trace=True),
)
print(result.text, result.score, result.raw_score)
```

A better cosine score can coincide with a worse description. Inspect the returned query and its retrieval rank. Neither the original phrase nor a fluent caption is guaranteed.

## First paired experiment

Use the 12-image [CScience Fixtures](https://github.com/net-cscience/cscience-fixtures) gallery for a first run. This quick check uses one target and two methods. To use your own images, replace the preparation command with `uv run --locked clip-text-experiment prepare data/images runs/gallery`.

```sh
uv run --locked clip-text-experiment prepare-fixtures runs/gallery
uv run --locked clip-text-experiment run runs/gallery runs/quick --targets 1 --starts 1 --steps 2 --candidates 4
uv run --locked clip-text-experiment report runs/quick
```

Use [the experiment guide](packages/cscience-feature-clip-text-diffusion-experiments/README.md) for the 72-trial smoke preset, replay, instance labels, transfer and PyCharm. Keep checkpoints, datasets and run outputs local.

## Development and packaging

```sh
uv lock --check
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
uv build --all-packages --wheel
```

The default tests use a tiny differentiable encoder. To compare real pretrained scores with Core, set `CLIP_TEXT_CHECKPOINTS=1` and run `uv run --locked pytest -m checkpoint`. Run one checkpoint per process on memory-constrained machines using `-k xlm` and `-k "not xlm"`. CUDA comparisons skip when CUDA is unavailable.

For a CPU-only installation, build the wheels above and install them into a clean, activated Python 3.13 environment. This selects CPU builds outside the CUDA workspace lock. Git access is required for Core.

```sh
uv pip install --no-sources --torch-backend cpu dist/cscience_feature_clip_text_diffusion-0.1.0-py3-none-any.whl
uv pip install --no-sources --torch-backend cpu dist/cscience_feature_clip_text_diffusion_experiments-0.1.0-py3-none-any.whl
```

Install only the first wheel for decoding. The second adds the experiment CLI and Core's CLIP connector. If the host uses a SOCKS proxy and the model client reports a missing `socksio` package, use `uv run --locked --with socksio` in the workspace or install `socksio` in the activated environment.
