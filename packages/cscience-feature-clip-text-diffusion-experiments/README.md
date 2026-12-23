# CLIP Text Diffusion experiments

## Overview

`cscience-feature-clip-text-diffusion-experiments` compares gradient-guided and uniformly random substitutions from identical starts. It measures both vector reconstruction and retrieval of the source view or instance.

## Architecture

`prepare` embeds a gallery with Core's CLIP connector. `run` sends one saved target at a time to the public decoder and checks each returned string independently with Core. `report` reads completed trials without loading model weights. `transfer` scores the same queries against another checkpoint's gallery.

## Public API

Use `clip-text-experiment --help` or import `gallery.prepare_fixtures`, `gallery.prepare`, `study.Study`, `study.run`, `report.report` and `report.transfer` from `cscience.features.clip_text_diffusion_experiments`.

## Datatypes

| Artifact | Contents |
| --- | --- |
| `targets.npz`, `targets.json` | Float32 unit vectors, ordered source IDs, input hashes, optional instance labels, model and tokenizer |
| `manifest.json` | Frozen gallery metadata, settings, seeds, jobs, versions, device, code hash and checkout revision and lock hash when available |
| `results/*.json` | Atomic per-trial records with validated manifest fingerprint |
| `metrics.csv`, `summary.csv` | Raw and text gains, rank, MRR, Hit@5, usability and timing |
| `traces.jsonl` | Best measured proposal per step, predicted gain, measured gain and acceptance |
| `blind-review.csv`, `review-key.csv` | Shuffled review sheet and separate trial mapping |
| `transfer.csv`, `transfer.json` | Independent retrieval ranks and second gallery identity |

## Configuration

| Preset | Targets | Starts per target | Editable tokens | Steps | Candidates per step |
| --- | ---: | ---: | ---: | ---: | ---: |
| `smoke` | Up to 12 | 3 | 8 | 25 | 32 |
| `full` | All | 5 | 8 | 100 | 64 |

The default seed is 2026. Override individual sizes with `--targets`, `--starts`, `--length`, `--steps`, `--candidates` and `--batch-size`. To test a known phrase, prepare a UTF-8 file of one target per line and run with `--initial-text "a blue kettle" --starts 1`. The CLI defaults to CPU. Pass `--device cuda` or `--device cuda:1` explicitly to each inference command.

## Usage

The default `prepare-fixtures` selection is the 12-image `clip-text-diffusion` gallery in [CScience Fixtures](https://github.com/net-cscience/cscience-fixtures). Supplying `--label` replaces the default. Repeat it to require all named labels. Use `--sources` for a custom catalogue. The shared `stable-diffusion` label identifies captioned reference images usable by both experiments. This experiment reconstructs text with CLIP.

```sh
uv run --locked fixtures list --kind image --label clip-text-diffusion
uv run --locked clip-text-experiment prepare-fixtures runs/fixture-gallery
uv run --locked clip-text-experiment run runs/fixture-gallery runs/fixture-smoke --preset smoke
uv run --locked clip-text-experiment prepare-fixtures runs/linked --label stable-diffusion --label linked
```

Preparation installs the selected images into a fresh temporary directory. The gallery records labels, sorted filenames, SHA-256 checksums and package versions. Use `--repository ../cscience-fixtures --offline` for a local checkout or `--cache-dir PATH --offline` for cached fixtures. Model weights use a separate cache. To keep original files, use `uv run --locked fixtures install --label clip-text-diffusion -o data/images` and the folder workflow below. Keep at least six items for a meaningful Hit@5.

Run from the workspace root. The default model is `ViT-B-32` with `openai` weights.

```sh
uv run --locked clip-text-experiment prepare data/images runs/gallery
uv run --locked clip-text-experiment run runs/gallery runs/smoke --preset smoke
uv run --locked clip-text-experiment report runs/smoke
uv run --locked clip-text-experiment prepare data/images runs/xlm --model xlm-roberta-base-ViT-B-32
uv run --locked clip-text-experiment transfer runs/smoke runs/xlm
```

For repeated viewpoints, pass `--groups data/groups.csv` to both preparation commands. Supply one row per image, using relative POSIX paths and stable instance identifiers.

```csv
id,instance
kitchen/view-01.jpg,kettle-1
kitchen/view-02.jpg,kettle-1
kitchen/view-03.jpg,kettle-2
```

Text IDs are zero-based indices over nonempty lines. Without groups each view is its own instance. Ties follow gallery order. Instance rank counts distinct instances after retaining their highest-scoring view.

To resume, repeat the same run command with `--resume`. One writer owns each run directory. A changed manifest requires a separate directory. Reports can be regenerated from the manifest and result records alone. Copy the blind review sheet to reviewers and keep the key separate. Report replay preserves annotations.

## Development

Edit the constants in [the PyCharm launcher](../../scripts/run_experiment.py) to sweep models and lengths. Open [the inspection notebook](../../notebooks/inspect.ipynb) with a Jupyter kernel containing Matplotlib to inspect scores, edits and ranks. Run the offline suite with `uv run --locked pytest packages/cscience-feature-clip-text-diffusion-experiments/tests`.

## Design Notes

A 12-target smoke run produces 72 trials per checkpoint. Equal budgets count proposed raw swaps. Gradient computation and changed round trips add work, so compare wall time separately. Time covers the decoder call, excluding model load, reference checks and report generation. CUDA peak memory includes resident models. Unusable strings contribute zero to MRR and Hit@5. Text gain includes only trials with a valid initial query, with the count reported separately. The independent Core cosine check uses absolute tolerance `1e-4`.

Use a fixed gallery with visually similar distractors. Inspect object identity, attributes, relations and readability independently. A high score can belong to an incoherent query.
