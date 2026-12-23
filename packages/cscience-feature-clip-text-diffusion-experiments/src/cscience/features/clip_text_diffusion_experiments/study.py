"""Paired search with fixed proposal budgets and per-result checkpoints."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
from cscience.features.clip_text_diffusion import (
    ClipTextDiffusionConfig,
    ClipTextDiffusionConnector,
    DecodeOptions,
)

from .gallery import Gallery, core_connector, load_gallery, ranks
from .storage import digest, provenance, read, write


@dataclass(frozen=True)
class Study:
    targets: int | None = 12
    starts: int = 3
    length: int = 8
    steps: int = 25
    candidates: int = 32
    batch_size: int = 32
    seed: int = 2026
    initial_text: str | None = None

    def __post_init__(self):
        if self.targets is not None and self.targets < 1:
            raise ValueError("Use at least one target.")
        if min(self.starts, self.steps, self.length, self.candidates, self.batch_size) < 1:
            raise ValueError("Study sizes must be positive.")
        if self.initial_text is not None and self.starts != 1:
            raise ValueError("A fixed phrase requires --starts 1.")

    @classmethod
    def preset(cls, name: str, **overrides) -> "Study":
        presets = {"smoke": cls(), "full": cls(targets=None, starts=5, steps=100, candidates=64)}
        return replace(presets[name], **{k: v for k, v in overrides.items() if v is not None})


def _manifest(gallery: Gallery, study: Study, device: str) -> dict:
    n = len(gallery.items)
    indices = Random(study.seed).sample(range(n), min(n, study.targets or n))
    jobs = []
    for index in indices:
        for start in range(study.starts):
            seed = study.seed + index * study.starts + start
            for method in ("gradient", "random"):
                jobs.append({"index": index, "start": start, "seed": seed, "method": method})
    return {
        "format": 1,
        "gallery": gallery.metadata,
        "study": asdict(study),
        "environment": provenance(device),
        "jobs": jobs,
    }


def _measure(decoder, clip, gallery: Gallery, study: Study, job: dict, device: str) -> dict:
    index = job["index"]
    target = gallery.vectors[index]
    options = DecodeOptions(
        initial_text=study.initial_text,
        length=study.length,
        steps=study.steps,
        candidates=study.candidates,
        batch_size=study.batch_size,
        seed=job["seed"],
        method=job["method"],
        trace=True,
        stop_on_plateau=False,
    )
    gpu = device.startswith("cuda")
    if gpu:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    before = perf_counter()
    result = decoder.decode(target.tolist(), space=gallery.space, options=options)
    if gpu:
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - before
    peak = torch.cuda.max_memory_allocated(device) if gpu else None
    if result.evaluations != study.steps * study.candidates:
        raise ValueError("Search space exhausted. Reduce steps or candidates for a paired study.")

    rank = instance_rank = checked = None
    if result.text is not None:
        encoded = clip.text(result.text)
        checked = float(np.dot(target, encoded))
        if not np.isclose(result.score, checked, atol=1e-4, rtol=0):
            raise RuntimeError(f"Core score mismatch: {result.score} vs {checked}.")
        rank, instance_rank = ranks(gallery, index, encoded)
    return {
        "job": job,
        "result": asdict(result),
        "elapsed_s": elapsed,
        "peak_cuda_bytes": peak,
        "core_score": checked,
        "rank": rank,
        "instance_rank": instance_rank,
    }


def run(prepared: Path, output: Path, study: Study, device: str, *, resume: bool = False) -> None:
    """Run or resume a single-writer study. Completed records are never rewritten."""
    gallery = load_gallery(prepared)
    manifest = _manifest(gallery, study, device)
    path = output / "manifest.json"
    if path.exists():
        if not resume or read(path) != manifest:
            raise ValueError("Existing run requires --resume with an identical manifest.")
    else:
        if resume or (output.exists() and any(output.iterdir())):
            raise ValueError(
                "Expected an existing manifest for resume or an empty output for a new run."
            )
        output.mkdir(parents=True, exist_ok=True)
        write(path, manifest)

    fingerprint = digest(path)
    directory = output / "results"
    directory.mkdir(exist_ok=True)
    decoder = clip = None
    for number, job in enumerate(manifest["jobs"]):
        record = directory / f"{number:06d}.json"
        if record.exists():
            saved = read(record)
            if saved["manifest_sha256"] != fingerprint or saved["job"] != job:
                raise ValueError(f"Mismatched result {record}")
            continue
        if decoder is None:
            space = gallery.space
            config = ClipTextDiffusionConfig.load_defaults(
                namespace=f"study-{space.model_name}-{device.replace(':', '-')}",
                overrides={**asdict(space), "preferred_device": device, "force_device": True},
            )
            decoder = ClipTextDiffusionConnector(config)
            clip = core_connector(space, device)
        data = _measure(decoder, clip, gallery, study, job, device)
        write(record, {"manifest_sha256": fingerprint, **data})
        print(
            f"{number + 1}/{len(manifest['jobs'])} {job['method']} rank={data['rank']}", flush=True
        )
