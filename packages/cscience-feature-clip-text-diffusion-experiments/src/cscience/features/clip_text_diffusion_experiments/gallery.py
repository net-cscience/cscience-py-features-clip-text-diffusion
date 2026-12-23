"""Create a fixed gallery once using the public Core CLIP connector."""

import csv
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from cscience.features.clip_text_diffusion import CHECKPOINTS, EmbeddingSpace
from cscience.fixtures import install
from PIL import Image

from .storage import digest, provenance, read, write


@dataclass(frozen=True)
class Gallery:
    metadata: dict
    vectors: np.ndarray

    @property
    def space(self) -> EmbeddingSpace:
        return EmbeddingSpace(**self.metadata["space"])

    @property
    def items(self) -> list[dict]:
        return self.metadata["items"]


def core_connector(space: EmbeddingSpace, device: str):
    from cscience.features.clip import ClipConnector
    from cscience.features.clip.clip_config import ClipConfig

    config = ClipConfig.load_defaults(
        namespace=f"diffusion-reference-{space.model_name}-{device.replace(':', '-')}",
        overrides={**asdict(space), "preferred_device": device, "force_device": True},
    )
    connector = ClipConnector(config)
    if connector.get_feature_info().configuration != config.model_dump():
        raise ValueError("Conflicting Core CLIP namespace.")
    return connector


def _groups(path: Path, items: list[dict]) -> None:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or not {"id", "instance"}.issubset(rows[0]):
        raise ValueError("Expected CSV columns id and instance.")
    groups = {row["id"]: row["instance"] for row in rows}
    if (
        set(groups) != {item["id"] for item in items}
        or len(rows) != len(groups)
        or not all(groups.values())
    ):
        raise ValueError("Provide exactly one nonempty instance per gallery ID.")
    for item in items:
        item["instance"] = groups[item["id"]]


def _image_batch(clip, paths: list[Path]) -> dict[int, list[float]]:
    """Meet Core's equal-dimension constraint without resampling the input or changing IDs."""
    groups: dict[tuple[int, int], list[tuple[int, Image.Image]]] = {}
    for position, path in enumerate(paths):
        with Image.open(path) as image:
            groups.setdefault(image.size, []).append((position, image.convert("RGB")))
    vectors = {}
    for group in groups.values():
        batch = clip.image_batch([image for _, image in group])
        for index, (position, _) in enumerate(group):
            vectors[position] = batch[index]
    return vectors


def prepare_fixtures(
    output: Path,
    model: str = "ViT-B-32",
    device: str = "cpu",
    *,
    labels: list[str] | None = None,
    sources: Path | None = None,
    repository: Path | None = None,
    cache_dir: Path | None = None,
    offline: bool = False,
    groups: Path | None = None,
    batch_size: int = 16,
) -> Gallery:
    """Encode exactly the selected images. Never mix a previous selection into the gallery."""
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty gallery directory: {output}")
    selected = labels or ["clip-text-diffusion"]
    with TemporaryDirectory() as directory:
        install(
            directory,
            labels=selected,
            kind="image",
            sources=sources,
            repository=repository,
            cache_dir=cache_dir,
            offline=offline,
        )
        return prepare(
            Path(directory),
            output,
            model,
            device,
            groups=groups,
            batch_size=batch_size,
            fixture_labels=selected,
        )


def prepare(
    source: Path,
    output: Path,
    model: str,
    device: str,
    *,
    groups: Path | None = None,
    batch_size: int = 16,
    fixture_labels: list[str] | None = None,
) -> Gallery:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty gallery directory: {output}")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if source.is_dir():
        kind = "image"
        paths = sorted(
            path
            for path in source.rglob("*")
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        )
        items = [{"id": p.relative_to(source).as_posix(), "sha256": digest(p)} for p in paths]
    else:
        kind = "text"
        texts = [s.strip() for s in source.read_text(encoding="utf-8").splitlines() if s.strip()]
        items = [
            {"id": str(i), "sha256": hashlib.sha256(s.encode()).hexdigest()}
            for i, s in enumerate(texts)
        ]
    if not items:
        raise ValueError("The gallery is empty.")
    if groups is not None:
        _groups(groups, items)
    if model not in CHECKPOINTS:
        raise ValueError(f"Unknown OpenCLIP model {model!r}.")
    space = EmbeddingSpace(model, CHECKPOINTS[model])
    clip = core_connector(space, device)
    vectors = []
    for i in range(0, len(items), batch_size):
        if kind == "image":
            encoded = _image_batch(clip, paths[i : i + batch_size])
        else:
            encoded = clip.text_batch(texts[i : i + batch_size])
        vectors.extend(encoded[j] for j in range(len(encoded)))

    output.mkdir(parents=True, exist_ok=True)
    archive = output / "targets.npz"
    np.savez(archive, vectors=np.asarray(vectors, dtype=np.float32))
    metadata = {
        "format": 1,
        "space": asdict(space),
        "kind": kind,
        "items": items,
        "tokenizer": "xlm-roberta-base" if model.startswith("xlm-") else "OpenCLIP SimpleTokenizer",
        "environment": provenance(device),
        "targets_sha256": digest(archive),
    }
    if fixture_labels is not None:
        metadata["fixture_labels"] = fixture_labels
    write(output / "targets.json", metadata)
    return load_gallery(output)


def load_gallery(path: Path) -> Gallery:
    metadata = read(path / "targets.json")
    archive = path / "targets.npz"
    if metadata["format"] != 1 or metadata["targets_sha256"] != digest(archive):
        raise ValueError("Gallery format or vector hash mismatch.")
    space = EmbeddingSpace(**metadata["space"])
    if CHECKPOINTS.get(space.model_name) != space.pretrained:
        raise ValueError("Unsupported gallery checkpoint.")
    with np.load(archive, allow_pickle=False) as stored:
        vectors = stored["vectors"]
    if (
        vectors.ndim != 2
        or not len(vectors)
        or len(vectors) != len(metadata["items"])
        or not np.isfinite(vectors).all()
        or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    ):
        raise ValueError("Expected one finite unit vector per gallery item.")
    return Gallery(metadata, vectors)


def ranks(gallery: Gallery, index: int, vector: list[float]) -> tuple[int, int]:
    """Resolve ties by gallery order. Collapse repeated views before ranking instances."""
    scores = gallery.vectors @ np.asarray(vector, dtype=np.float32)
    order = np.argsort(-scores, kind="stable").tolist()
    exact = order.index(index) + 1
    instances = {}
    for pos in order:
        item = gallery.items[pos]
        instances.setdefault(item.get("instance", item["id"]), len(instances) + 1)
    target = gallery.items[index]
    return exact, instances[target.get("instance", target["id"])]
