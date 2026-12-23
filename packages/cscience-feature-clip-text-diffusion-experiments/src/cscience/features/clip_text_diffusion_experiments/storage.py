"""Local, deterministic study inputs and provenance."""

import hashlib
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import cscience.features.clip_text_diffusion as feature
import torch


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, allow_nan=False, sort_keys=True, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def provenance(device: str) -> dict:
    here = Path(__file__).resolve()
    root = next(
        (
            p
            for p in here.parents
            if (p / "uv.lock").is_file()
            and (p / "packages/cscience-feature-clip-text-diffusion").is_dir()
        ),
        None,
    )
    revision = None
    if root and (root / ".git").exists():
        try:
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip()
        except (FileNotFoundError, subprocess.CalledProcessError):
            pass
    source = hashlib.sha256()
    for folder in [Path(feature.__file__).parent, here.parent]:
        for file in sorted(folder.glob("*.py")):
            source.update(file.name.encode())
            source.update(file.read_bytes())

    return {
        "device": device,
        "hardware": torch.cuda.get_device_name(device)
        if device.startswith("cuda")
        else platform.machine(),
        "threads": torch.get_num_threads(),
        "torch_cuda": torch.version.cuda,
        "python": sys.version.split()[0],
        "packages": {
            name: version(name)
            for name in (
                "cscience-fixtures",
                "cscience-feature-api",
                "cscience-feature-clip",
                "torch",
                "torchvision",
                "numpy",
                "open-clip-torch",
                "transformers",
                "tokenizers",
                "pillow",
            )
        },
        "revision": revision,
        "source_sha256": source.hexdigest(),
        "lock_sha256": digest(root / "uv.lock") if root else None,
    }
