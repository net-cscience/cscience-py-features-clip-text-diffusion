"""Edit the constants and run this file with the workspace interpreter in PyCharm."""

from pathlib import Path

from cscience.features.clip_text_diffusion import CHECKPOINTS
from cscience.features.clip_text_diffusion_experiments.gallery import prepare
from cscience.features.clip_text_diffusion_experiments.report import report
from cscience.features.clip_text_diffusion_experiments.study import Study, run

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data" / "images"
MODELS = ("ViT-B-32",)  # tuple(CHECKPOINTS) for both
LENGTHS = (8,)
DEVICE = "cpu"
PRESET = "smoke"


if __name__ == "__main__":
    for name in MODELS:
        gallery = ROOT / "runs" / name / CHECKPOINTS[name]
        if not (gallery / "targets.json").exists():
            prepare(IMAGES, gallery, name, DEVICE)
        for length in LENGTHS:
            output = gallery / f"{PRESET}-{length}"
            study = Study.preset(PRESET, length=length)
            run(gallery, output, study, DEVICE, resume=(output / "manifest.json").exists())
            print(report(output))
