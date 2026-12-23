import csv
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from cscience.features.clip_text_diffusion_experiments import gallery, report, study
from cscience.features.clip_text_diffusion_experiments.cli import main
from cscience.features.clip_text_diffusion_experiments.storage import read, write


@pytest.fixture
def inputs(tmp_path, monkeypatch, tiny):
    class Reference:
        def text(self, text):
            return tiny.encode(tiny.tokenizer([text]))[0].tolist()

        def text_batch(self, texts):
            return {i: self.text(s) for i, s in enumerate(texts)}

    for module in (gallery, study, report):
        monkeypatch.setattr(module, "core_connector", lambda space, device: Reference())
    source = tmp_path / "texts.txt"
    source.write_text("a\nb\nc\nab\n")
    prepared, output = tmp_path / "gallery", tmp_path / "run"
    groups = tmp_path / "groups.csv"
    groups.write_text("id,instance\n0,first\n1,second\n2,first\n3,third\n")
    main(["prepare", str(source), str(prepared), "--groups", str(groups), "--batch-size", "2"])
    return prepared, output


def test_cli_resume_and_report(inputs, monkeypatch):
    prepared, output = inputs
    args = [
        "run",
        str(prepared),
        str(output),
        "--starts",
        "1",
        "--length",
        "2",
        "--steps",
        "2",
        "--candidates",
        "2",
    ]
    main(args)
    paths = sorted((output / "results").glob("*.json"))
    assert len(paths) == 8
    first = paths[0].read_bytes()
    paths[2].unlink()
    main([*args, "--resume"])
    assert paths[2].is_file() and paths[0].read_bytes() == first
    main(["report", str(output)])
    with (output / "metrics.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8 and {r["evaluations"] for r in rows} == {"4"}
    for gradient, random in zip(rows[::2], rows[1::2], strict=True):
        assert gradient["initial_token_ids"] == random["initial_token_ids"]
        assert gradient["id"] == random["id"]
    assert len((output / "traces.jsonl").read_text().splitlines()) == 16
    summary = (output / "summary.csv").read_bytes()
    (output / "summary.csv").unlink()
    (output / "blind-review.csv").write_text("completed")
    monkeypatch.setattr(
        study, "ClipTextDiffusionConnector", lambda _: pytest.fail("unexpected inference")
    )
    main([*args, "--resume"])
    (prepared / "targets.npz").unlink()
    main(["report", str(output)])
    assert (output / "summary.csv").read_bytes() == summary
    assert (output / "blind-review.csv").read_text() == "completed"


def test_fail_closed_on_mismatched_data_or_budget(inputs):
    prepared, output = inputs
    settings = study.Study(targets=1, starts=1, length=2, steps=1, candidates=3)
    study.run(prepared, output, settings, "cpu")
    with pytest.raises(ValueError, match="identical manifest"):
        study.run(prepared, output, replace(settings, seed=1), "cpu", resume=True)
    with pytest.raises(ValueError, match="identical manifest"):
        study.run(prepared, output, settings, "cpu")
    path = output / "results/000001.json"
    data = read(path)
    data["result"]["evaluations"] += 1
    write(path, data)
    with pytest.raises(ValueError, match="budgets"):
        report.report(output)
    with (prepared / "targets.npz").open("ab") as f:
        f.write(b"modified")
    with pytest.raises(ValueError, match="hash"):
        gallery.load_gallery(prepared)


def test_exact_and_instance_rank(inputs):
    prepared, _ = inputs
    data = gallery.load_gallery(prepared)
    exact, instance = gallery.ranks(data, 2, data.vectors[0].tolist())
    assert instance == 1 and exact > 1
    tied = gallery.Gallery(data.metadata, np.ones_like(data.vectors))
    assert gallery.ranks(tied, 3, [1.0, 0.0, 0.0]) == (4, 3)


def test_transfer_validates_gallery_and_checkpoint(inputs):
    prepared, output = inputs
    settings = study.Study(targets=1, starts=1, length=2, steps=1, candidates=2)
    study.run(prepared, output, settings, "cpu")
    with pytest.raises(ValueError, match="different checkpoint"):
        report.transfer(output, prepared, "cpu")
    path = prepared / "targets.json"
    metadata = read(path)
    metadata["space"] = {
        "model_name": "xlm-roberta-base-ViT-B-32",
        "pretrained": "laion5b_s13b_b90k",
    }
    write(path, metadata)
    report.transfer(output, prepared, "cpu")
    assert (output / "transfer.csv").is_file()
    metadata["items"].reverse()
    write(path, metadata)
    with pytest.raises(ValueError, match="identical gallery"):
        report.transfer(output, prepared, "cpu")


def test_presets_and_invalid_starts():
    assert study.Study.preset("smoke").targets == 12
    assert study.Study.preset("full", steps=3).steps == 3
    with pytest.raises(ValueError):
        study.Study(initial_text="a")
    with pytest.raises(ValueError):
        study.Study(starts=0)


def test_both_wheels_declare_the_same_core_source():
    # uv needs the Git requirement on the second wheel even if the first is installed.
    packages = Path(__file__).resolve().parents[2]

    def core_source(package):
        project = tomllib.loads((packages / package / "pyproject.toml").read_text(encoding="utf-8"))
        return [
            dep
            for dep in project["project"]["dependencies"]
            if dep.startswith("cscience-feature-api @ git+")
        ]

    feature = core_source("cscience-feature-clip-text-diffusion")
    assert len(feature) == 1
    assert core_source("cscience-feature-clip-text-diffusion-experiments") == feature


def test_prepare_labelled_fixtures_offline(tmp_path, monkeypatch):
    from PIL import Image

    class Reference:
        @staticmethod
        def image_batch(images):
            return {i: [1.0, 0.0] for i in range(len(images))}

    monkeypatch.setattr(gallery, "core_connector", lambda space, device: Reference())
    catalogue = tmp_path / "sources.json"
    Image.new("RGB", (24, 18), "teal").save(tmp_path / "sample.png")
    row = dict(kind="image", source_type="local", source="sample.png")
    write(
        catalogue,
        [
            dict(row, id="sample", labels=["stable-diffusion", "dog"]),
            dict(row, id="excluded", source="missing.png", labels=["stable-diffusion"]),
            dict(row, id="default", labels=["clip-text-diffusion"]),
        ],
    )
    output = tmp_path / "gallery"
    main(
        [
            "prepare-fixtures",
            str(output),
            "--sources",
            str(catalogue),
            "--offline",
            "--label",
            "stable-diffusion",
            "--label",
            "dog",
        ]
    )
    loaded = gallery.load_gallery(output)
    assert loaded.metadata["fixture_labels"] == ["stable-diffusion", "dog"]
    assert loaded.items == [{"id": "sample.png", "sha256": gallery.digest(tmp_path / "sample.png")}]
    default = gallery.prepare_fixtures(tmp_path / "other", sources=catalogue, offline=True)
    assert default.items[0]["id"] == "default.png"
    with pytest.raises(ValueError, match="No fixtures"):
        gallery.prepare_fixtures(
            tmp_path / "empty", sources=catalogue, labels=["missing"], offline=True
        )
    assert not (tmp_path / "empty").exists()


def test_fixed_smoke_selection():
    from cscience.fixtures import select

    images = select(kind="image", labels="clip-text-diffusion")
    assert len(images) == study.Study.preset("smoke").targets
    assert all(image.sha256 and image.source_type == "repo" for image in images)


def test_mixed_dimensions_preserve_order_and_original_pixels(tmp_path, monkeypatch):
    from PIL import Image

    images = tmp_path / "images"
    images.mkdir()
    for name, size, color in [
        ("a", (20, 10), "red"),
        ("b", (10, 20), "lime"),
        ("c", (20, 10), "blue"),
    ]:
        Image.new("RGB", size, color).save(images / f"{name}.png")
    calls = []

    class Reference:
        def image_batch(self, images):
            assert len({image.size for image in images}) == 1
            calls.append((images[0].size, len(images)))
            return {i: [v / 255 for v in image.getpixel((0, 0))] for i, image in enumerate(images)}

    monkeypatch.setattr(gallery, "core_connector", lambda space, device: Reference())
    result = gallery.prepare(images, tmp_path / "gallery", "ViT-B-32", "cpu")
    assert calls == [((20, 10), 2), ((10, 20), 1)]
    assert [item["id"] for item in result.items] == ["a.png", "b.png", "c.png"]
    np.testing.assert_array_equal(result.vectors, np.eye(3))
