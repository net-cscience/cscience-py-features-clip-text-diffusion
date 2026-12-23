"""Derive metrics and edit traces from completed runs without model inference."""

import csv
import json
from pathlib import Path
from random import Random
from statistics import mean

from .gallery import core_connector, load_gallery, ranks
from .storage import digest, read, write


def _csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _records(output: Path) -> tuple[dict, list[dict]]:
    path = output / "manifest.json"
    manifest = read(path)
    fingerprint = digest(path)
    records = []
    starts = set()
    for number, job in enumerate(manifest["jobs"]):
        record = read(output / "results" / f"{number:06d}.json")
        if record["job"] != job or record["manifest_sha256"] != fingerprint:
            raise ValueError(f"Result {number} belongs to a different run.")
        result = record["result"]
        ids = tuple(result["initial_token_ids"])
        if job["method"] == "gradient":
            key = (job["index"], ids)
            if key in starts:
                raise ValueError("Duplicate initial token sequence within the same target.")
            starts.add(key)
        else:
            paired = records[-1]["result"]
            if (
                list(ids) != paired["initial_token_ids"]
                or result["evaluations"] != paired["evaluations"]
            ):
                raise ValueError("Unequal starts or candidate budgets.")
        records.append(record)
    return manifest, records


def report(output: Path) -> list[dict]:
    manifest, records = _records(output)
    rows = []
    traces = []
    for number, record in enumerate(records):
        result = record["result"]
        job = record["job"]
        target = manifest["gallery"]["items"][job["index"]]["id"]
        left = {"trial": number, "id": target, **job}
        traces.extend({**left, **edit} for edit in result["trace"])
        rows.append(
            {
                **left,
                **{
                    k: v for k, v in record.items() if k not in ("manifest_sha256", "result", "job")
                },
                **{k: v for k, v in result.items() if k != "trace"},
                "raw_gain": result["raw_score"] - result["initial_raw_score"],
                "text_gain": result["score"] - result["initial_score"]
                if result["initial_score"] is not None
                else None,
            }
        )
    _csv(output / "metrics.csv", rows)
    with (output / "traces.jsonl").open("w", encoding="utf-8") as stream:
        for row in traces:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = []
    for method in ("gradient", "random"):
        group = [row for row in rows if row["method"] == method]
        metrics = {
            "method": method,
            "trials": len(group),
            "unusable": sum(row["text"] is None for row in group),
            "mean_raw_gain": mean(row["raw_gain"] for row in group),
            "mean_elapsed_s": mean(row["elapsed_s"] for row in group),
        }
        gains = [row["text_gain"] for row in group if row["text_gain"] is not None]
        metrics.update(text_gain_count=len(gains), mean_text_gain=mean(gains) if gains else None)
        for prefix in ("", "instance_"):
            values = [row[prefix + "rank"] for row in group]
            metrics[prefix + "mrr"] = mean(1 / rank if rank else 0 for rank in values)
            metrics[prefix + "hit_at_5"] = mean(int(bool(rank) and rank <= 5) for rank in values)
        summary.append(metrics)
    _csv(output / "summary.csv", summary)

    # Never overwrite a reviewer's annotations when replaying a report.
    order = list(range(len(rows)))
    Random(manifest["study"]["seed"]).shuffle(order)
    review = output / "blind-review.csv"
    if not review.exists():
        _csv(
            review,
            [
                {
                    "review": i,
                    "id": rows[j]["id"],
                    "text": rows[j]["text"],
                    "object": "",
                    "attribute": "",
                    "relation": "",
                    "readability": "",
                }
                for i, j in enumerate(order)
            ],
        )
    _csv(output / "review-key.csv", [{"review": i, "trial": j} for i, j in enumerate(order)])
    return summary


def transfer(output: Path, prepared: Path, device: str) -> None:
    """Re-embed returned strings in another checkpoint against the same ordered sources."""
    manifest, records = _records(output)
    gallery = load_gallery(prepared)
    origin = manifest["gallery"]
    if gallery.items != origin["items"] or gallery.metadata["kind"] != origin["kind"]:
        raise ValueError("Transfer requires identical gallery IDs, content and groups.")
    if gallery.metadata["space"] == origin["space"]:
        raise ValueError("Select a different checkpoint for transfer.")
    clip = core_connector(gallery.space, device)
    rows = []
    for trial, record in enumerate(records):
        job = record["job"]
        text = record["result"]["text"]
        rank, instance_rank = (
            ranks(gallery, job["index"], clip.text(text)) if text else (None, None)
        )
        rows.append({"trial": trial, **job, "rank": rank, "instance_rank": instance_rank})
    _csv(output / "transfer.csv", rows)
    write(output / "transfer.json", {"gallery": gallery.metadata, "device": device})
