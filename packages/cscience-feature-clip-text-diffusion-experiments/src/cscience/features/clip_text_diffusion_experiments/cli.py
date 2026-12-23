"""CLI for preparing data, running paired searches and replaying reports."""

import argparse
import json
from pathlib import Path

from cscience.features.clip_text_diffusion import CHECKPOINTS

from .gallery import prepare, prepare_fixtures
from .report import report, transfer
from .study import Study, run


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="clip-text-experiment")
    commands = cli.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Encode an image folder or one phrase per line.")
    prep.add_argument("source", type=Path)
    fixtures = commands.add_parser(
        "prepare-fixtures", help="Encode a labelled set of CScience image fixtures."
    )
    fixtures.add_argument(
        "--label",
        action="append",
        dest="labels",
        help="Require this label. Repeat to intersect. Defaults to clip-text-diffusion.",
    )
    fixtures.add_argument("--sources", type=Path, help="Optional CSV or JSON fixture catalogue.")
    fixtures.add_argument("--repository", type=Path, help="Local cscience-fixtures checkout.")
    fixtures.add_argument("--cache-dir", type=Path)
    fixtures.add_argument(
        "--offline",
        action="store_true",
        help="Disable fixture downloads. Model weights are cached separately.",
    )
    for command in (prep, fixtures):
        command.add_argument("output", type=Path, metavar="gallery")
        command.add_argument("--model", choices=CHECKPOINTS, default="ViT-B-32")
        command.add_argument("--groups", type=Path, help="CSV with id and instance columns.")
        command.add_argument("--batch-size", type=int, default=16)

    search = commands.add_parser("run", help="Run paired gradient and random searches.")
    search.add_argument("gallery", type=Path)
    search.add_argument("output", type=Path)
    search.add_argument("--preset", choices=["smoke", "full"], default="smoke")
    search.add_argument("--resume", action="store_true")
    search.add_argument("--initial-text", help="Fixed start, requires --starts 1.")
    for flag in ("targets", "starts", "length", "steps", "candidates", "batch-size", "seed"):
        search.add_argument(f"--{flag}", type=int)

    replay = commands.add_parser("report", help="Rebuild tables and traces without inference.")
    replay.add_argument("output", type=Path)
    second = commands.add_parser(
        "transfer", help="Evaluate queries with a second prepared gallery."
    )
    second.add_argument("output", type=Path)
    second.add_argument("gallery", type=Path)
    for command in (prep, fixtures, search, second):
        command.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N")
    return cli


def main(argv: list[str] | None = None) -> None:
    cli = parser()
    args = vars(cli.parse_args(argv))
    command = args.pop("command")
    try:
        if command in {"prepare", "prepare-fixtures"}:
            gallery = prepare(**args) if command == "prepare" else prepare_fixtures(**args)
            print(f"Prepared {len(gallery.items)} targets for {gallery.space.model_name}")
        elif command == "run":
            prepared, output = args.pop("gallery"), args.pop("output")
            device, resume = args.pop("device"), args.pop("resume")
            study = Study.preset(args.pop("preset"), **args)
            run(prepared, output, study, device, resume=resume)
        elif command == "report":
            print(json.dumps(report(**args), indent=2))
        else:
            transfer(args["output"], args["gallery"], args["device"])
    except (ValueError, OSError, RuntimeError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
