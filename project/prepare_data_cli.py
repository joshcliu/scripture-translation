from __future__ import annotations

import argparse
from pathlib import Path

from .bible_corpus import build_bible, build_testament

from .config import MODE_TO_ADAPTER
from .data_pipeline import prepare_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare instruction-style training data"
    )
    parser.add_argument("--mode", required=True, choices=sorted(MODE_TO_ADAPTER))
    parser.add_argument(
        "--testament",
        choices=["nt", "ot", "all"],
        help="Build a complete English–Spanish testament and chapter splits from raw book directories.",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        help="Root containing ot, ot_es, nt, nt_es for --testament all",
    )
    parser.add_argument("--source")
    parser.add_argument("--target")
    parser.add_argument("--lang", required=True, default="es")
    parser.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.testament and (
        args.mode != "bible" or args.lang.casefold() not in {"es", "spanish"}
    ):
        parser.error("--testament requires Bible mode and Spanish")
    if args.testament == "all":
        if args.raw_root is None or args.source or args.target:
            parser.error(
                "--testament all takes --raw-root containing all four language/testament directories"
            )
        print(build_bible(args.raw_root, Path(args.output)))
        return 0
    if args.raw_root or not args.source or not args.target:
        parser.error(
            "Supply --source and --target, or use --testament all with --raw-root"
        )
    if args.testament:
        print(
            build_testament(
                args.testament, Path(args.source), Path(args.target), Path(args.output)
            )
        )
        return 0
    output_path = prepare_dataset(
        mode=args.mode,
        source_path=args.source,
        target_path=args.target,
        target_lang=args.lang,
        output_path=args.output,
    )
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
