from __future__ import annotations

import argparse
import sys

from .config import MODE_TO_ADAPTER
from .inference import translate
from .model_loader import load_model
from .passage_sft import LANGUAGES
from .training import train_adapter
from .translation_memory import published_spanish


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Recovery Version translation MVP")
    subparsers = parser.add_subparsers(dest="command")

    translate_parser = subparsers.add_parser("translate", help="Translate text")
    translate_parser.add_argument(
        "--mode", required=True, choices=sorted(MODE_TO_ADAPTER)
    )
    translate_parser.add_argument("--lang", required=True, default="es")
    translate_parser.add_argument("--text")
    originals = translate_parser.add_mutually_exclusive_group()
    originals.add_argument(
        "--hebrew", help="Aligned Hebrew, one verse per English line"
    )
    originals.add_argument("--greek", help="Aligned Greek, one verse per English line")
    translate_parser.add_argument(
        "--retrieval-data",
        help="Directory containing the checkpoint's training split for --retrieval",
    )
    translate_parser.add_argument(
        "--reference",
        help="Look up a published Spanish verse or same-chapter range, e.g. John 14:16–18",
    )
    translate_parser.add_argument(
        "--retrieval",
        action="store_true",
        help="Include similar English–Spanish training examples in the model prompt",
    )
    translate_parser.add_argument(
        "--glossary", help="JSON mapping of English terms to published Spanish forms"
    )
    translate_parser.add_argument(
        "--checkpoint", help="Standalone full-SFT Bible checkpoint"
    )

    train_parser = subparsers.add_parser(
        "train-adapter", help="Trigger adapter training"
    )
    train_parser.add_argument("--dataset-path", required=True)
    train_parser.add_argument(
        "--adapter-name", required=True, choices=sorted(MODE_TO_ADAPTER.values())
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0].startswith("--"):
        argv = ["translate", *argv]
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "translate":
        if args.reference:
            if (
                args.mode != "bible"
                or args.lang.lower() != "es"
                or args.checkpoint
                or args.retrieval
                or args.glossary
                or args.hebrew is not None
                or args.greek is not None
                or args.retrieval_data
            ):
                parser.error("--reference selects published Spanish Bible lookup")
            try:
                result = published_spanish(args.reference, args.text)
            except ValueError as exc:
                parser.error(str(exc))
            print(
                "Translation backend: published Spanish Recovery Version",
                file=sys.stderr,
            )
            print(result)
            return 0
        if not args.text or not args.text.strip():
            parser.error(
                "Supply --text to translate or --reference for published wording"
            )
        original = (
            ("hebrew", args.hebrew)
            if args.hebrew is not None
            else (("greek", args.greek) if args.greek is not None else None)
        )
        if original and not (
            args.checkpoint and args.mode == "bible" and args.lang.lower() == "es"
        ):
            parser.error("--hebrew and --greek require a full Spanish Bible checkpoint")
        if args.retrieval_data and not args.retrieval:
            parser.error("--retrieval-data requires --retrieval")
        if (args.retrieval or args.glossary) and (
            not args.checkpoint or args.lang.lower() != "es"
        ):
            parser.error("--retrieval and --glossary require a full Spanish checkpoint")
        if args.checkpoint:
            if args.mode != "bible" or args.lang.lower() not in LANGUAGES:
                parser.error(
                    "--checkpoint supports Bible passages with --lang es, zh-Hant, or ja"
                )
            if not args.text.strip():
                parser.error("--text requires at least one English verse")
            backend_name = f"full checkpoint {args.checkpoint}"
        else:
            backend_name = load_model(args.mode).backend_name
        print(f"Translation backend: {backend_name}", file=sys.stderr)
        print(
            translate(
                text=args.text,
                mode=args.mode,
                target_lang=args.lang,
                checkpoint=args.checkpoint,
                retrieval=args.retrieval,
                glossary=args.glossary,
                original=original,
                retrieval_data=args.retrieval_data,
            )
        )
        return 0

    if args.command == "train-adapter":
        job = train_adapter(
            dataset_path=args.dataset_path, adapter_name=args.adapter_name
        )
        print(f"{job.adapter_name} -> {job.status} ({job.adapter_path})")
        return 0

    if args.command is None:
        parser.print_help()
        return 1

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
