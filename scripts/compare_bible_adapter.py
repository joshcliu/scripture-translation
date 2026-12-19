#!/usr/bin/env python3
"""Generate a reproducible, paired validation sample for bilingual review."""

import argparse
import hashlib
import json
from itertools import zip_longest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from project.bible_books import OLD_TESTAMENT_BOOKS
from project.config import REPO_ROOT
from project.data_pipeline import write_jsonl
from project.inference import translate
from project.model_loader import HuggingFaceTranslationBackend, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        choices=["nt_es", "bible_es"],
        default="bible_es",
        help="Use the NT-only or full-Bible validation split",
    )
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = REPO_ROOT / "data/processed" / args.corpus / "validation.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not 1 <= args.limit <= len(rows):
        parser.error(f"--limit must be between 1 and {len(rows)}")
    ordered = sorted(rows, key=lambda row: hashlib.sha256(row["id"].encode()).digest())
    if args.corpus == "bible_es":
        ot_books = {book.lower() for book in OLD_TESTAMENT_BOOKS}
        ot, nt = [], []
        for row in ordered:
            book = row["id"].rsplit("_", 2)[0]
            if book in ot_books:
                ot.append(row)
            else:
                nt.append(row)
        ordered = [
            row for pair in zip_longest(ot, nt) for row in pair if row is not None
        ]
    selected = ordered[: args.limit]
    model = load_model("bible")
    if not isinstance(model.backend, HuggingFaceTranslationBackend):
        parser.exit(1, "A real Bible adapter is required for the comparison.\n")
    result = []
    for row in selected:
        with model.backend.disable_adapter():
            base = translate(row["input"], "bible", "es")
        adapted = translate(row["input"], "bible", "es")
        result.append(
            {
                "id": row["id"],
                "source": row["input"],
                "reference": row["output"],
                "base": base,
                "adapter": adapted,
            }
        )
    write_jsonl(result, args.output)
    print(f"Wrote {len(result)} validation comparisons to {args.output}")


if __name__ == "__main__":
    main()
