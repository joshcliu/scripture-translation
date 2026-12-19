#!/usr/bin/env python3
"""Blind training-only draft pairs for a bilingual reviewer to label A, B, or tie."""

import argparse
import gc
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from project.file_io import atomic_text
from project.full_model import FullBibleTranslator
from project.passage_sft import (
    marked_prompt,
    passage_prompt,
    read_split,
    verse_contexts,
)


IDS = (
    "genesis_22_12",
    "ruth_4_15",
    "psalms_23_4",
    "isaiah_40_31",
    "matthew_5_44",
    "john_15_4",
    "romans_5_10",
    "1corinthians_12_26",
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--passage", required=True)
    p.add_argument("--marked", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/processed/bible_es"))
    args = p.parse_args()
    rows = read_split(args.data, "train")
    contexts = verse_contexts(rows)
    index = {r["id"]: r for r in rows}
    selected = [index[key] for key in IDS]
    sources = [[r["input"]] for r in selected]
    candidates = {}
    for path in (args.passage, args.marked):
        model = FullBibleTranslator(path)
        prompts = [
            (
                marked_prompt(v["input"], *contexts[v["id"]])
                if model.prompt_format == "marked"
                else passage_prompt([v["input"]])
            )
            for v in selected
        ]
        candidates[path] = [t.text for t in model.generate(sources, prompts=prompts)]
        del model
        gc.collect()
    rng = random.Random(51935)
    with atomic_text(args.output) as handle:
        for i, row in enumerate(selected):
            paths = list(candidates)
            rng.shuffle(paths)
            a, b = [candidates[path][i] for path in paths]
            if a != b:
                record = dict(
                    id=row["id"],
                    english=row["input"],
                    published=row["output"],
                    A=a,
                    B=b,
                    preference="",
                    reason="",
                )
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
