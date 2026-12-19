#!/usr/bin/env python3
"""Build a small, chapter-sampled SFT pilot from the existing train and validation splits."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from project.file_io import atomic_text
from project.passage_sft import read_split


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/processed/bible_es"))
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--train-verses", default=2048, type=int)
    p.add_argument("--validation-verses", default=256, type=int)
    p.add_argument("--seed", default=34035, type=int)
    args = p.parse_args()
    sizes = {"train": args.train_verses, "validation": args.validation_verses}
    if min(sizes.values()) < 1:
        p.error("Split sizes must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {"seed": args.seed, "splits": {}}
    for split, size in sizes.items():
        rows = read_split(args.data, split)
        if size > len(rows):
            raise ValueError(f"{split} has only {len(rows)} verses")
        by_chapter = defaultdict(list)
        for row in rows:
            by_chapter[row["id"].rsplit("_", 1)[0]].append(row["id"])
        chapters = list(by_chapter)
        random.Random(f"{args.seed}-{split}").shuffle(chapters)
        order = [v for c in chapters for v in by_chapter[c]]
        if len(set(order)) != len(rows):
            raise ValueError(f"Duplicate verse IDs in {split}")
        chosen = set(order[:size])
        path = args.output / f"{split}.jsonl"
        with atomic_text(path) as handle:
            for row in rows:
                if row["id"] in chosen:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest["splits"][split] = {
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "parent_sha256": sha256((args.data / path.name).read_bytes()).hexdigest(),
            "verses": size,
            "chapters": sorted({v.rsplit("_", 1)[0] for v in chosen}),
        }
    with atomic_text(args.output / "manifest.json") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
