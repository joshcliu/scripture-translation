#!/usr/bin/env python3
"""Create a blinded side-by-side review of the preselected held-out passages."""

import argparse
import json
import random
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from project.file_io import atomic_text


# Fixed from the English and published Spanish before either model generated test output.
REVIEW = {
    "ruth_3_10": "Tender address and the distinction between two kinsmen",
    "1samuel_1_13": "Changes of speaker, inward prayer, spirit and soul",
    "psalms_31_1": "Urgency of direct prayer and the repeated rock imagery",
    "ecclesiastes_1_1": "Refrain, rhetorical question and poetic breaks",
    "isaiah_53_4": "Agency, possessives and the parallel clauses about suffering",
    "lamentations_3_22": "Compassion, its plural antecedent and the change to direct address",
    "john_14_16": "The Comforter, the Spirit of reality, and being with and in the disciples",
    "romans_12_1": "Exhortation, plural address and recurring terms",
    "1corinthians_2_13": "The contrast between soulish and spiritual and the repeated act of discerning",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--tuned", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    models = {}
    for name, path in (("base", args.base), ("tuned", args.tuned)):
        models[name] = {
            r["ids"][0]: r for r in map(json.loads, path.read_text().splitlines())
        }
    rng = random.Random(74319)
    key = {}
    with atomic_text(args.output / "blind.jsonl") as f:
        for first, focus in REVIEW.items():
            names = list(models)
            rng.shuffle(names)
            a, b = [models[name][first] for name in names]
            assert all(a[k] == b[k] for k in ("source", "reference", "ids"))
            row = {k: a[k] for k in ("ids", "source", "reference")}
            row.update(focus=focus, A=a["translation"], B=b["translation"])
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            key[first] = dict(zip("AB", names))
    with atomic_text(args.output / "key.json") as f:
        json.dump(key, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
