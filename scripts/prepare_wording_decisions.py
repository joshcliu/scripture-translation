"""Reserve fresh chapters and rebuild the aligned training/retrieval split."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.file_io import atomic_text
from project.passage_sft import read_split
from project.translation_memory import words
from scripts.benchmark_model_sizes import write_json

STUDY = Path("inference/wording_decisions")
OUT = Path("results/wording-decisions")
DATA = OUT / "data"
CHAPTERS = [
    "genesis_2",
    "genesis_22",
    "leviticus_2",
    "ruth_1",
    "john_3",
    "romans_6",
    "ephesians_2",
    "hebrews_4",
]


def read(path):
    return json.loads(path.read_text())


def split():
    source = Path("results/aligned-sft-data")
    old = {s: read_split(source, s) for s in ("train", "validation", "test")}
    for s in old:
        assert (
            sha256((source / (s + ".jsonl")).read_bytes()).hexdigest()
            == read(source / "manifest.json")["splits"][s]["sha256"]
        )
    held = [r for r in old["train"] if r["id"].rsplit("_", 1)[0] in CHAPTERS]
    complete = read_split(Path("data/processed/bible_es"), "train")
    assert {r["id"] for r in held} == {
        r["id"] for r in complete if r["id"].rsplit("_", 1)[0] in CHAPTERS
    }
    assert set(CHAPTERS) == {r["id"].rsplit("_", 1)[0] for r in held}
    fingerprints = [
        {tuple(words(r[k])) for r in held} for k in ("input", "original", "output")
    ]

    def eligible(r):
        return all(
            tuple(words(r[k])) not in banned
            for k, banned in zip(("input", "original", "output"), fingerprints)
        )

    DATA.mkdir(exist_ok=True, parents=True)
    manifest = {"test_chapters": CHAPTERS, "splits": {}}
    for name, rows in (
        ("test", held),
        ("train", [r for r in old["train"] if eligible(r)]),
        ("validation", [r for r in old["validation"] if eligible(r)]),
    ):
        path = DATA / (name + ".jsonl")
        with atomic_text(path) as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        manifest["splits"][name] = {
            "verses": len(rows),
            "languages": dict(Counter(r["language"] for r in rows)),
            "sha256": sha256(path.read_bytes()).hexdigest(),
        }
    write_json(DATA / "manifest.json", manifest)
    write_json(STUDY / "split.json", manifest)
    print(manifest)


if __name__ == "__main__":
    split()
