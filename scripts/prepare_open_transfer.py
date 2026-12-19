"""Prepare chapter-disjoint WEB and Reina-Valera 1909 data for English-to-Spanish SFT."""

from collections import defaultdict
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.bible_books import BOOKS
from scripts.build_translation_benchmark import (
    HeldText,
    ROOT,
    chapter,
    digest,
    dump,
    load_json,
    order,
    tokens,
    write_rows,
)
from scripts.prepare_aligned_sft import checked
from scripts.prepare_source_review import CODES
from scripts.translation_benchmark import indexed, lines

PANEL = ROOT / "inference/open_transfer/panel"
FILES = {
    "metadata/vref.txt": "vref.txt",
    "corpus/eng-engwebp.txt": "web.txt",
    "corpus/spa-spaRV1909.txt": "rv1909.txt",
}


def prepare(source, destination):
    panel = load_json(PANEL / "panel.json")
    if (
        digest(PANEL / "panel.json")
        != "48afc73a5638b1c68946e4015017ef5ef155ff52093d5c061698609e440f9edf"
    ):
        raise ValueError("Unexpected open panel")
    columns = [
        checked(source / name, panel["public_domain_files"][key])
        for key, name in FILES.items()
    ]
    books = dict(zip(CODES, BOOKS, strict=True))
    chapters = defaultdict(list)
    # In these chapters the two texts show verse shifts even with equal counts.
    reject = {
        "numbers_30",
        "hosea_12",
        "numbers_13",
        "job_39",
        "job_41",
        "judges_14",
        "1samuel_24",
        "2corinthians_13",
        "3john_1",
    }
    for ref, en, es in zip(*columns, strict=True):
        book, number = ref.split()
        if book not in books or not (en or es):
            continue
        vid = books[book].lower() + "_" + number.replace(":", "_")
        if not en or not es or max(len(en), len(es)) > 2.4 * min(len(en), len(es)):
            reject.add(chapter(vid))
        chapters[chapter(vid)].append({"id": vid, "input": en, "output": es})

    # The frozen exclusion list includes earlier holdouts and this public panel.
    corpus = PANEL.parent / "corpus.json"
    if digest(corpus) != load_json(PANEL.parent / "protocol.json")["corpus_sha256"]:
        raise ValueError("Changed open corpus manifest")
    protected = set(load_json(corpus)["protected_chapters"])
    if not protected.issuperset(panel["chapters"]):
        raise ValueError("Panel missing from protected chapters")
    held = [r for c in protected for r in chapters[c]]
    by_id = indexed(held)
    for name, sha in panel["hashes"].items():
        if digest(PANEL / name) != sha:
            raise ValueError(f"Panel changed: {name}")
    sources = indexed(lines(PANEL / "inputs.jsonl"))
    refs = indexed(lines(PANEL / "references.jsonl"))
    if sources.keys() != refs.keys() or len(sources) != panel["verses"]:
        raise ValueError("Incomplete panel")
    for vid, src in sources.items():
        if (by_id[vid]["input"], by_id[vid]["output"]) != (
            src["english"],
            refs[vid]["spanish"],
        ):
            raise ValueError(f"Panel text mismatch at {vid}")
    synthetic = lines(PANEL / "synthetic-inputs.jsonl")
    held.extend({"input": r["english"], "output": ""} for r in synthetic)
    guard = HeldText(held)
    eligible = []
    for c, rows in chapters.items():
        if c in protected or c in reject:
            continue
        if any(r["id"] != f"{c}_{i}" for i, r in enumerate(rows, 1)):
            continue
        # The Spanish edition often includes a superscription in the first verse.
        for r in rows[1:] if c.startswith("psalms_") else rows:
            if not guard.matches(r):
                eligible.append(r)
    ordered = sorted(
        {chapter(r["id"]) for r in eligible},
        key=lambda c: order("open-validation-01", c),
    )
    valid_chapters = set(ordered[: round(len(ordered) * 0.08)])
    validation = [r for r in eligible if chapter(r["id"]) in valid_chapters]
    valid_guard = HeldText(validation)
    training = []
    seen = set()
    for r in eligible:
        if chapter(r["id"]) in valid_chapters or valid_guard.matches(r):
            continue
        pair = (tokens(r["input"]), tokens(r["output"]))
        if pair not in seen:
            training.append(r)
            seen.add(pair)
    if not validation or not training:
        raise ValueError("Missing training or validation data")
    result = {
        "sources": panel["sources"],
        "public_domain_files": panel["public_domain_files"],
        "panel_sha256": digest(PANEL / "panel.json"),
        "protected_chapters": sorted(protected),
        "splits": {},
    }
    destination.mkdir(parents=True, exist_ok=False)
    for split, rows in (("train", training), ("validation", validation)):
        path = destination / f"{split}.jsonl"
        write_rows(path, rows)
        result["splits"][split] = {
            "verses": len(rows),
            "chapters": len({chapter(r["id"]) for r in rows}),
            "sha256": digest(path),
        }
    dump(destination / "manifest.json", result)
    print(result["splits"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
