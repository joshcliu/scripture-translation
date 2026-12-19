"""Freeze the English-to-Spanish benchmark and materialize its training and retrieval pools."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.file_io import atomic_text
from project.passage_sft import read_split, verse_contexts
from scripts.prepare_aligned_sft import FAMILIES, REVISION, WLC_REV, source_fields

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks/spanish_v1"
DATA = ROOT / "data/processed/bible_es"
WORK = ROOT / "results/benchmark-v1"
VERSION = "recovery-en-es-v1"
SECTIONS = (
    "Law",
    "History",
    "Poetry and Wisdom",
    "Prophets",
    "Gospels",
    "Acts",
    "Romans to Philemon",
    "Hebrews to Revelation",
)
BOOK_SECTION = {
    b.lower(): section
    for section, books in zip(SECTIONS, FAMILIES, strict=True)
    for b in books
}


def chapter(vid):
    return vid.rsplit("_", 1)[0]


def section(vid):
    return BOOK_SECTION[vid.split("_")[0]]


def order(purpose, vid):
    return sha256(f"{VERSION}/{purpose}/{vid}".encode()).digest()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, data):
    with atomic_text(path) as out:
        json.dump(data, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")


def write_rows(path, rows):
    with atomic_text(path) as out:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=out)


def tokens(text):
    return tuple(re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).casefold()))


class OverlapIndex:
    """Exact token match, or Jaccard >= 0.80 on sets of five-word shingles (8+ words)."""

    def __init__(self):
        self.exact = set()
        self.postings = defaultdict(list)
        self.sizes = []

    def signature(self, text):
        t = tokens(text)
        shingles = {t[i : i + 5] for i in range(len(t) - 4)} if len(t) >= 8 else set()
        return t, shingles

    def add(self, text):
        t, shingles = self.signature(text)
        if not t or t in self.exact:
            return
        self.exact.add(t)
        idx = len(self.sizes)
        self.sizes.append(len(shingles))
        for s in shingles:
            self.postings[s].append(idx)

    def matches(self, text):
        t, shingles = self.signature(text)
        if t in self.exact:
            return True
        counts = Counter(i for s in shingles for i in self.postings.get(s, ()))
        return any(
            5 * n >= 4 * (len(shingles) + self.sizes[i] - n) for i, n in counts.items()
        )


class HeldText:
    def __init__(self, rows):
        self.en, self.es = OverlapIndex(), OverlapIndex()
        self.originals = set()
        for r in rows:
            self.en.add(r["input"])
            self.es.add(r["output"])
            if r.get("original"):
                self.originals.add((r["language"], tokens(r["original"])))

    def matches(self, r):
        return (
            self.en.matches(r["input"])
            or self.es.matches(r["output"])
            or (r.get("language"), tokens(r.get("original", ""))) in self.originals
        )


def historic_chapters():
    inf = ROOT / "inference"
    protected = set()
    for f in ("wording_decisions/split.json", "aligned_sft/manifest.json"):
        protected.update(load_json(inf / f)["test_chapters"])
    for f in ("source_revision/calibration.json", "source_revision/panel.json"):
        protected.update(chapter(r["id"]) for r in load_json(inf / f))
    protected.update(
        chapter(json.loads(line)["id"])
        for line in (inf / "robustness/training-ballot.jsonl").read_text().splitlines()
    )
    practice = {
        chapter(line.split("\t")[0])
        for line in (inf / "wording_decisions/training-options.tsv")
        .read_text()
        .splitlines()[1:]
    }
    return protected, practice


def sample(rows, purpose, per_section, per_chapter):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        vid = r["id"]
        groups[section(vid)][chapter(vid)].append(vid)
    chosen = set()
    for s in SECTIONS:
        chapters = sorted(groups[s], key=lambda c: order(purpose, c))[:per_section]
        if not chapters:
            raise ValueError(f"No coverage for {s}")
        for c in chapters:
            chosen.update(
                sorted(groups[s][c], key=lambda v: order(purpose, v))[:per_chapter]
            )
    return [r["id"] for r in rows if r["id"] in chosen]


def stats(rows):
    return {
        "verses": len(rows),
        "chapters": len({chapter(r["id"]) for r in rows}),
        "books": len({r["id"].split("_")[0] for r in rows}),
        "by_section": dict(Counter(section(r["id"]) for r in rows)),
        "original": dict(Counter(r.get("language", "unavailable") for r in rows)),
    }


def freeze(args):
    raw = {s: read_split(DATA, s) for s in ("train", "validation", "test")}
    all_rows = sum(raw.values(), [])
    if len({r["id"] for r in all_rows}) != len(all_rows):
        raise ValueError("Repeated corpus IDs")
    parts = [{chapter(r["id"]) for r in rows} for rows in raw.values()]
    if any(a & b for i, a in enumerate(parts) for b in parts[:i]):
        raise ValueError("Corpus chapters overlap")
    originals, _ = source_fields(all_rows, args.source_files, args.wlc)
    splits = {s: [originals.get(r["id"], r) for r in rows] for s, rows in raw.items()}
    dev = splits["test"]
    known, practice = historic_chapters()
    known_rows = [
        r for rows in splits.values() for r in rows if chapter(r["id"]) in known
    ]
    avoid = HeldText(dev + known_rows)
    by_book = defaultdict(set)
    for r in splits["train"]:
        c = chapter(r["id"])
        if c not in known | practice:
            by_book[c.split("_")[0]].add(c)
    held = set()
    for b, chapters in sorted(by_book.items()):
        held.update(
            sorted(chapters, key=lambda c: order("confirmation", c))[
                : 1 + len(chapters) // 32
            ]
        )
    reserved = [r for r in splits["train"] if chapter(r["id"]) in held]
    confirmation = [r for r in reserved if not avoid.matches(r)]
    covered = {r["id"].split("_")[0] for r in confirmation + dev}
    if covered != set(BOOK_SECTION):
        raise ValueError(f"Books missing from benchmark: {set(BOOK_SECTION) - covered}")
    guard = HeldText(dev + known_rows + reserved)
    future = {}
    for s in ("train", "validation"):
        future[s] = [
            r
            for r in splits[s]
            if chapter(r["id"]) not in held | known and not guard.matches(r)
        ]

    # These ID lists and digests define the release. Refuse to silently redefine it.
    manifest = {
        "version": VERSION,
        "input_hashes": {s: digest(DATA / (s + ".jsonl")) for s in raw},
        "original_sources": {"OSHB": WLC_REV, "eBible": REVISION},
        "reserved_chapters": sorted(held),
        "historical_challenge_chapters": sorted(known),
        "excluded_confirmation_duplicate_verses": len(reserved) - len(confirmation),
        "splits": {},
        "training_pools": {},
        "diagnostics": {},
    }
    assets = {}
    for s, rows in (("dev", dev), ("confirmation", confirmation)):
        ctx = verse_contexts(dev if s == "dev" else reserved)
        inputs = []
        for r in rows:
            vid = r["id"]
            item = {
                "id": vid,
                "english": r["input"],
                "before": ctx[vid][0],
                "after": ctx[vid][1],
            }
            for k in ("language", "original", "original_id"):
                if k in r:
                    item[k] = r[k]
            inputs.append(item)
        name = s + ".inputs.jsonl"
        assets[name] = inputs
        manifest["splits"][s] = {
            **stats(rows),
            "inputs": name,
            "input_sha256": rows_digest(inputs),
            "reference_sha256": rows_digest(
                [{"id": r["id"], "reference": r["output"]} for r in rows]
            ),
            "review_ids": sample(rows, "meaning-voice", 8, 1),
        }
    manifest["quick_ids"] = sample(dev, "quick", 8, 4)
    for label, rows in (
        ("bilingual", future),
        (
            "aligned",
            {s: [r for r in pool if "original" in r] for s, pool in future.items()},
        ),
    ):
        info = {
            s: {**stats(pool), "sha256": rows_digest(pool)} for s, pool in rows.items()
        }
        manifest["training_pools"][label] = info
    for name in ("source_revision/calibration.json", "wording_decisions/panel.json"):
        manifest["diagnostics"][name] = digest(ROOT / "inference" / name)
    published = args.output / "manifest.json"
    if published.exists() and load_json(published) != manifest:
        raise ValueError(
            "Frozen manifest differs. Publish changed benchmarks under a new version."
        )
    for name, inputs in assets.items():
        write_rows(args.output / name, inputs)
    for label, info in manifest["training_pools"].items():
        folder = args.training / label
        for s, pool in future.items():
            write_rows(
                folder / (s + ".jsonl"),
                (r for r in pool if label == "bilingual" or "original" in r),
            )
            if digest(folder / (s + ".jsonl")) != info[s]["sha256"]:
                raise ValueError(f"Failed to materialize {label}/{s}")
        dump(folder / "manifest.json", {"benchmark": VERSION, "splits": info})
    dump(published, manifest)
    return manifest


def rows_digest(rows):
    h = sha256()
    for r in rows:
        h.update((json.dumps(r, ensure_ascii=False) + "\n").encode())
    return h.hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-files", type=Path, required=True)
    p.add_argument("--wlc", type=Path, required=True)
    p.add_argument("--output", type=Path, default=BENCH)
    p.add_argument("--training", type=Path, default=WORK / "training")
    result = freeze(p.parse_args())
    for name, info in result["splits"].items():
        print(name, info["verses"], "verses in", info["chapters"], "chapters")
