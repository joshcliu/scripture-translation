"""Build matched English and original-language training data and a new chapter holdout."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.bible_books import BOOKS
from project.file_io import atomic_text
from project.passage_sft import read_split
from project.translation_memory import words
from scripts.prepare_source_review import CODES, DATA, REVISION, SOURCES

WLC_REV = "db6c5c9b46b8f39346f10915ddb1a70dcd429901"
WLC_HASH = "3b195f759ad5b8d65762f71238f3f6a5162541bc26bd1bc4ccbdc2fc91cd8dec"
VRS_HASH = "003981c7f43c69b73b60d40a3f35f72e7ee017a686a6fb206f19a1b721157541"
OSIS = (
    "Gen Exod Lev Num Deut Josh Judg Ruth 1Sam 2Sam 1Kgs 2Kgs 1Chr 2Chr "
    "Ezra Neh Esth Job Ps Prov Eccl Song Isa Jer Lam Ezek Dan Hos Joel Amos "
    "Obad Jonah Mic Nah Hab Zeph Hag Zech Mal"
).split()
FAMILIES = [
    BOOKS[:5],
    BOOKS[5:17],
    BOOKS[17:22],
    BOOKS[22:39],
    BOOKS[39:43],
    ("Acts",),
    BOOKS[44:57],
    BOOKS[57:],
]
SEED = 61207


def checked(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Source checksum mismatch at {path}")
    return raw.decode("utf-8-sig").splitlines()


def parse_range(ref):
    book, chap, first, last = re.fullmatch(
        r"(\w+) (\d+):(\d+)(?:-(\d+))?", ref
    ).groups()
    return [
        f"{OSIS[CODES.index(book)]}.{chap}.{n}"
        for n in range(int(first), int(last or first) + 1)
    ]


def hebrew_texts(folder, vrs):
    digest = sha256()
    for f in sorted(folder.glob("*.xml")):
        digest.update(f.name.encode() + b"\0" + f.read_bytes())
    if digest.hexdigest() != WLC_HASH:
        raise ValueError("Unexpected OSHB source tree")
    mapping = {}
    for line in checked(vrs, VRS_HASH):
        if " = " not in line or line.split()[0] not in CODES[:39]:
            continue
        a, b = line.split(" = ")
        for left, right in zip(parse_range(a), parse_range(b), strict=True):
            mapping[left] = right
    native_map = {}
    partial = set()
    for el in ET.parse(folder / "VerseMap.xml").iterfind(".//{*}verse"):
        a, b = el.attrib["kjv"], el.attrib["wlc"]
        if el.attrib["type"] != "full":
            partial.update([a.split("!")[0], b.split("!")[0]])
        else:
            native_map[a] = b
    native = {}
    for book in OSIS:
        for verse in ET.parse(folder / (book + ".xml")).iterfind(".//{*}verse"):
            ref = verse.attrib["osisID"]
            tokens = verse.findall("{*}w")
            if not tokens or any(t.get("morph", "").startswith("A") for t in tokens):
                continue
            parts = []
            for el in verse:
                if el.tag.endswith("}w") and el.text:
                    parts.append(el.text.replace("/", ""))
                elif (
                    el.tag.endswith("}seg")
                    and el.get("type") in ("x-maqqef", "x-sof-pasuq", "x-paseq")
                    and el.text
                ):
                    parts.append(el.text)
            native[ref] = " ".join(parts).replace(" ־ ", "־").replace(" ׃", "׃")
    return native, mapping, native_map, partial


def source_fields(rows, folder, wlc):
    native, mapping, second, partial = hebrew_texts(
        wlc, folder / "scripture-lsm-eng.vrs"
    )
    refs = checked(folder / "scripture-lsm-vref.txt", SOURCES["vref"][1])
    greek = checked(folder / "scripture-lsm-greek.txt", SOURCES["greek"][1])
    raw = dict(zip(refs, greek, strict=True))
    assigned = {right for left, right in second.items() if left != right}
    # These editions divide the final verses in these chapters differently.
    split_greek = {"acts_19", "2corinthians_13", "3john_1"}
    aligned = {}
    reasons = Counter()
    for row in rows:
        vid = row["id"]
        book, ch, n = vid.split("_")
        idx = [b.lower() for b in BOOKS].index(book)
        if idx < 39:
            eng = f"{OSIS[idx]}.{ch}.{n}"
            ref = mapping.get(eng, eng)
            if (
                eng in partial
                or ref in partial
                or ref != second.get(eng, eng)
                or (eng == ref and ref in assigned)
            ):
                reasons["partial or conflicting Hebrew versification"] += 1
                continue
            if book == "psalms" and n == "1" and ref == eng:
                reasons["unshifted Psalm first verse with possible superscription"] += 1
                continue
            value = native.get(ref)
            if not value:
                reasons["Aramaic, mixed language or missing Hebrew text"] += 1
                continue
            lang = "hebrew"
        else:
            ref = f"{CODES[idx]} {ch}:{n}"
            value = raw.get(ref, "").strip()
            if (
                not re.search("[Α-ωἀ-῾]", value)
                or "<" in value
                or vid.rsplit("_", 1)[0] in split_greek
            ):
                reasons["unavailable Greek or differing verse divisions"] += 1
                continue
            lang = "greek"
        aligned[vid] = {**row, "language": lang, "original": value, "original_id": ref}
    if len({r["original_id"] for r in aligned.values()}) != len(aligned):
        raise ValueError("Multiple Recovery verses resolve to one original verse")
    return aligned, dict(reasons)


def key(row):
    return row["id"].rsplit("_", 1)[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-files", type=Path, required=True)
    p.add_argument("--wlc", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    splits = {s: read_split(DATA, s) for s in ("train", "validation", "test")}
    aligned, reasons = source_fields(
        sum(splits.values(), []), args.source_files, args.wlc
    )
    chapters = defaultdict(list)
    for r in splits["train"]:
        chapters[key(r)].append(r["id"])
    reviewed = {
        key(json.loads(s))
        for s in Path("inference/robustness/training-ballot.jsonl")
        .read_text()
        .splitlines()
    }
    rng = random.Random(SEED)
    held = []
    blind = []
    for family in FAMILIES:
        books = {b.lower() for b in family}
        pool = sorted(
            c
            for c, ids in chapters.items()
            if c not in reviewed
            and c.split("_")[0] in books
            and 12 <= len(ids) <= 35
            and all(i in aligned for i in ids)
            and [int(i.rsplit("_", 1)[1]) for i in ids] == list(range(1, len(ids) + 1))
        )
        selected = rng.sample(pool, 2)
        held.extend(selected)
        for c in selected:
            start = rng.randrange(len(chapters[c]) - 2)
            blind.append(chapters[c][start : start + 3])
    test = [aligned[k] for c in held for k in chapters[c]]
    # Also exclude identical English and original text across train and the new holdout.
    held_english = {tuple(words(r["input"])) for r in test}
    held_original = {r["original"] for r in test}

    def select(split):
        pool = [
            aligned[r["id"]]
            for r in splits[split]
            if r["id"] in aligned and key(r) not in held
        ]
        return [
            r
            for r in pool
            if tuple(words(r["input"])) not in held_english
            and r["original"] not in held_original
        ]

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "seed": SEED,
        "oshb_revision": WLC_REV,
        "ebible_revision": REVISION,
        "excluded_before_splitting": reasons,
        "test_chapters": held,
        "blind_passages": blind,
        "splits": {},
    }
    for split, rows in (
        ("train", select("train")),
        ("validation", select("validation")),
        ("test", test),
    ):
        path = out / (split + ".jsonl")
        with atomic_text(path) as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        manifest["splits"][split] = {
            "verses": len(rows),
            "chapters": len({key(r) for r in rows}),
            "languages": dict(Counter(r["language"] for r in rows)),
            "sha256": sha256(path.read_bytes()).hexdigest(),
        }
    with atomic_text(out / "manifest.json") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(json.dumps(manifest["splits"], indent=2))


if __name__ == "__main__":
    main()
