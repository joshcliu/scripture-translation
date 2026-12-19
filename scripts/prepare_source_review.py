"""Freeze matched evaluator controls and a chapter-disjoint bilingual validation panel."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.bible_books import BOOKS
from project.passage_sft import read_split, verse_contexts
from project.translation_memory import TrainingMemory

BASE = Path("inference/source_revision")
DATA = Path("data/processed/bible_es")
REVISION = "2bde52b4c2cfd7056cf4ed07c48969647df79744"
SOURCES = {
    "vref": (
        "metadata/vref.txt",
        "a7575f550dd2260cf707f98c909a551f5b1ef9c0b52e1e3ccce96df1f2dba845",
    ),
    "hebrew": (
        "corpus/hbo-hboWLC.txt",
        "1aaa03f09e261169cbf88084b19f663f342a4f283fbf3fc7ed801802fed036bb",
    ),
    "greek": (
        "corpus/grc-grc_tisch.txt",
        "13cc41e9cd16dc291e1a505e9c03356ef04ff16af0abd966c59f53ad51d5bedb",
    ),
    "rv1909": (
        "corpus/spa-spaRV1909.txt",
        "2c4f25159dec840dbb733331bf671b6c200a2e251d410fb5d09fc65aae3fb2e1",
    ),
}
CODES = """GEN EXO LEV NUM DEU JOS JDG RUT 1SA 2SA 1KI 2KI 1CH 2CH EZR NEH EST
JOB PSA PRO ECC SNG ISA JER LAM EZK DAN HOS JOL AMO OBA JON MIC NAM HAB ZEP HAG ZEC MAL
MAT MRK LUK JHN ACT ROM 1CO 2CO GAL EPH PHP COL 1TH 2TH 1TI 2TI TIT PHM HEB JAS 1PE
2PE 1JN 2JN 3JN JUD REV""".split()


def load_originals(folder):
    columns = {}
    for name, (_, digest) in SOURCES.items():
        raw = (folder / f"scripture-lsm-{name}.txt").read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected BibleNLP file for {name}")
        columns[name] = raw.decode("utf-8-sig").splitlines()
    if len({len(c) for c in columns.values()}) != 1:
        raise ValueError("BibleNLP columns differ in length")
    lookup = {}
    index_by_ref = {ref: i for i, ref in enumerate(columns["vref"])}
    # The WLC export labels these two audited panel verses by Hebrew numbering.
    # metadata/eng.vrs maps English Nahum 2:1–13 to Hebrew 2:2–14.
    panel_offsets = {"NAM 2:11": "NAM 2:12", "NAM 2:12": "NAM 2:13"}
    for index, ref in enumerate(columns["vref"]):
        book, number = ref.split()
        if book not in CODES or not re.fullmatch(r"\d+:\d+", number):
            continue
        position = CODES.index(book)
        lang = "hebrew" if position < 39 else "greek"
        # The Hebrew corpus contains Biblical Aramaic as well. Exclude mixed-language books here.
        if book in ("DAN", "EZR") or ref == "JER 10:11":
            continue
        original_id = panel_offsets.get(ref, ref)
        orig = columns[lang][index_by_ref[original_id]].strip()
        rv = columns["rv1909"][index].strip()
        alphabet = r"[א-ת]" if lang == "hebrew" else r"[Α-ωἀ-῾]"
        if re.search(alphabet, orig) and rv and "<" not in orig + rv:
            vid = BOOKS[position].lower() + "_" + number.replace(":", "_")
            if vid in lookup:
                raise ValueError(f"Duplicate verse {ref}")
            lookup[vid] = dict(
                language=lang,
                original=orig,
                comparator=rv,
                source_id=ref,
                original_id=original_id,
            )
    return lookup


def archive(system):
    if system in ("marked-retrieval", "passage-plain"):
        rows = (
            (Path("inference/robustness") / system / "predictions.jsonl")
            .read_text()
            .splitlines()
        )
        outputs = {}
        for r in map(json.loads, rows):
            lines = r["translation"].splitlines()
            if len(lines) == len(r["ids"]):
                outputs.update(zip(r["ids"], lines))
        return outputs
    raw = Path("inference/model_sizes/validation") / system / "responses.json"
    return {k: v["text"] for k, v in json.loads(raw.read_text())["responses"].items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-files", type=Path, required=True)
    args = p.parse_args()
    originals = load_originals(args.source_files)
    spec = json.loads((BASE / "calibration-spec.json").read_text())
    valid = read_split(DATA, "validation")
    rows = {r["id"]: r for r in valid}
    context = verse_contexts(valid)
    memory = TrainingMemory(DATA)
    cached = {s: archive(s) for v in spec.values() for s in v[:2]}
    calibration = []
    for k, (bad, good, reason, a, b, c, d) in spec.items():
        ref = rows[k]["output"]
        if ref.count(a) != 1 or ref.count(c) != 1:
            raise ValueError(f"Ambiguous calibration edit at {k}")
        for condition, text, provenance, label in [
            ("observed-error", cached[bad][k], bad, True),
            ("observed-faithful", cached[good][k], good, False),
            ("edited-error", ref.replace(a, b), [a, b], True),
            ("edited-faithful", ref.replace(c, d), [c, d], False),
        ]:
            if text == ref:
                raise ValueError(f"Control equals reference: {k}")
            calibration.append(
                dict(
                    id=k,
                    condition=condition,
                    text=text,
                    provenance=provenance,
                    error=label,
                    observed_issue=reason,
                    english=rows[k]["input"],
                    reference=ref,
                    **originals[k],
                )
            )

    excluded = {k.rsplit("_", 1)[0] for k in spec}
    eligible = defaultdict(list)
    for row in valid:
        k = row["id"]
        chapter, num = k.rsplit("_", 1)
        next_id = f"{chapter}_{int(num) + 1}"
        if (
            chapter not in excluded
            and k in originals
            and next_id in originals
            and next_id in rows
        ):
            eligible[chapter].append((k, next_id))
    rng = random.Random(61206)
    panel = []
    for lang in ("hebrew", "greek"):
        pool = sorted(
            c
            for c, pairs in eligible.items()
            if originals[pairs[0][0]]["language"] == lang
        )
        for chapter in rng.sample(pool, 12):
            for k in rng.choice(eligible[chapter]):
                row = rows[k]
                before, after = context[k]
                demos = [
                    dict(id=e["id"], input=e["input"], output=e["output"])
                    for e in memory.examples([row["input"]])
                ]
                panel.append(
                    dict(
                        id=k,
                        english=row["input"],
                        reference=row["output"],
                        before=before,
                        after=after,
                        examples=demos,
                        **originals[k],
                    )
                )
    for filename, obj in [("calibration.json", calibration), ("panel.json", panel)]:
        (BASE / filename).write_text(
            json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
