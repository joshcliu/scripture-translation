"""Freeze the fresh reading panel and run two matched second-edit workflows."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import secrets
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_translation_benchmark import (
    ROOT,
    SECTIONS,
    digest,
    dump,
    load_json,
    order,
    section,
    write_rows,
)
from scripts.development_editors import MEMORY, STUDY as FIRST
from scripts.run_source_revision import chat_batch, translation_prompt
from scripts.translation_benchmark import Panel, check_ids, indexed, lines
from project.passage_sft import read_split
from project.file_io import atomic_text

STUDY = ROOT / "inference/second_edit"
WORK = ROOT / "results/second-edit-01"
START = FIRST / "edited-original.jsonl"
ARMS = ("starting", "ordinary", "checked")
MANIFEST = STUDY / "panel.json"
MODELS = ROOT / "inference/model_sizes/models.json"
SEED = "second-edit-100-v1"

CHECK = """Audit the Spanish draft against the marked English verse and its available original. Use the English neighbors to resolve references. Identify the most consequential concrete discrepancy, if any. Check who acts or is addressed, quantity, polarity, cause versus purpose, clauses and relations. Compatible idioms, word order, formatting, implied subjects and equivalent names are acceptable. Quote an exact substring of the marked English or original and an exact substring of the draft. For an omission, anchor it in the closest existing draft words. Give a short English explanation. Use action keep and empty strings when there is no concrete error. Return JSON only."""
SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["keep", "repair"]},
        **{k: {"type": "string"} for k in ("source_quote", "draft_quote", "issue")},
    },
    "required": ["action", "source_quote", "draft_quote", "issue"],
    "additionalProperties": False,
}
REPAIR = """Consider the following source check. If the cited discrepancy is real, change the smallest portion necessary to fix it, retaining the rest of the Spanish, its cadence and its verse boundaries. If the draft is already faithful, copy it. Return only the complete Spanish verse."""


def freeze():
    panel = Panel("dev", references=False)
    excluded = set(panel.info["review_ids"]) | set(panel.manifest["quick_ids"])
    previous = [FIRST / "flag-audit.jsonl", ROOT / "inference/model_sizes/models.json"]
    for path in (ROOT / "inference").rglob("*"):
        if STUDY in path.parents:
            continue
        if path.suffix in {".json", ".jsonl", ".md"} and (
            "ballot" in path.name
            or "blind" in path.name
            or "reading" in path.name
            or path.name.startswith("name-regression")
        ):
            previous.append(path)
    ids_pattern = re.compile(r"(?<!\w)([a-z0-9]+_\d+_\d+)(?!\w)")
    for path in sorted(set(previous)):
        excluded.update(ids_pattern.findall(path.read_text()))
    # Previously read panels from other corpus splits are excluded at chapter level as well.
    eligible = [
        v
        for v in panel.ids
        if v not in excluded
        and v.rsplit("_", 1)[0] not in panel.manifest["historical_challenge_chapters"]
    ]
    sizes = Counter(section(v) for v in eligible)
    extra = set(sorted(SECTIONS, key=lambda s: order(SEED + "/quotas", s))[:4])
    ids = []
    for s in SECTIONS:
        pool = [v for v in eligible if section(v) == s]
        ids.extend(sorted(pool, key=lambda v: order(SEED, v))[: 12 + int(s in extra)])
    assert len(set(ids)) == 100
    manifest = {
        "version": SEED,
        "base_split": "dev",
        "ids": ids,
        "eligible_by_section": sizes,
        "sample_by_section": Counter(section(v) for v in ids),
        "excluded_development_ids": sorted(set(panel.ids) - set(eligible)),
        "baseline_sha256": digest(START),
        "source_sha256": panel.info["input_sha256"],
        "retrieval_sha256": panel.manifest["training_pools"]["aligned"]["train"][
            "sha256"
        ],
        "models": load_json(MODELS)["models"]["gemma-31b"],
        "decoding": {
            "temperature": 0,
            "seed": 61206,
            "context_per_slot": 4096,
            "slots": 5,
        },
        "design": "English plus aligned original Qwen after one Gemma revision as starting text. Ordinary repeats the original Gemma editor using the identical twelve training examples. Checked audits the starting text without a published target, then conditionally applies one quote-anchored repair with the same editor and examples. Keep verdicts and unanchored checks copy the starting text.",
        "reading": "Independent anonymous labels per verse with identical candidates merged. Review a marked verse in its English passage window with published Spanish and available original. Mark consequential errors and rank faithful outputs for register, cadence, emphasis and parallelism, allowing ties. Primary paired outcomes are erroneous verses corrected or introduced, and voice preference among mutually faithful pairs. Use a section-stratified chapter bootstrap. A second automated reader supplies a sensitivity check.",
    }
    if MANIFEST.exists() and load_json(MANIFEST) != manifest:
        raise ValueError("Frozen manifest differs")
    dump(MANIFEST, manifest)


def inputs():
    m = load_json(MANIFEST)
    p = Panel("dev", references=False)
    if (
        digest(START) != m["baseline_sha256"]
        or p.info["input_sha256"] != m["source_sha256"]
        or digest(MEMORY / "train.jsonl") != m["retrieval_sha256"]
    ):
        raise ValueError("Frozen input changed")
    starts = indexed(lines(START))
    train = indexed(read_split(MEMORY, "train"))
    rows = {}
    for v in m["ids"]:
        ex = starts[v]["retrieved_ids"]
        if len(set(ex)) != 12:
            raise ValueError(v)
        rows[v] = {
            **p.full[v],
            "draft": starts[v]["translation"],
            "examples": [train[i] for i in ex],
        }
    return rows


def audit(rows, cache):
    tasks = {}
    for v, row in rows.items():
        payload = {
            k: row[k]
            for k in ("before", "english", "after", "language", "original", "draft")
            if k in row
        }
        tasks[v] = CHECK + "\n" + json.dumps(payload, ensure_ascii=False)
    raw = chat_batch(tasks, cache, "gemma-31b", 5, schema=SCHEMA, context_per_slot=4096)
    check_ids(rows, raw)
    checks = {v: json.loads(result["text"]) for v, result in raw.items()}
    decisions = {}
    for v, c in checks.items():
        decisions[v] = "keep"
        if c["action"] == "repair":
            sq = c["source_quote"].strip()
            dq = c["draft_quote"].strip()
            row = rows[v]
            grounded = (
                bool(sq and dq and c["issue"].strip())
                and dq in row["draft"]
                and (sq in row["english"] or sq in row.get("original", ""))
            )
            decisions[v] = "repair" if grounded else "unanchored"
    return checks, decisions


def controls():
    from project.passage_sft import verse_contexts
    from scripts.benchmark_diagnostics import cases
    from scripts.build_translation_benchmark import DATA

    ctx = verse_contexts(
        [
            r
            for split in ("train", "validation", "test")
            for r in read_split(DATA, split)
        ]
    )
    controls = cases("meaning")
    rows = {}
    for k, (_, row, _) in controls.items():
        v = row["verse"]
        rows[k] = {
            **row,
            "draft": row["translation"],
            "before": ctx[v][0],
            "after": ctx[v][1],
        }
    checks, decisions = audit(rows, WORK / "audit-controls.json")
    dump(
        STUDY / "checker-controls.json",
        {
            k: {
                "case": code,
                "expected_error": truth,
                "decision": decisions[k],
                "check": checks[k],
            }
            for k, (code, _, truth) in controls.items()
        },
    )


def generate(arm):
    WORK.mkdir(parents=True, exist_ok=True)
    rows = inputs()
    checks, decisions = (
        audit(rows, WORK / "source-audit.json") if arm == "checked" else ({}, {})
    )
    tasks = {}
    for v, r in rows.items():
        if arm == "checked" and decisions[v] != "repair":
            continue
        prompt = translation_prompt(r, "original" in r, False, r["draft"])
        if arm == "checked":
            prompt = (
                prompt.removesuffix("Spanish:")
                + REPAIR
                + "\n"
                + json.dumps(checks[v], ensure_ascii=False)
                + "\nSpanish:"
            )
        tasks[v] = prompt
    outputs = (
        chat_batch(tasks, WORK / f"{arm}.json", "gemma-31b", 5, context_per_slot=4096)
        if tasks
        else {}
    )
    check_ids(tasks, outputs)
    records = []
    for v, r in rows.items():
        text = outputs[v]["text"] if v in outputs else r["draft"]
        record = {"id": v, "translation": text}
        if arm == "checked":
            record.update(decision=decisions[v], check=checks[v])
        records.append(record)
    write_rows(STUDY / f"{arm}.jsonl", records)


def ballot():
    m = load_json(MANIFEST)
    panel = Panel("dev")
    preds = {"starting": indexed(lines(START))}
    for n in ARMS[1:]:
        preds[n] = indexed(lines(STUDY / f"{n}.jsonl"))
        check_ids(m["ids"], preds[n])
    ballot_path = STUDY / "ballot.jsonl"
    if ballot_path.exists() or (STUDY / "key.json").exists():
        raise ValueError("Ballot already created")
    rng = secrets.SystemRandom()
    ballots = []
    keys = {}
    for v in m["ids"]:
        groups = {}
        for arm, ds in preds.items():
            text = ds[v]["translation"]
            groups.setdefault(text, []).append(arm)
        texts = list(groups)
        rng.shuffle(texts)
        candidates = {chr(65 + i): t for i, t in enumerate(texts)}
        prefix, num = v.rsplit("_", 1)
        context = {
            str(i): panel.full[f"{prefix}_{i}"]["english"]
            for i in range(int(num) - 2, int(num) + 3)
            if f"{prefix}_{i}" in panel.full
        }
        ballots.append(
            {
                **panel.full[v],
                "context": context,
                "reference": panel.refs[v],
                "candidates": candidates,
            }
        )
        keys[v] = {label: groups[t] for label, t in candidates.items()}
    rng.shuffle(ballots)
    write_rows(ballot_path, ballots)
    dump(STUDY / "key.json", {"ballot_sha256": digest(ballot_path), "mapping": keys})
    write_rows(
        STUDY / "ratings-template.jsonl",
        [
            {
                "id": r["id"],
                "ballot_sha256": digest(ballot_path),
                "ranks": dict.fromkeys(r["candidates"]),
                "reason": "",
            }
            for r in ballots
        ],
    )


def reading_packet():
    path = STUDY / "ballot.jsonl"
    with atomic_text(STUDY / "reading-panel.md") as handle:
        print("# Anonymous Spanish scripture reading", file=handle)
        print(
            "\nMark each consequential meaning error with the affected words. "
            "Give those candidates 0. Rank faithful candidates for diction, "
            "cadence and emphasis, using 1 for best and allowing ties. "
            "Record grades in a personal copy of the [template](ratings-template.jsonl).",
            file=handle,
        )
        for i, row in enumerate(lines(path), 1):
            book, chap, verse = row["id"].rsplit("_", 2)
            print(f"\n## {i}. {book.title()} {chap}:{verse}\n", file=handle)
            for num, text in row["context"].items():
                print(
                    f"**{num} {text}**" if num == verse else f"{num} {text}",
                    file=handle,
                )
                print(file=handle)
            if "original" in row:
                print(
                    f"**{row['language'].title()}**  {row['original']}\n", file=handle
                )
            print(f"**Published Spanish**  {row['reference']}\n", file=handle)
            for label, text in row["candidates"].items():
                print(f"**{label}**  {text}\n", file=handle)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=("freeze", "ordinary", "checked", "ballot", "packet", "controls"),
    )
    stage = p.parse_args().stage
    if stage == "freeze":
        freeze()
    elif stage == "ballot":
        ballot()
    elif stage == "controls":
        controls()
    elif stage == "packet":
        reading_packet()
    else:
        generate(stage)
