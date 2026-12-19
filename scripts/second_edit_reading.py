"""Evaluate the second-edit panel with blinded readers and chapter-paired comparisons."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_translation_benchmark import (
    SECTIONS,
    chapter,
    section,
    digest,
    dump,
    load_json,
    write_rows,
)
from scripts.second_edit import ARMS, MANIFEST, MODELS, START, STUDY, WORK
from scripts.run_source_revision import chat_batch
from scripts.translation_benchmark import indexed, lines, check_ids

BALLOT = STUDY / "ballot.jsonl"
RUBRIC = """You are a bilingual English-Spanish scripture reviewer. Read the marked verse in context, its available Hebrew or Greek, and the published Spanish. The anonymous candidates are distinct Spanish renderings of that verse. For each, assess a consequential change to the actor, action, addressee, quantity, negation, relation, omission or addition. Compatible idioms, inferred subjects, capitalization, punctuation and harmless changes in word order can preserve meaning. Give zero to each candidate with a consequential error. Rank the faithful candidates for the Recovery Version's diction, emphasis, rhythm and parallelism, with 1 best. Allow ties. Supply a short reason quoting the key words. If all are erroneous give all zero. If only one is faithful give it 1. Judge each candidate on the whole verse."""


def machine_read():
    ballots = lines(BALLOT)
    grades = []
    sha = digest(BALLOT)
    for size in sorted({len(r["candidates"]) for r in ballots}):
        rows = [r for r in ballots if len(r["candidates"]) == size]
        labels = list(rows[0]["candidates"])
        tasks = {
            r["id"]: RUBRIC
            + " Limit the reason to one short sentence of up to 120 characters."
            + "\n"
            + json.dumps(
                {
                    k: r[k]
                    for k in (
                        "context",
                        "english",
                        "original",
                        "reference",
                        "candidates",
                    )
                    if k in r
                },
                ensure_ascii=False,
            )
            for r in rows
        }
        schema = {
            "type": "object",
            "properties": {
                **{
                    label: {"type": "integer", "enum": list(range(size + 1))}
                    for label in labels
                },
                "reason": {"type": "string", "minLength": 1, "maxLength": 140},
            },
            "required": [*labels, "reason"],
            "additionalProperties": False,
        }
        outputs = chat_batch(
            tasks,
            WORK / f"reader-qwen-{size}.json",
            "qwen-4b",
            12,
            schema=schema,
            context_per_slot=4096,
            max_tokens=1024,
        )
        for v, row in outputs.items():
            scores = json.loads(row["text"])
            reason = scores.pop("reason")
            check_ids(labels, scores)
            order = {x: i + 1 for i, x in enumerate(sorted(set(scores.values()) - {0}))}
            grades.append(
                {
                    "id": v,
                    "ballot_sha256": sha,
                    "ranks": {label: order.get(x, 0) for label, x in scores.items()},
                    "reason": reason,
                }
            )
    check_ids((r["id"] for r in ballots), indexed(grades))
    write_rows(STUDY / "ratings-qwen.jsonl", grades)


def decoded(ballots, key, path):
    ratings = indexed(lines(path))
    check_ids(ballots, ratings)
    result = {}
    for v, row in ratings.items():
        if row["ballot_sha256"] != key["ballot_sha256"] or not row["reason"].strip():
            raise ValueError(f"Missing rationale or stale ballot at {v}")
        ranks = row["ranks"]
        check_ids(ballots[v]["candidates"], ranks)
        if any(type(x) is not int or x < 0 for x in ranks.values()) or sorted(
            set(ranks.values()) - {0}
        ) != list(range(1, max(ranks.values()) + 1)):
            raise ValueError(f"Invalid ranks at {v}")
        result[v] = {
            arm: ranks[label]
            for label, group in key["mapping"][v].items()
            for arm in group
        }
    return result


def compare(ids, grades, a, b):
    import numpy as np

    # Sums within chapters preserve within-chapter dependence in each paired draw.
    data = []
    for v in ids:
        old, new = grades[v][a], grades[v][b]
        data.append(
            [
                1,
                old == 0,
                new == 0,
                old == 0 < new,
                new == 0 < old,
                0 < new < old,
                0 < old < new,
                0 < old == new,
            ]
        )
    arr = np.asarray(data)
    rng = np.random.default_rng(771029)
    samples = np.zeros((5000, arr.shape[1]))
    for s in SECTIONS:
        groups = {}
        for i, v in enumerate(ids):
            if section(v) == s:
                groups.setdefault(chapter(v), []).append(i)
        blocks = np.stack([arr[ix].sum(axis=0) for ix in groups.values()])
        draw = blocks[rng.integers(len(blocks), size=(len(samples), len(blocks)))].sum(
            axis=1
        )
        # Fix each section's weight to its sampling quota.
        samples += draw * (blocks[:, 0].sum() / draw[:, [0]])

    def ci(xs):
        return (
            [round(float(x), 2) for x in np.percentile(xs, [2.5, 97.5])]
            if len(xs)
            else None
        )

    _, old, new, fix, harm, win, lose, tie = map(int, arr.sum(axis=0))
    den = samples[:, 5:].sum(axis=1)
    valid = den > 0
    return {
        "baseline": a,
        "candidate": b,
        "corrected_verses": fix,
        "introduced_verses": harm,
        "still_erroneous": old - fix,
        "net_fewer_erroneous_verses": old - new,
        "net_fewer_per_100_ci": ci(
            100 * (samples[:, 1] - samples[:, 2]) / samples[:, 0]
        ),
        "mutually_faithful": win + lose + tie,
        "candidate_voice_wins": win,
        "baseline_voice_wins": lose,
        "voice_ties": tie,
        "candidate_net_voice_preference_pp_ci": ci(
            100 * (samples[valid, 5] - samples[valid, 6]) / den[valid]
        ),
    }


def score():
    from sacrebleu.metrics import CHRF

    manifest = load_json(MANIFEST)
    inputs = manifest["ids"]
    key = load_json(STUDY / "key.json")
    ballots = indexed(lines(BALLOT))
    check_ids(inputs, ballots)
    check_ids(inputs, key["mapping"])
    if (
        key["ballot_sha256"] != digest(BALLOT)
        or digest(START) != manifest["baseline_sha256"]
    ):
        raise ValueError("Changed ballot or baseline")
    preds = {"starting": indexed(lines(START))}
    for n in ARMS[1:]:
        preds[n] = indexed(lines(STUDY / f"{n}.jsonl"))
        check_ids(inputs, preds[n])
    for v, row in ballots.items():
        mapping = key["mapping"][v]
        check_ids(row["candidates"], mapping)
        if sorted(n for group in mapping.values() for n in group) != sorted(ARMS):
            raise ValueError(v)
        for label, group in mapping.items():
            for n in group:
                if (
                    row["candidates"][label] != preds[n][v]["translation"]
                    or not row["candidates"][label].strip()
                ):
                    raise ValueError(f"Archived output differs from ballot for {v}/{n}")
    metric = CHRF(word_order=2)
    out = {
        "panel_sha256": digest(MANIFEST),
        "ballot_sha256": digest(BALLOT),
        "n": len(inputs),
        "chapters": len(set(map(chapter, inputs))),
        "check_decisions": Counter(r["decision"] for r in preds["checked"].values()),
        "outputs_sha256": {
            n: digest(START if n == "starting" else STUDY / f"{n}.jsonl") for n in ARMS
        },
        "unchanged_from_start": {
            n: sum(
                preds[n][v]["translation"] == preds["starting"][v]["translation"]
                for v in inputs
            )
            for n in ARMS[1:]
        },
        "ordinary_checked_identical": sum(
            preds["ordinary"][v]["translation"] == preds["checked"][v]["translation"]
            for v in inputs
        ),
        "review_model_sha256": load_json(MODELS)["models"]["qwen-4b"]["sha256"],
        "chrf_corpus_on_panel": {
            n: metric.corpus_score(
                [preds[n][v]["translation"] for v in inputs],
                [[ballots[v]["reference"] for v in inputs]],
            ).score
            for n in ARMS
        },
        "readers": {},
    }
    readers = {}
    for who in ("codex", "qwen"):
        path = STUDY / f"ratings-{who}.jsonl"
        grades = decoded(ballots, key, path)
        readers[who] = grades
        out["readers"][who] = {
            "ratings_sha256": digest(path),
            "meaning_errors": {n: sum(grades[v][n] == 0 for v in inputs) for n in ARMS},
            "estimated_percent_eligible_verses_with_error": {
                n: round(
                    100
                    * sum(
                        manifest["eligible_by_section"][s]
                        * mean(grades[v][n] == 0 for v in inputs if section(v) == s)
                        for s in SECTIONS
                    )
                    / sum(manifest["eligible_by_section"].values()),
                    2,
                )
                for n in ARMS
            },
            "comparisons": [
                compare(inputs, grades, a, b) for a, b in combinations(ARMS, 2)
            ],
        }
    out["meaning_agreement"] = {
        n: dict(
            Counter(
                f"codex_{int(readers['codex'][v][n] == 0)}_qwen_{int(readers['qwen'][v][n] == 0)}"
                for v in inputs
            )
        )
        for n in ARMS
    }
    dump(STUDY / "scores.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("machine-read", "score"))
    if p.parse_args().stage == "machine-read":
        machine_read()
    else:
        score()
