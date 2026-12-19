"""Score the Gemma context comparison and create/reconcile anonymous Spanish ballots."""

import argparse
from collections import Counter
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.benchmark_model_sizes import write_json
from scripts.compare_editor_context import BASE, STUDY, read

EXAMPLE_ARMS = ["two", "twelve"]
CONTEXT_ARMS = [
    "twelve",
    "note",
    "study",
    "both",
    "unrelated",
    "excerpt-note",
    "excerpt-study",
    "excerpt-both",
]


def load_study():
    panel = {r["id"]: r for r in read(BASE / "panel.json")}
    passages = sum(read(BASE / "manifest.json")["blind_passages"], [])
    cases = list(read(STUDY / "evidence.json"))
    systems = {}
    for stage in ("examples", "evidence", "extracts"):
        systems.update(read(STUDY / f"{stage}-outputs.json"))
    return panel, passages, cases, systems


def ballot():
    panel, passages, cases, outputs = load_study()
    boxes, decode = {}, {}
    for vid in dict.fromkeys(passages + cases):
        arms = list(
            dict.fromkeys(
                (EXAMPLE_ARMS if vid in passages else [])
                + (CONTEXT_ARMS if vid in cases else [])
            )
        )
        values = {arm: outputs[f"{arm}/{vid}"]["text"] for arm in arms}
        texts = sorted(set(values.values()))
        random.Random("892731/" + vid).shuffle(texts)
        options = dict(zip("ABCDEFGHI", texts))
        row = panel[vid]
        boxes[vid] = {
            **{
                k: row[k]
                for k in ("english", "before", "after", "original", "reference")
            },
            "options": options,
        }
        decode[vid] = {
            a: next(k for k, v in options.items() if v == t) for a, t in values.items()
        }
    write_json(STUDY / "ballot.json", boxes)
    write_json(STUDY / "ballot-key.json", decode)


def reading():
    _, passages, cases, _ = load_study()
    ballot = read(STUDY / "ballot.json")
    decode = read(STUDY / "ballot-key.json")
    assessments = read(STUDY / "blind-reading.json")
    if set(assessments) != set(ballot):
        raise ValueError("Incomplete blind review")
    grade = {}
    for vid, row in ballot.items():
        a = assessments[vid]
        tiers, errors = a["voice_tiers"], a["meaning_errors"]
        all_ids = "".join(tiers) + "".join(errors)
        if sorted(all_ids) != sorted(row["options"]) or any(
            not reason for reason in errors.values()
        ):
            raise ValueError(f"Invalid ratings for {vid}")
        grade[vid] = {k: i for i, tier in enumerate(tiers) for k in tier} | {
            k: -1 for k in errors
        }
    scores = {}
    for arm, baseline, ids in [("twelve", "two", passages)] + [
        (arm, "twelve", cases) for arm in CONTEXT_ARMS[1:]
    ]:
        counts = Counter()
        for vid in ids:
            a, b = (grade[vid][decode[vid][k]] for k in (arm, baseline))
            counts["verses"] += 1
            counts["meaning_errors"] += a < 0
            counts["baseline_errors"] += b < 0
            counts["repaired"] += a >= 0 > b
            counts["introduced"] += b >= 0 > a
            if min(a, b) >= 0:
                counts["voice_" + ("win" if a < b else "loss" if a > b else "tie")] += 1
        scores[arm + "-versus-" + baseline] = dict(counts)
    write_json(STUDY / "reading-scores.json", scores)


def score():
    from sacrebleu.metrics import CHRF
    from scripts.score_source_revision import bootstrap, edits

    panel, passages, cases, outputs = load_study()
    summary, groups = {}, {"all": list(panel), "matched": cases}
    metric = CHRF(word_order=2)
    for name, ids in groups.items():
        rows = [panel[k] for k in ids]
        refs = [r["reference"] for r in rows]
        details, totals = {}, {}
        for arm in EXAMPLE_ARMS if name == "all" else ["two", *CONTEXT_ARMS]:
            preds = [outputs[f"{arm}/{vid}"] for vid in ids]
            texts = [p["text"] for p in preds]
            counts = dict(
                zip(
                    ids,
                    (
                        dict(zip(("edits", "words"), edits(t, r)))
                        for t, r in zip(texts, refs)
                    ),
                )
            )
            n = sum(x["edits"] for x in counts.values())
            words = sum(x["words"] for x in counts.values())
            baseline = "two" if name == "all" else "twelve"
            totals[arm] = {
                "n": len(ids),
                "chrF++": metric.corpus_score(texts, [refs]).score,
                "word_edits_per_100": 100 * n / words,
                "exact": sum(t == r for t, r in zip(texts, refs)),
                "comparison_baseline": baseline,
                "different_from_baseline": sum(
                    p["text"] != outputs[f"{baseline}/{vid}"]["text"]
                    for vid, p in zip(ids, preds)
                ),
                "max_prompt_tokens": max(p["prompt_tokens"] for p in preds),
                "incomplete": sum(p["stop"] != "stop" for p in preds),
            }
            details[arm] = {k: {**v, "error": False} for k, v in counts.items()}
        if name == "all":
            totals["paired_edits_interval"] = bootstrap(
                rows, details["two"], details["twelve"]
            )["edits_per_100"]
            totals["paired_chrf"] = paired_chrf(metric, rows, outputs)
            for lang in ("greek", "hebrew"):
                indices = [k for k in ids if panel[k]["language"] == lang]
                totals[lang] = {
                    arm: metric.corpus_score(
                        [outputs[f"{arm}/{v}"]["text"] for v in indices],
                        [[panel[v]["reference"] for v in indices]],
                    ).score
                    for arm in EXAMPLE_ARMS
                }
        summary[name] = totals
    summary["interpretation"] = score_choices("probes", cases)
    summary["spanish_choice"] = score_choices(
        "spanish", list(read(STUDY / "spanish-options.json"))
    )
    write_json(STUDY / "scores.json", summary)


def paired_chrf(metric, rows, outputs):
    import numpy as np

    refs = [r["reference"] for r in rows]
    chapters = sorted({r["id"].rsplit("_", 1)[0] for r in rows})
    indices = [chapters.index(r["id"].rsplit("_", 1)[0]) for r in rows]
    rng = np.random.default_rng(61206)
    sampled = []
    for lang in ("hebrew", "greek"):
        group = sorted({i for i, r in zip(indices, rows) if r["language"] == lang})
        sampled.append(rng.choice(group, size=(3000, len(group))))
    sampled = np.concatenate(sampled, axis=1)
    distributions = []
    points = []
    for arm in EXAMPLE_ARMS:
        candidates = [outputs[f"{arm}/{r['id']}"]["text"] for r in rows]
        stats = np.asarray(metric._extract_corpus_statistics(candidates, [refs]))
        chapter_sums = np.zeros((len(chapters), stats.shape[1]), dtype=int)
        np.add.at(chapter_sums, indices, stats)
        points.append(
            metric._compute_score_from_stats(chapter_sums.sum(axis=0).tolist()).score
        )
        distributions.append(
            np.array(
                [
                    metric._compute_score_from_stats(s.tolist()).score
                    for s in chapter_sums[sampled].sum(axis=1)
                ]
            )
        )
    return {
        "delta": points[1] - points[0],
        "interval": np.percentile(
            distributions[1] - distributions[0], [2.5, 97.5]
        ).tolist(),
    }


def score_choices(stage, cases):
    answers = read(STUDY / f"{stage}-outputs.json")
    probe = {}
    for arm in ("unaided", "note", "study", "both", "unrelated"):
        strict = []
        invalid = 0
        for vid in cases:
            picks = []
            for order in (0, 1):
                t = answers[f"{arm}/{vid}/{order}"]["text"].strip()
                m = re.fullmatch(r"(?i)\**([ab])\**[.\s]*", t)
                invalid += m is None
                picks.append(bool(m and m[1].upper() == "AB"[order]))
            if all(picks):
                strict.append(vid)
        probe[arm] = {
            "correct_both_orders": len(strict),
            "invalid_responses": invalid,
            "misses": sorted(set(cases) - set(strict)),
        }
    return probe


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["score", "ballot", "reading"])
    stage = parser.parse_args().stage
    {"score": score, "ballot": ballot, "reading": reading}[stage]()
