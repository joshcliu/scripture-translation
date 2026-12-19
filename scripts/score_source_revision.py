"""Score paired evaluator controls, draft and revision arms, and anonymous readings."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sys
import unicodedata

import numpy as np
from sacrebleu.metrics import CHRF

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_source_revision import BASE, SUITES
from scripts.benchmark_model_sizes import write_json


def tokens(s):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", s))


def edits(out, ref):
    a, b = tokens(out), tokens(ref)
    last = list(range(len(b) + 1))
    for i, token in enumerate(a, 1):
        line = [i]
        for j, expected in enumerate(b, 1):
            line.append(
                min(line[-1] + 1, last[j] + 1, last[j - 1] + (token != expected))
            )
        last = line
    return last[-1], len(b)


def calibrate(results, metric):
    cases = json.loads((BASE / "calibration.json").read_text())
    flags = json.loads((results / "calibration-verdicts.json").read_text())["outputs"]
    scores = {}
    for row in cases:
        key = row["id"], row["condition"]
        counts = edits(row["text"], row["reference"])
        scores[key] = {
            "judge": float(flags["/".join(key)]["error"]),
            "word_edits": counts[0] / counts[1],
            "chrf_loss": 100
            - metric.sentence_score(row["text"], [row["reference"]]).score,
        }
    ids = sorted({r["id"] for r in cases})
    summary = {}
    for group in ("observed", "edited"):
        pos, neg = group + "-error", group + "-faithful"
        for name in ("judge", "word_edits", "chrf_loss"):
            tp = fp = wins = ties = 0
            for vid in ids:
                a, b = scores[vid, pos][name], scores[vid, neg][name]
                wins += int(a > b)
                ties += int(a == b)
                # Fit lexical thresholds on other verses within the same type of control.
                threshold = 0.5
                if name != "judge":
                    training = [
                        (scores[k, condition][name], condition == pos)
                        for k in ids
                        if k != vid
                        for condition in (pos, neg)
                    ]
                    candidates = sorted({v for v, _ in training} | {float("inf")})
                    threshold = max(
                        candidates,
                        key=lambda t: (
                            sum((v >= t) == label for v, label in training),
                            t,
                        ),
                    )
                tp += int(a >= threshold)
                fp += int(b >= threshold)
            summary[f"{group}/{name}"] = dict(
                caught=tp,
                false_alarms=fp,
                strict_pair_wins=wins,
                pair_ties=ties,
                pairs=len(ids),
            )
    write_json(results / "calibration-scores.json", summary)


def bootstrap(panel, before, after):
    chapters = sorted({r["id"].rsplit("_", 1)[0] for r in panel})
    grouped = np.zeros((len(chapters), 4))
    for r in panel:
        a, b = before[r["id"]], after[r["id"]]
        grouped[chapters.index(r["id"].rsplit("_", 1)[0])] += (
            int(b["error"]) - int(a["error"]),
            b["edits"] - a["edits"],
            a["words"],
            1,
        )
    rng = np.random.default_rng(61206)
    totals = np.zeros((3000, 4))
    for lang in ("hebrew", "greek"):
        group = sorted(
            {
                chapters.index(r["id"].rsplit("_", 1)[0])
                for r in panel
                if r["language"] == lang
            }
        )
        totals += grouped[rng.choice(group, size=(len(totals), len(group)))].sum(axis=1)
    return {
        key: dict(
            delta=100 * grouped[:, num].sum() / grouped[:, den].sum(),
            interval=np.percentile(
                100 * totals[:, num] / totals[:, den], [2.5, 97.5]
            ).tolist(),
        )
        for key, num, den in [("flagged_per_100", 0, 3), ("edits_per_100", 1, 2)]
    }


def system_scores(panel, drafts, flags, arms, metric):
    scores, detail = {}, {}
    for arm in arms:
        details = {}
        for row in panel:
            k = row["id"]
            output = drafts[f"{arm}/{k}"]
            text, ref = output["text"], row["reference"]
            n, words = edits(text, ref)
            details[k] = dict(
                edits=n,
                words=words,
                error=flags[f"{arm}/{k}"]["error"],
                exact=text == ref,
                limit=output["stop"] in ("token_limit", "length"),
            )
        detail[arm] = details
        for group in ("all", "hebrew", "greek"):
            group_rows = [r for r in panel if group == "all" or r["language"] == group]
            vals = [details[r["id"]] for r in group_rows]
            scores[arm + "/" + group] = dict(
                verses=len(vals),
                flagged=sum(v["error"] for v in vals),
                exact=sum(v["exact"] for v in vals),
                limit=sum(v["limit"] for v in vals),
                edits_per_100=100
                * sum(v["edits"] for v in vals)
                / sum(v["words"] for v in vals),
                chrf=metric.corpus_score(
                    [drafts[f"{arm}/{r['id']}"]["text"] for r in group_rows],
                    [[r["reference"] for r in group_rows]],
                ).score,
            )
    return scores, detail


def generation(results, metric, protocol):
    panel = json.loads((BASE / "panel.json").read_text())
    flags = json.loads((results / "verdicts.json").read_text())
    drafts = json.loads((results / "drafts.json").read_text())
    drafts.update(json.loads((results / "editor.json").read_text())["outputs"])
    arms = list(SUITES)
    comparisons = list(protocol["main_comparisons"])
    if (results / "decision-verdicts.json").exists():
        decisions = json.loads((results / "decision-cards.json").read_text())
        verdicts = json.loads((results / "decision-verdicts.json").read_text())[
            "outputs"
        ]
        if set(verdicts) == {r["id"] for r in panel}:
            arms.append("evidence-editor")
            comparisons += [
                ["evidence-editor", "draft-original"],
                ["evidence-editor", "revise-three"],
            ]
            for k, card in decisions.items():
                drafts["evidence-editor/" + k] = dict(
                    text=card["text"], stop=drafts["draft-original/" + k]["stop"]
                )
                flags["evidence-editor/" + k] = verdicts[k]
    scores, detail = system_scores(panel, drafts, flags, arms, metric)
    paired = {
        f"{a} minus {b}": bootstrap(panel, detail[b], detail[a]) for a, b in comparisons
    }
    write_json(results / "scores.json", dict(systems=scores, paired=paired))
    ballots, key = [], {}
    for r in panel:
        k = r["id"]
        if k not in protocol["blind_verses"]:
            continue
        unique = defaultdict(list)
        for arm in arms:
            unique[drafts[f"{arm}/{k}"]["text"]].append(arm)
        texts = list(unique)
        random.Random("61206/" + k).shuffle(texts)
        labels = {chr(65 + i): text for i, text in enumerate(texts)}
        ballots.append(
            {
                **{f: r[f] for f in ("id", "english", "original", "reference")},
                "candidates": labels,
            }
        )
        key[k] = {c: unique[text] for c, text in labels.items()}
    write_json(results / "blind-ballot.json", ballots)
    write_json(results / "blind-key.json", key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["calibrate", "generation", "reading"])
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads((BASE / "protocol.json").read_text())
    for filename, digest in protocol["sha256"].items():
        if sha256((BASE / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen inputs differ: {filename}")
    if args.stage == "reading":
        score_reading(args.results, protocol)
        return
    metric = CHRF(word_order=2)
    if args.stage == "calibrate":
        calibrate(args.results, metric)
    else:
        generation(args.results, metric, protocol)


def score_reading(results, protocol):
    key = json.loads((results / "blind-key.json").read_text())
    reading = json.loads((results / "blind-assessment.json").read_text())
    if set(reading) != set(key) or set(key) != set(protocol["blind_verses"]):
        raise ValueError("Incomplete blind reading")
    judgments = defaultdict(dict)
    for verse, assessment in reading.items():
        errors = assessment["errors"]
        preferred = set(assessment["voice"])
        if not (preferred | set(errors)) <= set(key[verse]) or preferred & set(errors):
            raise ValueError(f"Invalid reading labels for {verse}")
        for label, arms in key[verse].items():
            for arm in arms:
                judgments[arm][verse] = dict(
                    error=label in errors, preferred=label in preferred
                )
    systems = {
        arm: dict(
            verses=len(rows),
            with_error=sum(r["error"] for r in rows.values()),
            preferred_including_ties=sum(r["preferred"] for r in rows.values()),
        )
        for arm, rows in judgments.items()
    }
    pairs = list(protocol["main_comparisons"])
    if "evidence-editor" in systems:
        pairs.extend(
            [["evidence-editor", "draft-original"], ["evidence-editor", "revise-three"]]
        )
    changes = {}
    for new, old in pairs:
        changes[f"{new} vs {old}"] = {
            "fixed": [
                v
                for v in key
                if judgments[old][v]["error"] and not judgments[new][v]["error"]
            ],
            "introduced": [
                v
                for v in key
                if not judgments[old][v]["error"] and judgments[new][v]["error"]
            ],
        }
    write_json(results / "reading-scores.json", dict(systems=systems, changes=changes))


if __name__ == "__main__":
    main()
