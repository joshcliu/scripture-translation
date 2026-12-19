"""Export and grade fixed meaning-error controls and counterbalanced Spanish wording decisions."""

import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_translation_benchmark import (
    BENCH,
    ROOT,
    digest,
    dump,
    load_json,
    order,
    write_rows,
)
from scripts.translation_benchmark import check_ids, indexed, lines

DIAGNOSTICS = {
    "meaning": "source_revision/calibration.json",
    "wording": "wording_decisions/panel.json",
}
SWAP = {"A": "B", "B": "A", "C": "C"}


def cases(suite, evidence=False):
    name = DIAGNOSTICS[suite]
    path = ROOT / "inference" / name
    if digest(path) != load_json(BENCH / "manifest.json")["diagnostics"][name]:
        raise ValueError("Diagnostic data changed")
    records = []
    for row in load_json(path):
        vid = row["id"]
        common = {k: row[k] for k in ("english", "original", "language")}
        if suite == "meaning":
            code = vid + "/" + row["condition"]
            prompt = {
                **common,
                "verse": vid,
                "reference": row["reference"],
                "translation": row["text"],
            }
            records.append((code, prompt, row["error"]))
        else:
            if evidence:
                common["evidence"] = row["evidence"]
            for flip in (0, 1):
                a, b = row["options"][:: -1 if flip else 1]
                prompt = {
                    **common,
                    "verse": vid,
                    "before": row["before"],
                    "after": row["after"],
                    "A": a,
                    "B": b,
                }
                records.append(
                    (
                        f"{flip}/{vid}",
                        prompt,
                        SWAP[row["primary_key"]] if flip else row["primary_key"],
                    )
                )
    # Opaque public IDs conceal the evaluator condition and the primary option order.
    return {
        order(suite, code).hex()[:20]: (code, prompt, key)
        for code, prompt, key in sorted(records, key=lambda x: order(suite, x[0]))
    }


def score(suite, cases_by_id, predictions):
    check_ids(cases_by_id, predictions)
    decoded = {}
    for k, (code, _, gold) in cases_by_id.items():
        if suite == "meaning":
            val = predictions[k]["error"]
            if type(val) is not bool:
                raise ValueError(f"Expected a boolean at {k}")
        else:
            val = predictions[k]["choice"]
            if val not in SWAP:
                raise ValueError(f"Expected A, B or C at {k}")
        decoded[code] = (val, gold)
    if suite == "meaning":
        result = {}
        for category in ("observed", "edited"):
            subset = [
                (v, g)
                for k, (v, g) in decoded.items()
                if k.split("/")[1].startswith(category + "-")
            ]
            result[category] = {
                "errors": sum(g for _, g in subset),
                "caught": sum(v and g for v, g in subset),
                "faithful": sum(not g for _, g in subset),
                "false_alarms": sum(v and not g for v, g in subset),
            }
        return result
    counts = Counter(
        {
            k: 0
            for k in (
                "items",
                "correct_both_orders",
                "order_disagreements",
                "exclusive",
                "exclusive_correct",
                "both_faithful",
                "both_faithful_correct",
            )
        }
    )
    for k, (val, gold) in decoded.items():
        flip, vid = k.split("/")
        if flip != "0":
            continue
        reverse, rev_gold = decoded["1/" + vid]
        correct = val == gold and reverse == rev_gold
        counts["items"] += 1
        counts["correct_both_orders"] += correct
        counts["order_disagreements"] += val != SWAP[reverse]
        label = "both_faithful" if gold == "C" else "exclusive"
        counts[label] += 1
        counts[label + "_correct"] += correct
    return dict(counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("inputs", "score"))
    p.add_argument("suite", choices=DIAGNOSTICS)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--predictions", type=Path)
    p.add_argument(
        "--evidence",
        action="store_true",
        help="Include the English note on wording tasks",
    )
    args = p.parse_args()
    if args.evidence and args.suite != "wording":
        p.error("--evidence applies to wording")
    data = cases(args.suite, args.evidence)
    if args.action == "inputs":
        write_rows(args.output, ({"id": k, **row} for k, (_, row, _) in data.items()))
    else:
        if not args.predictions:
            p.error("score requires --predictions")
        dump(args.output, score(args.suite, data, indexed(lines(args.predictions))))


if __name__ == "__main__":
    main()
