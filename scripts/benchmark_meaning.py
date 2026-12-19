"""Compare two translators with a calibrated reference-aware meaning evaluator on sketch5."""

import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.benchmark_diagnostics import cases, score
from scripts.build_translation_benchmark import ROOT, VERSION, dump, load_json, order
from scripts.run_source_revision import chat_batch, judge_prompt
from scripts.translation_benchmark import Panel, check_ids, indexed, lines, read_scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--split", choices=("quick", "dev", "confirmation"), default="quick")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--reading",
        type=Path,
        help="Grade the completed blind reading and compare automated flags with that reader",
    )
    p.add_argument("--slots", type=int, default=8)
    args = p.parse_args()
    if args.slots < 1:
        p.error("Slot count must be positive")
    panel = Panel(args.split)
    systems = {
        n: panel.predictions(path)
        for n, path in (("baseline", args.baseline), ("candidate", args.candidate))
    }
    ids = panel.ids
    truth = {}
    if args.reading:
        key = load_json(args.reading / "key.json")
        if key["split"] != args.split or any(
            key[n]["sha256"] != m["sha256"] for n, (_, m) in systems.items()
        ):
            p.error("Reading does not correspond to the two systems on this split")
        read_scores(args.reading, args.reading / "ratings.jsonl")
        ratings = indexed(lines(args.reading / "ratings.jsonl"))
        ids = panel.info["review_ids"]
        check_ids(ids, ratings)
        truth = {
            v: dict(
                zip(
                    key["order"][v],
                    [ratings[v]["A_error"], ratings[v]["B_error"]],
                    strict=True,
                )
            )
            for v in ids
        }
    # Hash item keys and deduplicate identical outputs on the same verse. System IDs and labels stay out of prompts.
    tasks, locations = {}, {}
    for v in ids:
        row = {
            "language": "original",
            "original": "Unavailable",
            **panel.full[v],
            "reference": panel.refs[v],
        }
        for n, (outputs, _) in systems.items():
            code = order("flag/" + v, outputs[v]).hex()
            tasks[code] = judge_prompt(row, outputs[v])
            locations[n, v] = code
    controls = cases("meaning")
    for k, (_, r, _) in controls.items():
        tasks[k] = judge_prompt(r, r["translation"])
    args.output.mkdir(parents=True, exist_ok=True)
    verdicts = chat_batch(
        tasks, args.output / "verdicts.json", "qwen-4b", args.slots, judge=True
    )
    check_ids(tasks, verdicts)
    flags = {n: {v: verdicts[locations[n, v]]["error"] for v in ids} for n in systems}
    changes = {
        "new_flags": [
            v for v in ids if flags["candidate"][v] and not flags["baseline"][v]
        ],
        "cleared_flags": [
            v for v in ids if flags["baseline"][v] and not flags["candidate"][v]
        ],
    }
    m = load_json(ROOT / "inference/model_sizes/models.json")["models"]["qwen-4b"]
    result = {
        "version": VERSION,
        "split": args.split,
        "verses": len(ids),
        "judge_weights_sha256": m["sha256"],
        "systems": {n: meta for n, (_, meta) in systems.items()},
        "controls": score("meaning", controls, {k: verdicts[k] for k in controls}),
        "flagged": {n: sum(f.values()) for n, f in flags.items()},
        **changes,
        "flags": flags,
    }
    if truth:
        result["agreement_with_blind_reader"] = {}
        for n in systems:
            conf = Counter((truth[v][n], flags[n][v]) for v in ids)
            result["agreement_with_blind_reader"][n] = {
                "caught": conf[True, True],
                "missed": conf[True, False],
                "false_alarms": conf[False, True],
                "both_faithful": conf[False, False],
            }
    dump(args.output / "scores.json", result)
    print(result["flagged"], result["controls"])


if __name__ == "__main__":
    main()
