"""Cross-check the complete development run with the project's calibrated local judge."""

import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.development_editors import ARMS, STUDY, WORK, key
from scripts.benchmark_diagnostics import cases, score
from scripts.build_translation_benchmark import ROOT, digest, dump, load_json
from scripts.run_source_revision import chat_batch, judge_prompt
from scripts.translation_benchmark import Panel, check_ids, indexed, lines


def run(shard, shards):
    p = Panel("dev")
    outputs = {n: p.predictions(STUDY / (n + ".jsonl"))[0] for n in ARMS}
    ids = p.ids[shard::shards]
    controls = cases("meaning")
    tasks = {k: judge_prompt(r, r["translation"]) for k, (_, r, _) in controls.items()}
    keys = {}
    for v in ids:
        row = {
            "language": "original",
            "original": "Unavailable",
            **p.full[v],
            "reference": p.refs[v],
        }
        keys[v] = {}
        for name, output in outputs.items():
            ident = key(v, output[v])
            tasks[ident] = judge_prompt(row, output[v])
            keys[v][name] = ident
    cache = WORK / f"judge-{shard}-of-{shards}.json"
    response = chat_batch(tasks, cache, "qwen-4b", 16, judge=True)
    check_ids(tasks, response)
    dump(
        STUDY / f"flags-{shard}-of-{shards}.json",
        {
            "controls": score("meaning", controls, {k: response[k] for k in controls}),
            "cache_sha256": digest(cache),
            "judge_weights_sha256": load_json(
                ROOT / "inference/model_sizes/models.json"
            )["models"]["qwen-4b"]["sha256"],
            "inputs": {n: digest(STUDY / (n + ".jsonl")) for n in ARMS},
            "flags": {
                v: {n: response[k]["error"] for n, k in arms.items()}
                for v, arms in keys.items()
            },
        },
    )


def summarize(shards):
    p = Panel("dev", references=False)
    flags = {}
    controls = []
    for shard in range(shards):
        f = load_json(STUDY / f"flags-{shard}-of-{shards}.json")
        if flags.keys() & f["flags"].keys():
            raise ValueError("Overlapping flags")
        flags.update(f["flags"])
        controls.append(f["controls"])
        if f["inputs"] != {n: digest(STUDY / (n + ".jsonl")) for n in ARMS}:
            raise ValueError("Predictions changed")
    check_ids(p.ids, flags)
    ratings = indexed(lines(STUDY / "ratings.jsonl"))
    keys = load_json(STUDY / "key.json")["mapping"]
    confusion = {n: Counter() for n in ARMS}
    for v, r in ratings.items():
        for label, arms in keys[v].items():
            error = r["ranks"][label] == 0
            for arm in arms:
                confusion[arm][
                    ("caught" if flags[v][arm] else "missed")
                    if error
                    else ("false_alarm" if flags[v][arm] else "both_faithful")
                ] += 1
    dump(
        STUDY / "automatic-meaning.json",
        {
            "verses": len(flags),
            "flags": {n: sum(flags[v][n] for v in flags) for n in ARMS},
            "controls_by_shard": controls,
            "agreement_with_reader": confusion,
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("run", "summarize"))
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--shard", type=int, default=0)
    a = ap.parse_args()
    if not 0 <= a.shard < a.shards:
        ap.error("Invalid shard")
    if a.action == "run":
        run(a.shard, a.shards)
    else:
        summarize(a.shards)
