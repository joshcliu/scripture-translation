"""Separate what the scripture drafter saw from what the Gemma editor saw."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_source_revision import (
    BASE,
    SUITES,
    chat_batch,
    judge_prompt,
    translation_prompt,
)
from scripts.benchmark_model_sizes import write_json


def read(path):
    return json.loads(path.read_text())


def make_ballot(out, outputs, arms):
    ballot, key = [], {}
    for row in read(out / "blind-ballot.json"):
        vid = row["id"]
        previous = {s: c for c, s in row["candidates"].items()}
        texts = {arm: outputs[f"{arm}/{vid}"]["text"] for arm in arms}
        fresh = sorted(set(texts.values()) - set(previous))
        random.Random("5439/" + vid).shuffle(fresh)
        labels = {s: f"N{i}" for i, s in enumerate(fresh, 1)}
        key[vid] = {arm: previous.get(s) or labels[s] for arm, s in texts.items()}
        ballot.append({**row, "candidates": {c: s for s, c in labels.items()}})
    write_json(out / "cross-ballot.json", ballot)
    write_json(out / "cross-key.json", key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["generate", "score", "reading"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--slots", type=int, default=10)
    args = parser.parse_args()
    out = args.output
    panel = read(BASE / "panel.json")
    protocol = read(BASE / "cross-protocol.json")
    arms = protocol["new_arms"]
    if args.stage == "reading":
        key = read(out / "cross-key.json")
        old = read(out / "blind-assessment.json")
        new = read(out / "cross-assessment.json")
        ballots = {r["id"]: r["candidates"] for r in read(out / "cross-ballot.json")}
        if set(key) != set(new) or any(set(new[v]) - set(ballots[v]) for v in new):
            raise ValueError("Incomplete or unknown blind labels")
        errors = {
            arm: [
                v
                for v, choices in key.items()
                if choices[arm] in (old[v]["errors"] | new[v])
            ]
            for arm in arms
        }
        write_json(out / "cross-reading-scores.json", errors)
        return
    drafts = read(out / "drafts.json")
    if args.stage == "generate":
        tasks = {}
        for arm, (original, parent) in arms.items():
            for row in panel:
                vid = row["id"]
                draft = drafts[f"{parent}/{vid}"]["text"] if parent else None
                tasks[f"{arm}/{vid}"] = translation_prompt(row, original, False, draft)
        outputs = chat_batch(tasks, out / "cross-editor.json", "gemma-31b", args.slots)
        make_ballot(out, outputs, arms)
        return
    from sacrebleu.metrics import CHRF
    from scripts.score_source_revision import bootstrap, system_scores

    previous = drafts | read(out / "editor.json")["outputs"]
    flags = read(out / "verdicts.json")
    new_outputs = read(out / "cross-editor.json")["outputs"]
    prompts, lookup, known = {}, {}, {}
    for row in panel:
        vid = row["id"]
        for arm in SUITES:
            k = f"{arm}/{vid}"
            known[vid, previous[k]["text"]] = flags[k]
        for arm in arms:
            k = f"{arm}/{vid}"
            text = new_outputs[k]["text"]
            if (vid, text) in known:
                flags[k] = known[vid, text]
                continue
            prompt = judge_prompt(row, text)
            digest = sha256(prompt.encode()).hexdigest()
            prompts[digest] = prompt
            lookup[k] = digest
    results = chat_batch(
        prompts, out / "cross-judge.json", "qwen-4b", args.slots, judge=True
    )
    flags.update({k: results[d] for k, d in lookup.items()})
    scored = list(arms) + ["revise-en", "revise-original", "direct-original"]
    systems, details = system_scores(
        panel, previous | new_outputs, flags, scored, CHRF(word_order=2)
    )
    paired = {
        f"{a} minus {b}": bootstrap(panel, details[b], details[a])
        for a, b in protocol["comparisons"]
    }
    write_json(out / "cross-scores.json", {"systems": systems, "paired": paired})


if __name__ == "__main__":
    main()
