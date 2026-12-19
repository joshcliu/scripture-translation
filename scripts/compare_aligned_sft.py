"""Compare matched full-SFT drafts and identical Gemma revision on fresh chapters."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.passage_sft import marked_prompt, read_split, verse_contexts
from project.translation_memory import TrainingMemory, with_examples
from scripts.benchmark_model_sizes import write_json
from scripts.run_source_revision import chat_batch, judge_prompt, translation_prompt

ARMS = ("english", "original")
SYSTEMS = [f"{stage}-{arm}" for stage in ("draft", "revised") for arm in ARMS]
DATA = Path("results/aligned-sft-data")


def read(path):
    return json.loads(path.read_text())


def key(s):
    return sha256(s.encode()).hexdigest()


def make_panel(data, out):
    test = read_split(data, "test")
    contexts = verse_contexts(test)
    memory = TrainingMemory(data)
    panel = []
    held = {r["id"].rsplit("_", 1)[0] for r in test}
    if any(r["id"].rsplit("_", 1)[0] in held for r in memory.rows):
        raise ValueError("Held-out chapter in retrieval index")
    for r in test:
        before, after = contexts[r["id"]]
        examples = [
            {k: e[k] for k in ("id", "input", "output")}
            for e in memory.examples([r["input"]])
        ]
        panel.append(
            dict(
                id=r["id"],
                language=r["language"],
                original=r["original"],
                original_id=r["original_id"],
                english=r["input"],
                reference=r["output"],
                before=before,
                after=after,
                examples=examples,
            )
        )
    write_json(out / "panel.json", panel)


def draft(arm, run, out, panel, data):
    from project.full_model import FullBibleTranslator

    manifest = read(data / "manifest.json")
    info = read(run / "run.json")
    fmt = "marked-original" if arm == "original" else "marked"
    if (
        not info.get("complete")
        or info["format"] != fmt
        or info["train_sha256"] != manifest["splits"]["train"]["sha256"]
    ):
        raise ValueError(
            "Expected the completed full-SFT run for this condition and split"
        )
    model = FullBibleTranslator(str(run / info["best_checkpoint"]))
    outputs = {}
    for i in range(0, len(panel), 24):
        batch = panel[i : i + 24]
        prompts = []
        for r in batch:
            source = (r["language"], r["original"]) if arm == "original" else None
            prompt = marked_prompt(
                r["english"], r["before"], r["after"], original=source
            )
            prompts.append(with_examples(prompt, r["examples"]))
        values = model.generate([[r["english"]] for r in batch], prompts=prompts)
        outputs.update({r["id"]: vars(v) for r, v in zip(batch, values, strict=True)})
    write_json(out / f"draft-{arm}.json", outputs)


def condition_outputs(out, stage):
    if stage == "revised":
        return read(out / "revisions.json")
    return {
        f"draft-{arm}/{k}": v
        for arm in ARMS
        for k, v in read(out / f"draft-{arm}.json").items()
    }


def task_prompts(stage, out, panel):
    drafts = condition_outputs(out, "draft")
    if stage == "judge":
        drafts.update(condition_outputs(out, "revised"))
    rows = {r["id"]: r for r in panel}
    tasks, lookup = {}, {}
    for k, prediction in drafts.items():
        arm, vid = k.split("/")
        row = rows[vid]
        text = prediction["text"]
        if stage == "revise":
            prompt = translation_prompt(row, True, False, text)
            k = f"{arm.replace('draft-', 'revised-')}/{vid}"
        else:
            prompt = judge_prompt(row, text)
        d = key(prompt)
        tasks[d] = prompt
        lookup[k] = d
    return tasks, lookup


def partition(stage, out, panel, shards, shard, slots):
    tasks, lookup = task_prompts(stage, out, panel)
    chunks = [
        {k: v for k, v in tasks.items() if int(k[:8], 16) % shards == i}
        for i in range(shards)
    ]
    files = [out / f"{stage}-{i}-of-{shards}.json" for i in range(shards)]
    if shard is not None:
        chat_batch(
            chunks[shard],
            files[shard],
            "qwen-4b" if stage == "judge" else "gemma-31b",
            slots,
            judge=stage == "judge",
        )
        return
    answers = {}
    for chunk, file in zip(chunks, files, strict=True):
        saved = read(file)["outputs"] if chunk else {}
        if set(saved) != set(chunk):
            raise ValueError(f"Incomplete or stale shard {file}")
        answers.update(saved)
    write_json(
        out / ("flags.json" if stage == "judge" else "revisions.json"),
        {k: answers[d] for k, d in lookup.items()},
    )


def ballot(out, panel, manifest):
    revised = condition_outputs(out, "revised")
    rng = random.Random(91736)
    rows = {r["id"]: r for r in panel}
    passages, decode = [], {}
    for ids in manifest["blind_passages"]:
        labels = list(ARMS)
        rng.shuffle(labels)
        lines = []
        for vid in ids:
            r = rows[vid]
            options = {
                c: revised[f"revised-{arm}/{vid}"]["text"]
                for c, arm in zip("AB", labels)
            }
            lines.append(
                {
                    **{
                        k: r[k]
                        for k in ("id", "language", "english", "reference", "original")
                    },
                    **options,
                }
            )
            decode[vid] = dict(zip("AB", labels))
        passages.append(lines)
    write_json(out / "blind-ballot.json", passages)
    write_json(out / "blind-key.json", decode)


def reading(out):
    import numpy as np

    ballot = read(out / "blind-ballot.json")
    labels = read(out / "blind-key.json")
    assessment = read(out / "blind-assessment.json")
    totals = Counter()
    details = {}
    chapters = defaultdict(list)
    by_language = defaultdict(Counter)
    for passage in ballot:
        chapter_counts = Counter()
        for r in passage:
            vid = r["id"]
            a = assessment[vid]
            issues = a["errors"]
            voice = a["voice"]
            if not set(issues) <= set("AB") or any(
                not note.strip() for note in issues.values()
            ):
                raise ValueError(vid)
            if (issues and voice != "ineligible") or (
                not issues and voice not in ("A", "B", "tie")
            ):
                raise ValueError(f"Inconsistent voice rating: {vid}")
            if r["A"] == r["B"] and (len(issues) == 1 or voice in ("A", "B")):
                raise ValueError(f"Identical translations rated differently: {vid}")
            affected = [labels[vid][c] for c in issues]
            preferred = labels[vid].get(voice, voice)
            for arm in affected:
                chapter_counts["error-" + arm] += 1
            chapter_counts["voice-" + preferred] += 1
            chapter_counts["verses"] += 1
            chapter_counts["identical"] += int(r["A"] == r["B"])
            if len(affected) == 1:
                chapter_counts["error-only-" + affected[0]] += 1
            if len(affected) == 2:
                chapter_counts["both-error"] += 1
            details[vid] = {
                "errors": {labels[vid][c]: v for c, v in issues.items()},
                "voice": preferred,
            }
        totals.update(chapter_counts)
        lang = passage[0]["language"]
        by_language[lang].update(chapter_counts)
        chapters[lang].append(chapter_counts)
    if set(details) != set(assessment):
        raise ValueError("Unexpected reading rows")
    rng = np.random.default_rng(61207)
    draws = np.zeros((3000, 3))
    for group in chapters.values():
        stacked = np.array(
            [
                [
                    c["error-original"] - c["error-english"],
                    c["voice-original"] - c["voice-english"],
                    c["verses"],
                ]
                for c in group
            ]
        )
        draws += stacked[rng.integers(0, len(group), (3000, len(group)))].sum(axis=1)
    intervals = np.percentile(
        100 * draws[:, :2] / draws[:, 2:3], [2.5, 97.5], axis=0
    ).T.tolist()
    write_json(
        out / "reading-scores.json",
        dict(
            totals=dict(totals),
            by_language=by_language,
            verses=len(details),
            paired_per_100_intervals=dict(error=intervals[0], voice_net=intervals[1]),
            details=details,
        ),
    )


def score(out, panel):
    from sacrebleu.metrics import CHRF
    from scripts.score_source_revision import bootstrap, system_scores

    outputs = condition_outputs(out, "draft") | condition_outputs(out, "revised")
    scores, details = system_scores(
        panel, outputs, read(out / "flags.json"), SYSTEMS, CHRF(word_order=2)
    )
    comparisons = [
        ("draft-english", "draft-original"),
        ("revised-english", "revised-original"),
        ("draft-english", "revised-english"),
        ("draft-original", "revised-original"),
    ]
    paired = {
        f"{b} minus {a}": bootstrap(panel, details[a], details[b])
        for a, b in comparisons
    }
    write_json(out / "scores.json", {"systems": scores, "paired": paired})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=("prepare", "draft", "revise", "judge", "ballot", "score", "reading"),
    )
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--run", type=Path)
    p.add_argument("--shards", type=int, default=4)
    p.add_argument(
        "--shard",
        type=int,
        help="Execute this GPU shard; omit to merge completed shards",
    )
    p.add_argument("--slots", type=int, default=10)
    a = p.parse_args()
    if a.shards < 1 or (a.shard is not None and not 0 <= a.shard < a.shards):
        p.error("Invalid shard")
    if a.stage == "prepare":
        return make_panel(a.data, a.out)
    if a.stage == "reading":
        return reading(a.out)
    panel = read(a.out / "panel.json")
    if a.stage == "draft":
        if not a.run or not a.arm:
            p.error("draft requires --run and --arm")
        draft(a.arm, a.run, a.out, panel, a.data)
    elif a.stage in ("revise", "judge"):
        partition(a.stage, a.out, panel, a.shards, a.shard, a.slots)
    elif a.stage == "ballot":
        ballot(a.out, panel, read(a.data / "manifest.json"))
    else:
        score(a.out, panel)


if __name__ == "__main__":
    main()
