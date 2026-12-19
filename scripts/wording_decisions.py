"""Run the chapter-held-out Spanish wording and decision-practice comparisons."""

import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.passage_sft import marked_prompt, read_split, verse_contexts
from project.translation_memory import TrainingMemory, with_examples, words
from scripts.benchmark_model_sizes import write_json
from scripts.prepare_wording_decisions import CHAPTERS, DATA, OUT, STUDY, read
from scripts.run_source_revision import chat_batch, translation_prompt

SOURCE_BASE = "https://bibleread.online/"
BOOKS = {
    "john": "the-gospel-according-to-john",
    "romans": "the-epistle-of-paul-to-the-romans",
    "ephesians": "the-epistle-of-paul-to-the-ephesians",
    "hebrews": "the-epistle-to-the-hebrews",
}
CUES = "A and B are alternative Spanish expressions for the same part of the verse. Choose A if only A preserves the intended reading, B if only B does, or C if both are faithful. Accept changes of idiom and word order that retain the meaning."
SCHEMA = {
    "type": "object",
    "properties": {"choice": {"type": "string", "enum": ["A", "B", "C"]}},
    "required": ["choice"],
    "additionalProperties": False,
}


def tsv(name):
    with (STUDY / name).open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def chapter(vid):
    return vid.rsplit("_", 1)[0]


def source_prompt(row, evidence=""):
    p = marked_prompt(
        row["english"],
        row["before"],
        row["after"],
        original=(row["language"], row["original"]),
    )
    if evidence:
        p = (
            p.removesuffix("Spanish:")
            + f"English editorial background: {evidence}\nKeep the commentary out of the translation.\n\nSpanish:"
        )
    return p


def choice_prompt(row, options, evidence=""):
    body = f"Previous English: {row['before']}\nTarget English: {row['english']}\nFollowing English: {row['after']}\n{row['language']}: {row['original']}\n"
    if evidence:
        body += "English editorial background: " + evidence + "\n"
    return body + CUES + f"\nA. {options[0]}\nB. {options[1]}\nDecision:"


def prepare():
    rows = read_split(DATA, "test")
    ctx = verse_contexts(rows)
    memory = TrainingMemory(DATA)
    assert not {chapter(r["id"]) for r in memory.rows}.intersection(CHAPTERS)
    cases = {r["verse"]: r for r in tsv("cases.tsv")}
    assert len(cases) == 96 and Counter(r["key"] for r in cases.values()) == {
        "one": 64,
        "both": 32,
    }
    panel = []
    for r in rows:
        vid = r["id"]
        if vid not in cases:
            continue
        c = cases[vid]
        examples = [
            {k: p[k] for k in ("id", "input", "output")}
            for p in memory.examples([r["input"]], count=12)
        ]
        assert len(examples) == 12 and not any(
            words(p["output"]) == words(r["output"]) for p in examples
        )
        assert not any(
            words(x) == words(r["output"]) for x in (c["option1"], c["option2"])
        )
        b, n, _ = vid.split("_")
        ref = c["source"]
        if ref.startswith("study"):
            url = SOURCE_BASE + f"life-study-of-the-bible/life-study-of-{b}/{ref[5:]}/"
        else:
            url = SOURCE_BASE + f"note/{BOOKS.get(b, b)}/{n}/#{ref}"
        panel.append(
            dict(
                id=vid,
                english=r["input"],
                before=ctx[vid][0],
                after=ctx[vid][1],
                original=r["original"],
                language=r["language"],
                examples=examples,
                evidence=c["evidence"],
                options=[c["option1"], c["option2"]],
                url=url,
            )
        )
    assert len(panel) == len(cases)
    # Balance primary order within chapter and case type. Both presentations are tested for recognition.
    rng = random.Random(1210)
    for ch in CHAPTERS:
        for kind in ("one", "both"):
            group = [
                r
                for r in panel
                if chapter(r["id"]) == ch and cases[r["id"]]["key"] == kind
            ]
            rng.shuffle(group)
            for i, r in enumerate(group):
                if i % 2:
                    r["options"].reverse()
                r["primary_key"] = "C" if kind == "both" else "AB"[i % 2]
    write_json(STUDY / "panel.json", panel)
    curriculum(rows)


def curriculum(held):
    memory = read_split(DATA, "train")
    ctx = verse_contexts(memory)
    rng = random.Random(910)
    old = {r["id"]: r for r in read(Path("inference/aligned_sft/panel.json"))}
    evidence = read(Path("inference/editor_context/evidence.json"))
    paired = []

    def append(vid, kind, p, t, alt=None, aux=None, bare_alt=None):
        paired.append(
            {
                "id": vid,
                "kind": kind,
                "ordinary": {"prompt": p, "target": " " + t},
                "choices": {
                    "prompt": bare_alt if bare_alt is not None else p,
                    "target": aux if aux is not None else " " + t,
                },
                "decisions": {
                    "prompt": alt if alt is not None else p,
                    "target": aux if aux is not None else " " + t,
                },
            }
        )

    for r in rng.sample(memory, 768):
        p = marked_prompt(
            r["input"], *ctx[r["id"]], original=(r["language"], r["original"])
        )
        append(r["id"], "replay", p, r["output"])
    for j, c in enumerate(tsv("training-options.tsv")):
        vid = c["verse"]
        r = old[vid]
        p = source_prompt(r)
        t = r["reference"]
        assert chapter(vid) not in CHAPTERS
        assert all(
            words(t) != words(h["output"])
            and words(r["english"]) != words(h["input"])
            and r["original"] != h["original"]
            for h in held
        )
        for k in range(2):
            e = evidence[vid][("note", "study")[k]]
            append(vid, "translation", p, t, source_prompt(r, e))
        for k in range(6):
            both = k >= 4
            options = [c["supported"], c["equivalent"] if both else c["competitor"]]
            if k % 2:
                options.reverse()
            label = "C" if both else "AB"[k % 2]
            e = evidence[vid][("note", "study")[(j + k) % 2]] if k in (2, 3, 5) else ""
            append(
                vid,
                "decision",
                p,
                t,
                choice_prompt(r, options, e),
                " " + label + "\nSpanish: " + t,
                bare_alt=choice_prompt(r, options, ""),
            )
    write_json(OUT / "curriculum.json", paired)
    write_json(
        STUDY / "curriculum-manifest.json",
        {
            "records": dict(Counter(x["kind"] for x in paired)),
            "ids": sorted({x["id"] for x in paired}),
            "sha256": sha256((OUT / "curriculum.json").read_bytes()).hexdigest(),
        },
    )


def qwen(name, run):
    from project.full_model import FullBibleTranslator
    import torch

    info = read(run / "run.json")
    if (
        not info["complete"]
        or info["train_sha256"]
        != read(DATA / "manifest.json")["splits"]["train"]["sha256"]
    ):
        raise ValueError("Expected completed checkpoint on the frozen split")
    model = FullBibleTranslator(str(run / info["best_checkpoint"]))
    rows = read(STUDY / "panel.json")
    values = {}
    for mode in ["bare"] if name == "common" else ["bare", "evidence"]:
        for start in range(0, len(rows), 12):
            batch = rows[start : start + 12]
            ps = [
                with_examples(
                    source_prompt(r, r["evidence"] if mode == "evidence" else ""),
                    r["examples"][:2],
                )
                for r in batch
            ]
            vv = model.generate([[r["english"]] for r in batch], prompts=ps)
            for r, v in zip(batch, vv, strict=True):
                values[f"{mode}/{r['id']}"] = vars(v)
        if name == "common":
            continue
        # Score the next label at the final, unpadded token; all labels must be single tokens.
        labels = [
            model.tokenizer.encode(" " + k, add_special_tokens=False) for k in "ABC"
        ]
        assert all(len(x) == 1 for x in labels)
        ids = [x[0] for x in labels]
        for rev in (0, 1):
            for start in range(0, len(rows), 12):
                batch = rows[start : start + 12]
                ps = [
                    choice_prompt(
                        r,
                        r["options"][::-1] if rev else r["options"],
                        r["evidence"] if mode == "evidence" else "",
                    )
                    for r in batch
                ]
                inputs = model.tokenizer(
                    ps, padding=True, add_special_tokens=False, return_tensors="pt"
                ).to(model.device)
                with torch.inference_mode():
                    logits = (
                        model.model(**inputs, use_cache=False)
                        .logits[:, -1, ids]
                        .float()
                        .cpu()
                    )
                for r, lg in zip(batch, logits, strict=True):
                    values[f"choice/{mode}/{rev}/{r['id']}"] = {
                        "choice": "ABC"[int(lg.argmax())],
                        "logits": lg.tolist(),
                    }
    write_json(STUDY / f"qwen-{name}.json", values)


def editor_tasks(stage):
    rows = read(STUDY / "panel.json")
    drafts = read(STUDY / "qwen-common.json")
    choices = read(STUDY / "gemma-choice.json") if stage == "edit" else {}
    result = {}
    for r in rows:
        vid = r["id"]
        for mode in (
            ("bare", "evidence")
            if stage == "choice"
            else ("baseline", "bare", "evidence")
        ):
            ev = r["evidence"] if mode == "evidence" else ""
            if stage == "choice":
                for order in (0, 1):
                    options = r["options"][::-1] if order else r["options"]
                    result[f"{mode}/{order}/{vid}"] = with_examples(
                        choice_prompt(r, options, ev) + " Return the choice as JSON.",
                        r["examples"],
                    )
                continue
            p = translation_prompt(r, True, False, drafts["bare/" + vid]["text"])
            if mode != "baseline":
                label = json.loads(choices[f"{mode}/0/{vid}"]["text"])["choice"]
                add = f"Two proposed renderings of one phrase:\nA. {r['options'][0]}\nB. {r['options'][1]}\n"
                if ev:
                    add += "English editorial background: " + ev + "\n"
                verdict = (
                    "Both alternatives preserve the reading."
                    if label == "C"
                    else f"The reviewer selected {label}."
                )
                p = (
                    p.removesuffix("Spanish:")
                    + add
                    + verdict
                    + " Check the entire verse against the sources. Keep faithful wording where possible. Return only the final verse.\n\nSpanish:"
                )
            result[f"{mode}/{vid}"] = p
    return result


def editor(stage, shard, shards):
    tasks = editor_tasks(stage)
    merged = {}
    for i in range(shards):
        if shard is not None and i != shard:
            continue
        chunk = {
            k: v
            for k, v in tasks.items()
            if int(sha256(k.encode()).hexdigest()[:8], 16) % shards == i
        }
        path = OUT / f"gemma-{stage}-{i}-of-{shards}.json"
        if shard is None and set(read(path)["outputs"]) != set(chunk):
            raise ValueError("Incomplete shard")
        merged.update(
            chat_batch(
                chunk,
                path,
                "gemma-31b",
                5,
                schema=SCHEMA if stage == "choice" else None,
                context_per_slot=4096,
            )
        )
    if shard is None:
        write_json(STUDY / f"gemma-{stage}.json", merged)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "qwen", "choice", "edit"])
    p.add_argument("--name", choices=["common", "ordinary", "choices", "decisions"])
    p.add_argument("--run", type=Path)
    p.add_argument("--shard", type=int)
    p.add_argument("--shards", type=int, default=4)
    a = p.parse_args()
    if a.stage == "prepare":
        prepare()
    elif a.stage == "qwen":
        qwen(a.name, a.run)
    else:
        editor(a.stage, a.shard, a.shards)
