"""Prepare and run paired Gemma editorial context experiments on the aligned holdout."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.translation_memory import TrainingMemory, words
from scripts.benchmark_model_sizes import write_json
from scripts.compare_aligned_sft import key, read, DATA
from scripts.run_source_revision import chat_batch, translation_prompt

BASE = Path("inference/aligned_sft")
STUDY = Path("inference/editor_context")
OUT = Path("results/editor-context")


def background(cards, vid, condition):
    if condition == "unaided":
        return ""
    source = vid
    if condition == "unrelated":
        others = sorted(
            k for k in cards if k.rsplit("_", 2)[0] != vid.rsplit("_", 2)[0]
        )
        source = others[int(key(vid)[:8], 16) % len(others)]
    fields = ("note", "study") if condition in ("both", "unrelated") else (condition,)
    return "\n".join(cards[source][f] for f in fields)


def prepare(stage):
    panel = read(BASE / "panel.json")
    drafts = read(BASE / "draft-original.json")
    cards = read(STUDY / "evidence.json") if stage != "examples" else {}
    if stage == "extracts":
        cards = read(OUT / "excerpts.json")
    if stage == "spanish":
        excerpts = read(OUT / "excerpts.json")
        cards = {
            vid: {
                **excerpts[vid],
                "choices": options,
                "question": "Which Spanish phrasing best preserves the editorial distinction in this verse?",
            }
            for vid, options in read(STUDY / "spanish-options.json").items()
        }
    memory = TrainingMemory(DATA)
    held = {r["id"].rsplit("_", 1)[0] for r in panel}
    if any(r["id"].rsplit("_", 1)[0] in held for r in memory.rows):
        raise ValueError("Training chapter overlaps holdout")
    tasks, examples = {}, {}
    for row in panel:
        vid = row["id"]
        if stage != "examples" and vid not in cards:
            continue
        pairs = memory.examples([row["english"]], count=12)
        if len(pairs) != 12 or [r["id"] for r in pairs[:2]] != [
            r["id"] for r in row["examples"]
        ]:
            raise ValueError(f"Unexpected retrieval for {vid}")
        if any(words(r["output"]) == words(row["reference"]) for r in pairs):
            raise ValueError(f"Training example repeats the target Spanish at {vid}")
        examples[vid] = [r["id"] for r in pairs]
        if stage in ("probes", "spanish"):
            for condition in ("unaided", "note", "study", "both", "unrelated"):
                card = cards[vid]
                for order in (0, 1):
                    options = card["choices"][:: 1 if order == 0 else -1]
                    # Order is balanced within each verse and arm.
                    evidence = background(cards, vid, condition)
                    tasks[f"{condition}/{vid}/{order}"] = (
                        "Which reading of this passage agrees with Living Stream Ministry's interpretation? "
                        "Choose A or B only.\n"
                        + row["before"]
                        + "\n"
                        + row["english"]
                        + "\n"
                        + row["after"]
                        + "\n"
                        + row["original"]
                        + "\n"
                        + evidence
                        + "\n"
                        + card["question"]
                        + "\nA. "
                        + options[0]
                        + "\nB. "
                        + options[1]
                    )
            continue
        conditions = (
            ("two", "twelve")
            if stage == "examples"
            else ("note", "study", "both", "unrelated")
        )
        if stage == "extracts":
            conditions = ("note", "study", "both")
        for condition in conditions:
            prompt = translation_prompt(
                dict(row, examples=pairs[:2] if condition == "two" else pairs),
                True,
                False,
                drafts[vid]["text"],
            )
            if stage in ("evidence", "extracts"):
                evidence = background(cards, vid, condition)
                prompt = prompt.removesuffix("Spanish:") + (
                    "English interpretive background from the publisher's material. Use it to resolve "
                    "wording where supported by the verse. Keep explanatory material out of the verse.\n"
                    + evidence
                    + "\n\nSpanish:"
                )
            arm = ("excerpt-" + condition) if stage == "extracts" else condition
            tasks[f"{arm}/{vid}"] = prompt
    if stage != "examples" and set(examples) != set(cards):
        raise ValueError("Evidence outside holdout")
    OUT.mkdir(exist_ok=True, parents=True)
    write_json(OUT / f"{stage}-prompts.json", tasks)
    if stage == "examples":
        write_json(STUDY / "retrieval.json", examples)


def run(stage, shard, shards, slots):
    tasks = read(OUT / f"{stage}-prompts.json")
    chunk = {k: v for k, v in tasks.items() if int(key(k)[:8], 16) % shards == shard}
    chat_batch(
        chunk,
        OUT / f"{stage}-{shard}-of-{shards}.json",
        "gemma-31b",
        slots,
        context_per_slot=4096,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "merge"])
    parser.add_argument(
        "stage", choices=["examples", "evidence", "extracts", "probes", "spanish"]
    )
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--slots", type=int, default=5)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.stage)
    elif args.action == "run":
        run(args.stage, args.shard, args.shards, args.slots)
    else:
        tasks = read(OUT / f"{args.stage}-prompts.json")
        answers = {}
        for i in range(args.shards):
            chunk = {
                k: v for k, v in tasks.items() if int(key(k)[:8], 16) % args.shards == i
            }
            path = OUT / f"{args.stage}-{i}-of-{args.shards}.json"
            if set(read(path)["outputs"]) != set(chunk):
                raise ValueError(f"Incomplete shard {i}")
            # Verifies prompt and weight digests, returns cached outputs without starting a server.
            answers.update(
                chat_batch(chunk, path, "gemma-31b", args.slots, context_per_slot=4096)
            )
        write_json(STUDY / f"{args.stage}-outputs.json", answers)


if __name__ == "__main__":
    main()
