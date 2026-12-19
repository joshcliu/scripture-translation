"""Passage formatting shared by full-model training, evaluation and translation."""

import hashlib
import json
import random
from itertools import groupby
from pathlib import Path


BASE_MODEL = "Qwen/Qwen3-4B-Base"
BASE_REVISION = "906bfd4b4dc7f14ee4320094d8b41684abff8539"
LANGUAGES = {"es": "Spanish", "zh-hant": "Traditional Chinese", "ja": "Japanese"}
INSTRUCTION = (
    "Translate this Recovery Version scripture from English into {language}. Preserve the "
    "speaker's voice, theological distinctions, emphasis, repetition, and parallel lines. "
    "Give only the translation, with one line per verse."
)


def passage_prompt(verses, language="Spanish"):
    instruction = INSTRUCTION.format(language=language)
    return f"{instruction}\n\nEnglish:\n" + "\n".join(verses) + f"\n\n{language}:"


def parallel_prompt(english, language="Spanish"):
    """Neutral completion format shared by the public-domain training and inference arms."""
    return f"English: {english}\n{language}:"


def encode_parallel(rows, tokenizer):
    return encode_responses(
        [parallel_prompt(r["input"]) for r in rows],
        [" " + r["output"] for r in rows],
        tokenizer,
    )


def read_split(directory, name):
    directory = Path(directory)
    raw = (directory / f"{name}.jsonl").read_bytes()
    manifest = json.loads((directory / "manifest.json").read_text())
    expected = manifest["splits"][name]
    if hashlib.sha256(raw).hexdigest() != expected["sha256"]:
        raise ValueError(f"Checksum mismatch in {name}")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != expected["verses"]:
        raise ValueError(f"Unexpected verse count in {name}")
    return rows


def make_passages(rows, seed=None):
    """Cover every verse once. Never stitch across chapters or missing verse numbers."""
    rng = random.Random(seed)
    runs = []
    for _, items in groupby(rows, lambda r: r["id"].rsplit("_", 1)[0]):
        run = []
        previous = 0
        for row in items:
            number = int(row["id"].rsplit("_", 1)[1])
            if run and number != previous + 1:
                runs.append(run)
                run = []
            run.append(row)
            previous = number
        runs.append(run)
    passages = []
    for run in runs:
        offset = 0
        while offset < len(run):
            size = 3 if seed is None else rng.choice((1, 1, 1, 2, 3, 4))
            passages.append(run[offset : offset + size])
            offset += size
    return passages


def encode_passages(passages, tokenizer):
    prompts = [
        passage_prompt([v["input"] for v in part], LANGUAGES[part[0].get("lang", "es")])
        for part in passages
    ]
    targets = [" " + "\n".join(v["output"] for v in part) for part in passages]
    return encode_responses(prompts, targets, tokenizer)


def marked_prompt(verse, before="", after="", language="Spanish", *, original=None):
    context = []
    if before:
        context.append(f"Previous verse: {before}")
    context.append(f"Verse to translate: {verse}")
    if after:
        context.append(f"Following verse: {after}")
    if original is not None:
        source_language, source_text = original
        if source_language not in ("hebrew", "greek") or not source_text.strip():
            raise ValueError("Expected aligned Hebrew or Greek for the marked verse")
        context.append(
            f"Original {source_language.title()} of the marked verse: {source_text}"
        )
    return (
        INSTRUCTION.format(language=language)
        + "\nTranslate only the marked verse.\n\n"
        + "\n".join(context)
        + f"\n\n{language}:"
    )


def translation_chat_prompt(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def verse_contexts(rows):
    """Pair each verse with at most one consecutive English neighbor on either side."""
    english = {r["id"]: r["input"] for r in rows}
    contexts = {}
    for row in rows:
        chapter, number = row["id"].rsplit("_", 1)
        number = int(number)
        contexts[row["id"]] = (
            english.get(f"{chapter}_{number - 1}", ""),
            english.get(f"{chapter}_{number + 1}", ""),
        )
    return contexts


def encode_marked(rows, tokenizer, *, with_original=False):
    contexts = verse_contexts(rows)
    prompts = [
        marked_prompt(
            r["input"],
            *contexts[r["id"]],
            language=LANGUAGES[r.get("lang", "es")],
            original=(r["language"], r["original"]) if with_original else None,
        )
        for r in rows
    ]
    return encode_responses(prompts, [" " + r["output"] for r in rows], tokenizer)


def encode_responses(prompts, targets, tokenizer):
    inputs = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    outputs = tokenizer(targets, add_special_tokens=False)["input_ids"]
    encoded = []
    for prompt, target in zip(inputs, outputs):
        tokens = prompt + target + [tokenizer.eos_token_id]
        encoded.append((tokens, len(prompt)))
    return encoded


def make_batches(examples, world_size, token_budget, seed):
    """Shuffle length buckets and bound padded tokens per device."""
    rng = random.Random(seed)
    order = list(range(len(examples)))
    rng.shuffle(order)
    batches = []
    for start in range(0, len(order), 768):
        pool = sorted(order[start : start + 768], key=lambda i: len(examples[i][0]))
        batch = []
        for i in pool:
            length = len(examples[i][0])
            if length > token_budget:
                raise ValueError(
                    f"Passage requires {length} tokens, budget is {token_budget}"
                )
            per_rank = len(batch) // world_size + 1
            if batch and per_rank * length > token_budget:
                batches.append(batch)
                batch = []
            batch.append(i)
        if batch:
            batches.append(batch)
    rng.shuffle(batches)
    return batches
