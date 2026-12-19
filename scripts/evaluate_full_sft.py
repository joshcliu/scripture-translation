#!/usr/bin/env python3
"""Generate and score every held-out Bible passage with the translation CLI's decoder."""

import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from project.bible_books import OLD_TESTAMENT_BOOKS
from project.file_io import atomic_text
from project.full_model import FullBibleTranslator
from project.passage_sft import (
    make_passages,
    marked_prompt,
    parallel_prompt,
    passage_prompt,
    read_split,
    verse_contexts,
)
from project.translation_memory import TrainingMemory, with_examples


def term_checks(rows):
    # A hit means the edition's term appears somewhere in the generated passage.
    glossary = {
        "lovingkindness": "benevolencia amorosa",
        "compassions": "compasiones",
        "Spirit of reality": "Espíritu de realidad",
        "Comforter": "Consolador",
        "soulish": "anímico",
        "age": "siglo",
        "Son of Man": "Hijo del Hombre",
    }
    checks = {}
    for english, spanish in glossary.items():
        source = re.compile(r"\b" + re.escape(english) + r"\b", re.I)
        target = re.compile(r"\b" + re.escape(spanish) + r"\b", re.I)
        eligible = [
            row
            for row in rows
            if any(
                source.search(a) and target.search(b)
                for a, b in zip(row["source"], row["reference"])
            )
        ]
        checks[english] = {
            "target": spanish,
            "passages": len(eligible),
            "matches": sum(bool(target.search(row["translation"])) for row in eligible),
        }
    return checks


def score(rows):
    from sacrebleu.metrics import CHRF

    metric = CHRF(word_order=2)
    outputs = [r["translation"] for r in rows]
    refs = ["\n".join(r["reference"]) for r in rows]
    chrf = metric.corpus_score(outputs, [refs])
    verbatim_verses = 0
    for out, row in zip(outputs, rows):
        lines = [v.strip() for v in out.splitlines() if v.strip()]
        if len(lines) == len(row["reference"]):
            verbatim_verses += sum(a == b for a, b in zip(lines, row["reference"]))
    poetry = [(out, ref) for out, ref in zip(outputs, refs) if "/" in ref]
    divine_name = [
        (out, ref)
        for r, out, ref in zip(rows, outputs, refs)
        if any("Jehovah" in v for v in r["source"]) and "Jehová" in ref
    ]
    return {
        "passages": len(rows),
        "verses": sum(len(r["ids"]) for r in rows),
        "chrf_pp": chrf.score,
        "verbatim_verses": verbatim_verses,
        "verbatim_passages": sum(out == ref for out, ref in zip(outputs, refs)),
        "metric": str(metric.get_signature()),
        "empty": sum(not s for s in outputs),
        "token_limit": sum(r["stop"] == "token_limit" for r in rows),
        "verse_line_count_matches": sum(
            len([v for v in s.splitlines() if v.strip()]) == len(r["ids"])
            for s, r in zip(outputs, rows)
        ),
        "poetry_break_count_matches": sum(
            a.count("/") == b.count("/") for a, b in poetry
        ),
        "passages_with_poetry_breaks": len(poetry),
        "jehova_count_matches": sum(
            a.count("Jehová") == b.count("Jehová") for a, b in divine_name
        ),
        "passages_with_divine_name": len(divine_name),
        "term_presence": term_checks(rows),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--data", type=Path, default=Path("data/processed/bible_es"))
    p.add_argument("--split", choices=("validation", "test"), default="test")
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument(
        "--retrieval",
        action="store_true",
        help="Add two examples from training English BM25 search",
    )
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("--batch-size must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    data = read_split(args.data, args.split)
    parts = make_passages(data)
    translator = FullBibleTranslator(args.checkpoint)
    original = translator.prompt_format == "marked-original"
    marked = original or translator.prompt_format == "marked"
    single = marked or translator.prompt_format == "parallel"
    if original and any(not r.get("original") or not r.get("language") for r in data):
        p.error("This checkpoint requires --data with aligned original-language rows")
    units = [[r] for r in data] if single else parts
    contexts = verse_contexts(data) if marked else {}
    memory = TrainingMemory(args.data) if args.retrieval else None
    prompts, examples = [], []
    for unit in units:
        verses = [r["input"] for r in unit]
        if marked:
            prompt = marked_prompt(
                verses[0],
                *contexts[unit[0]["id"]],
                original=(unit[0]["language"], unit[0]["original"])
                if original
                else None,
            )
        elif single:
            prompt = parallel_prompt(verses[0])
        else:
            prompt = passage_prompt(verses)
        retrieved = memory.examples(verses) if memory else []
        prompts.append(with_examples(prompt, retrieved))
        examples.append([r["id"] for r in retrieved])
    order = sorted(
        range(len(units)), key=lambda i: sum(len(r["input"]) for r in units[i])
    )
    predictions = {}
    for start in range(0, len(order), args.batch_size):
        indices = order[start : start + args.batch_size]
        sources = [[r["input"] for r in units[i]] for i in indices]
        outputs = translator.generate(sources, prompts=[prompts[i] for i in indices])
        for i, out in zip(indices, outputs):
            predictions[units[i][0]["id"]] = (out, examples[i])
        print(f"{len(predictions)}/{len(units)} units", flush=True)
    old = {book.lower() for book in OLD_TESTAMENT_BOOKS}
    ordered = []
    for part in parts:
        ids = [r["id"] for r in part]
        items = [predictions[key] for key in (ids if single else ids[:1])]
        outputs = [item[0] for item in items]
        ordered.append(
            {
                "ids": ids,
                "source": [r["input"] for r in part],
                "reference": [r["output"] for r in part],
                "testament": "OT" if ids[0].split("_")[0] in old else "NT",
                "translation": "\n".join(out.text for out in outputs),
                "tokens": sum(out.tokens for out in outputs),
                "stop": "token_limit"
                if any(out.stop == "token_limit" for out in outputs)
                else outputs[-1].stop,
                "retrieved_ids": [item[1] for item in items],
            }
        )
    with atomic_text(args.output / "predictions.jsonl") as handle:
        for row in ordered:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    metrics = {
        "checkpoint": args.checkpoint,
        "split": args.split,
        "format": translator.prompt_format,
        "retrieval": args.retrieval,
        "split_sha256": json.loads((args.data / "manifest.json").read_text())["splits"][
            args.split
        ]["sha256"],
        "all": score(ordered),
        **{t: score([r for r in ordered if r["testament"] == t]) for t in ("OT", "NT")},
    }
    with atomic_text(args.output / "scores.json") as handle:
        json.dump(metrics, handle, indent=2)
        handle.write("\n")
    print(json.dumps(metrics["all"]), flush=True)


if __name__ == "__main__":
    main()
