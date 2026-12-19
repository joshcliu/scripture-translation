"""Translate a source-only benchmark export with a project full-SFT checkpoint on sketch5."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.full_model import FullBibleTranslator
from project.passage_sft import marked_prompt, passage_prompt
from project.translation_memory import TrainingMemory, with_examples
from scripts.build_translation_benchmark import (
    BENCH,
    VERSION,
    digest,
    dump,
    load_json,
    write_rows,
)
from scripts.translation_benchmark import indexed, lines


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--memory", type=Path, help="Training pool for bilingual retrieval")
    p.add_argument("--examples", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=12)
    args = p.parse_args()
    if args.batch_size < 1 or args.examples < 1:
        p.error("Batch and example counts must be positive")
    if args.output.exists() or args.output.with_suffix(".run.json").exists():
        p.error("Choose a new output file")
    rows = indexed(lines(args.inputs))
    allowed = {
        "id",
        "english",
        "before",
        "after",
        "language",
        "original",
        "original_id",
    }
    if not rows or any(
        set(r) - allowed or not r.get("english", "").strip() for r in rows.values()
    ):
        p.error("Expected a nonempty source-only benchmark export")
    training = load_json(args.checkpoint.parent / "run.json")
    translator = FullBibleTranslator(str(args.checkpoint))
    memory = TrainingMemory(args.memory) if args.memory else None
    prompts, examples = {}, {}
    missing_original = 0
    for vid, r in rows.items():
        en = r["english"]
        original = None
        if translator.prompt_format == "marked-original":
            if r.get("original"):
                original = (r["language"], r["original"])
            else:
                missing_original += 1
        prompt = (
            passage_prompt([en])
            if translator.prompt_format == "passage"
            else marked_prompt(
                en, r.get("before", ""), r.get("after", ""), original=original
            )
        )
        retrieved = memory.examples([en], args.examples) if memory else []
        prompts[vid] = with_examples(prompt, retrieved)
        examples[vid] = [ex["id"] for ex in retrieved]
    if translator.prompt_format == "marked-original" and missing_original == len(rows):
        p.error("Export the original track for this checkpoint")
    ordered = sorted(rows, key=lambda v: len(prompts[v]))
    outputs = {}
    for start in range(0, len(ordered), args.batch_size):
        ids = ordered[start : start + args.batch_size]
        translations = translator.generate(
            [[rows[v]["english"]] for v in ids], prompts=[prompts[v] for v in ids]
        )
        for v, t in zip(ids, translations, strict=True):
            outputs[v] = {
                "id": v,
                "translation": t.text,
                "tokens": t.tokens,
                "stop": t.stop,
                "retrieved_ids": examples[v],
            }
        print(f"{len(outputs)}/{len(rows)}", flush=True)
    write_rows(args.output, (outputs[v] for v in rows))
    retrieval = [digest(args.memory / "train.jsonl")] if memory else []
    protected = load_json(BENCH / "manifest.json")["training_pools"]
    known = {p["train"]["sha256"] for p in protected.values()}
    access = "none"
    if retrieval:
        access = (
            "protected-training-only"
            if retrieval[0] in known
            else "other-bilingual-retrieval"
        )
    dump(
        args.output.with_suffix(".run.json"),
        {
            "version": VERSION,
            "name": args.checkpoint.as_posix(),
            "base_models": [training["base_model"]],
            "project_checkpoints": [
                {k: training[k] for k in ("train_sha256", "validation_sha256")}
            ],
            "training_record_sha256": digest(args.checkpoint.parent / "run.json"),
            "retrieval_sha256": retrieval,
            "target_access": access,
            "prompt_format": translator.prompt_format,
            "examples": args.examples if memory else 0,
            "original_missing_fallback_to_english": missing_original,
            "inputs_sha256": digest(args.inputs),
            "predictions_sha256": digest(args.output),
        },
    )


if __name__ == "__main__":
    main()
