"""Generate source-only Spanish translations on the public-domain diagnostic."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.full_model import FullBibleTranslator
from project.passage_sft import BASE_MODEL, BASE_REVISION, parallel_prompt, read_split
from scripts.build_translation_benchmark import digest, dump, load_json, write_rows
from scripts.translation_benchmark import indexed, lines

EXAMPLES = ("genesis_1_4", "mark_1_9")
HASHES = {
    "inputs.jsonl": "05110a8a789fd24c84a54ff8567906ce7d2c1ecc9c9c77b07535bf8bb263d003",
    "synthetic-inputs.jsonl": "b4cdcd0eccecf38ad2b11a73ead1303a8e3c59668f1d6cf51d6eea0354bba9cd",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument(
        "--panel", type=Path, default=Path("inference/open_transfer/panel")
    )
    parser.add_argument("--sft", type=Path, help="Completed parallel SFT run")
    parser.add_argument(
        "--general", type=Path, help="Completed Europarl pretraining run"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = BASE_MODEL
    if args.general:
        pretrain = load_json(args.general / "run.json")
        if (
            not pretrain["complete"]
            or pretrain["base_revision"] != BASE_REVISION
            or pretrain["train_targets_seen"] != 5_000_000
            or pretrain["corpus_manifest_sha256"]
            != "d3e9b7dfe7ba766ad10db2712327da96c4430bdb5da280d9a35a017da9df93be"
        ):
            raise ValueError("Expected the completed Europarl control")
        model = str(args.general / pretrain["checkpoint"])
    train_sha = digest(args.data / "train.jsonl")
    if args.sft:
        run = load_json(args.sft / "run.json")
        if (
            not run["complete"]
            or run["base_model"] != model
            or run["smoke"]
            or run["train_sha256"] != train_sha
            or run["format"] != "parallel"
            or run["validation_sha256"] != digest(args.data / "validation.jsonl")
        ):
            raise ValueError("Mismatched SFT run")
        model = str(args.sft / run["best_checkpoint"])
    train = indexed(read_split(args.data, "train"))
    prefix = "".join(
        parallel_prompt(train[vid]["input"]) + " " + train[vid]["output"] + "\n\n"
        for vid in EXAMPLES
    )
    inputs = []
    for name, sha in HASHES.items():
        path = args.panel / name
        if digest(path) != sha:
            raise ValueError(f"Changed panel: {name}")
        inputs.extend(lines(path))
    sources = {k: r["english"] for k, r in indexed(inputs).items()}
    prompts = {k: prefix + parallel_prompt(v) for k, v in sources.items()}
    translator = FullBibleTranslator(model)
    ordered = sorted(sources, key=lambda k: len(sources[k]))
    predictions = {}
    for start in range(0, len(ordered), 16):
        group = ordered[start : start + 16]
        results = translator.generate(
            [[sources[k]] for k in group], prompts=[prompts[k] for k in group]
        )
        for k, result in zip(group, results, strict=True):
            predictions[k] = dict(
                id=k, translation=result.text, tokens=result.tokens, stop=result.stop
            )
        print(f"{len(predictions)}/{len(sources)}", flush=True)
    write_rows(args.output, [predictions[k] for k in sources])
    dump(
        args.output.with_suffix(".run.json"),
        {
            "checkpoint": model,
            "base_revision": BASE_REVISION,
            "general": bool(args.general),
            "sft": bool(args.sft),
            "train_sha256": train_sha,
            "input_files": HASHES,
            "examples": EXAMPLES,
            "decode": "greedy single-verse, 16 per batch",
            "prompts_sha256": hashlib.sha256(
                json.dumps(prompts, sort_keys=True).encode()
            ).hexdigest(),
            "predictions_sha256": digest(args.output),
        },
    )


if __name__ == "__main__":
    main()
