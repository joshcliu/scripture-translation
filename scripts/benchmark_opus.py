"""Generate the plain English-to-Spanish OPUS baseline on a source-only JSONL file."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.file_io import atomic_text
from scripts.build_translation_benchmark import ROOT, VERSION, digest, dump, load_json

MODEL = "Helsinki-NLP/opus-mt-en-es"
REVISION = "5bc4493d463cf000c1f0b50f8d56886a392ed4ab"


def record(inputs, output, transformers_version):
    dump(
        output.with_suffix(".run.json"),
        {
            "version": VERSION,
            "name": "Helsinki OPUS-MT, English verse, four beams",
            "base_models": [MODEL + "@" + REVISION],
            "project_checkpoints": [],
            "retrieval_sha256": [],
            "target_access": "none",
            "reserved_data_excluded": True,
            "transformers": transformers_version,
            "num_beams": 4,
            "max_new_tokens": 256,
            "do_sample": False,
            "inputs_sha256": digest(inputs),
            "predictions_sha256": digest(output),
        },
    )


def main():
    import torch
    from transformers import MarianMTModel, MarianTokenizer, __version__

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--model", default=MODEL, help="Pinned repository or a matching local directory"
    )
    args = p.parse_args()
    rows = [json.loads(line) for line in args.inputs.read_text().splitlines()]
    sources = {r["id"]: r["english"] for r in rows}
    if len(rows) != len(sources) or not rows:
        raise ValueError("Inputs must have unique verse IDs")
    local = Path(args.model)
    if local.is_dir():
        expected = load_json(ROOT / "inference/mt_baselines/manifest.json")["opus"][
            "sha256"
        ]
        if any(digest(local / name) != checksum for name, checksum in expected.items()):
            p.error("Local files differ from the pinned OPUS model")
    elif args.model != MODEL:
        p.error("Use the pinned OPUS repository or its local snapshot")
    kwargs = {"local_files_only": True} if local.is_dir() else {"revision": REVISION}
    tokenizer = MarianTokenizer.from_pretrained(args.model, **kwargs)
    model = MarianMTModel.from_pretrained(args.model, **kwargs).eval()
    torch.set_num_threads(4)
    ordered = sorted(sources, key=lambda k: len(sources[k]))
    by_id = {}
    with torch.inference_mode():
        for start in range(0, len(rows), 12):
            ids = ordered[start : start + 12]
            inputs = tokenizer(
                [sources[k] for k in ids], padding=True, return_tensors="pt"
            )
            generated = model.generate(
                **inputs, num_beams=4, do_sample=False, max_new_tokens=256
            )
            texts = tokenizer.batch_decode(
                generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            for k, tokens, translation in zip(ids, generated, texts, strict=True):
                seq = tokens.tolist()[1:]
                if (
                    tokenizer.eos_token_id not in seq
                    or seq.index(tokenizer.eos_token_id) >= 255
                    or not translation.strip()
                ):
                    raise ValueError(f"Empty or truncated output for {k}")
                by_id[k] = translation.strip()
            if start % 240 == 0:
                print(f"{start + len(ids)}/{len(rows)}", flush=True)
    with atomic_text(args.output) as f:
        for k in sources:
            print(
                json.dumps({"id": k, "translation": by_id[k]}, ensure_ascii=False),
                file=f,
            )
    record(args.inputs, args.output, __version__)


if __name__ == "__main__":
    main()
