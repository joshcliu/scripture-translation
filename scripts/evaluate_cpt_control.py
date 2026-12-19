"""Reload the completed control and score held-out Europarl tokens and Spanish continuations."""

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.passage_sft import BASE_MODEL, BASE_REVISION
from scripts.build_translation_benchmark import digest, dump, load_json


def held_pairs(packed, eos):
    # In the second half of validation each sample is EN EOS ES EOS.
    stream = packed[len(packed) // 2 :, 1:].reshape(-1)
    boundaries = np.flatnonzero(stream == eos).tolist()
    start = 0
    pairs = []
    for i in range(0, len(boundaries) - 1, 2):
        middle, last = boundaries[i : i + 2]
        if not start < middle < last - 1:
            raise ValueError("Empty bilingual evaluation segment")
        # Score Spanish words, with the English segment and its EOS supplied as context.
        pairs.append((stream[start:last], middle - start + 1))
        start = last + 1
    return pairs


@torch.inference_mode()
def score_examples(model, examples):
    loss = 0.0
    tokens = 0
    for ids, first in examples:
        x = torch.as_tensor(ids, dtype=torch.long, device="cuda")[None]
        hidden = model.model(input_ids=x, use_cache=False).last_hidden_state[
            :, first - 1 : -1
        ]
        logits = model.lm_head(hidden).float().flatten(0, 1)
        loss += F.cross_entropy(logits, x[0, first:], reduction="sum").item()
        tokens += len(ids) - first
    return {
        "examples": len(examples),
        "tokens": tokens,
        "nll": loss / tokens,
        "perplexity": math.exp(loss / tokens),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    manifest = load_json(a.data / "manifest.json")
    run = load_json(a.run / "run.json")
    if (
        not run["complete"]
        or run["train_targets_seen"] != 5_000_000
        or run["corpus_manifest_sha256"] != digest(a.data / "manifest.json")
    ):
        raise ValueError("Incomplete or mismatched control checkpoint")
    path = a.data / "validation.npy"
    val = manifest["splits"]["validation"]
    if val["sha256"] != digest(path):
        raise ValueError("Validation data changed")
    packed = np.load(path, allow_pickle=False)
    tok = AutoTokenizer.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, local_files_only=True
    )
    pairs = held_pairs(packed, tok.eos_token_id)
    if len(pairs) not in (
        val["mix"]["paired"]["records"],
        val["mix"]["paired"]["records"] - 1,
    ):
        raise ValueError("Unable to recover the recorded aligned validation pairs")
    result = {}
    for name, model_path, revision in [
        ("base", BASE_MODEL, BASE_REVISION),
        ("general", a.run / run["checkpoint"], None),
    ]:
        lm = AutoModelForCausalLM.from_pretrained(
            model_path,
            revision=revision,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            device_map={"": 0},
            attn_implementation="sdpa",
        ).eval()
        if sum(p.numel() for p in lm.parameters()) != run["trainable_parameters"]:
            raise ValueError("Parameter count mismatch")
        result[name] = {
            "all": score_examples(lm, [(r, 1) for r in packed]),
            "spanish_after_english": score_examples(lm, pairs),
        }
        del lm
        torch.cuda.empty_cache()
    dump(
        a.output,
        {
            "validation_sha256": val["sha256"],
            "checkpoint": str(a.run / run["checkpoint"]),
            "systems": result,
        },
    )


if __name__ == "__main__":
    main()
