"""Train the 5M-token causal-language-model arm of the Qwen scripture pilot."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.passage_sft import BASE_MODEL, BASE_REVISION
from scripts.build_translation_benchmark import digest, dump, load_json
from scripts.train_full_sft import build_sharded_model, save_checkpoint

SEED = 37
PEAK_LR = 1e-5
TARGETS_PER_UPDATE = 8000


def blocks(directory, info, split):
    path = directory / f"{split}.npy"
    record = info["splits"][split]
    if digest(path) != record["sha256"]:
        raise ValueError(f"Changed {split} tokens")
    arr = np.load(path, allow_pickle=False)
    if (
        arr.dtype != np.int32
        or arr.shape != (record["blocks"], 1001)
        or record["targets"] != 1000 * len(arr)
    ):
        raise ValueError(f"Unexpected {split} layout")
    return torch.from_numpy(arr)


def compute_loss(model, rows):
    ids = rows.to(device="cuda", dtype=torch.long)
    # The prefix is context only. TranslationLoss scores the next token at all other positions.
    return model(ids, torch.ones_like(ids), ids)


@torch.no_grad()
def validate(model, data, rank, world):
    model.eval()
    # Equal numbers of forwards on every rank for FSDP.
    if len(data) % world:
        raise ValueError("Unbalanced validation blocks")
    total = torch.zeros((), dtype=torch.float64, device="cuda")
    for row in data[rank::world]:
        total += compute_loss(model, row[None]).detach()
    dist.all_reduce(total)
    model.train()
    return float(total) / (1000 * len(data))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    config = load_json(args.data / "manifest.json")
    train = blocks(args.data, config, "train")
    validation = blocks(args.data, config, "validation")
    if (
        config["base_model"] != BASE_MODEL
        or config["revision"] != BASE_REVISION
        or train.shape[0] != 5000
    ):
        raise ValueError("Expected the 5M-token pilot using the pinned Qwen tokenizer")
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    if TARGETS_PER_UPDATE % (world * 1000):
        raise ValueError("Unsupported GPU count for fixed global batch")
    accumulation = TARGETS_PER_UPDATE // (world * 1000)
    if args.output.exists():
        raise ValueError(f"Choose a fresh run directory: {args.output}")
    dist.barrier()
    if rank == 0:
        args.output.mkdir(parents=True)
    dist.barrier()
    torch.manual_seed(SEED)
    model, lm, trainable = build_sharded_model(BASE_MODEL, BASE_REVISION, local)
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, local_files_only=True
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=PEAK_LR, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    steps = train.shape[0] * 1000 // TARGETS_PER_UPDATE
    indices = (
        np.random.default_rng(SEED)
        .permutation(len(train))
        .reshape(steps, accumulation, world)
    )
    start = time.monotonic()
    run = {
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "corpus_manifest_sha256": digest(args.data / "manifest.json"),
        "trainable_parameters": trainable,
        "gpu": torch.cuda.get_device_name(local),
        "world_size": world,
        "recipe": "Full-parameter causal LM, BF16 FSDP, AdamW, 4% warmup and cosine decay to 10% of peak",
        "lr": PEAK_LR,
        "seed": SEED,
        "target_tokens_per_update": TARGETS_PER_UPDATE,
        "steps": steps,
        "checkpoints": [],
        "complete": False,
    }

    def record(event):
        if rank == 0:
            event["elapsed_seconds"] = round(time.monotonic() - start, 1)
            with (args.output / "metrics.jsonl").open("a") as f:
                print(json.dumps(event), file=f)
            print(json.dumps(event), flush=True)

    def evaluate(step):
        loss = validate(model, validation, rank, world)
        if not math.isfinite(loss):
            raise ArithmeticError("Nonfinite validation loss")
        event = {
            "step": step,
            "train_targets_seen": step * TARGETS_PER_UPDATE,
            "validation_nll": loss,
        }
        record(event)
        run["checkpoints"].append(event.copy())
        if rank == 0:
            dump(args.output / "run.json", run)

    evaluate(0)
    warmup = max(1, round(steps * 0.04))
    for step, group in enumerate(indices, 1):
        scale = min(1.0, step / warmup) * (
            0.1
            + 0.45 * (1 + math.cos(math.pi * max(0, step - warmup) / (steps - warmup)))
        )
        for g in optimizer.param_groups:
            g["lr"] = PEAK_LR * scale
        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device="cuda")
        for i in group[:, rank]:
            loss = compute_loss(model, train[int(i)][None])
            (loss * (world / TARGETS_PER_UPDATE)).backward()
            total_loss += loss.detach()
        norm = model.clip_grad_norm_(1.0)
        if not torch.isfinite(norm):
            raise ArithmeticError(f"Nonfinite gradient at {step}")
        optimizer.step()
        if step <= 3 or step % 25 == 0:
            dist.all_reduce(total_loss)
            record(
                {
                    "step": step,
                    "train_targets_seen": step * TARGETS_PER_UPDATE,
                    "train_nll": total_loss.item() / TARGETS_PER_UPDATE,
                    "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                }
            )
        if step in (steps // 2, steps):
            evaluate(step)
    save_checkpoint(model, lm, tokenizer, args.output / "final", None, rank)
    if rank == 0:
        run.update(
            complete=True,
            checkpoint="final",
            train_targets_seen=steps * TARGETS_PER_UPDATE,
            elapsed_seconds=round(time.monotonic() - start, 1),
        )
        dump(args.output / "run.json", run)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
