#!/usr/bin/env python3
"""A controlled full-parameter DPO pilot from a pretrained Spanish SFT checkpoint."""

import argparse
from collections import Counter
import os
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
from torch.nn import functional as F
from transformers import AutoTokenizer

from project.passage_sft import encode_responses, read_split
from project.preference_pairs import make_pairs, reviewed_pairs
from scripts.train_full_sft import (
    build_sharded_model,
    local_batch,
    save_checkpoint,
    write_json,
)


def pair_batches(pairs, tokenizer, world, rank, seed):
    random.Random(seed).shuffle(pairs)
    prompts = [r["prompt"] for r in pairs for _ in (0, 1)]
    targets = [" " + r[key] for r in pairs for key in ("chosen", "rejected")]
    enc = encode_responses(prompts, targets, tokenizer)
    groups = []
    # All ranks must enter FSDP collectives. Trim at most world_size-1 pairs.
    usable = len(pairs) - len(pairs) % world
    for start in range(0, usable, 4 * world):
        local = list(range(start + rank, min(start + 4 * world, usable), world))
        indices = [j for i in local for j in (2 * i, 2 * i + 1)]
        groups.append(indices)
    return enc, groups, usable


def gap(model, batch, indices, pad):
    inputs, _ = local_batch(batch, indices, 0, 1, pad)
    scores = model(*inputs, per_sequence=True).view(-1, 2)
    return scores[:, 0] - scores[:, 1]


@torch.no_grad()
def frozen_gaps(model, data, pad):
    model.eval()
    batch, groups, _ = data
    return [gap(model, batch, indices, pad).detach() for indices in groups]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--data", type=Path, default=Path("data/processed/bible_es"))
    p.add_argument("--lr", type=float, default=5e-7)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument(
        "--reviewed", type=Path, help="Training ballot with bilingual preferences"
    )
    args = p.parse_args()
    device = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    torch.manual_seed(47)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    pad = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    datasets, kinds = {}, {}
    for split, size in (("train", 96), ("validation", 24)):
        rows = read_split(args.data, split)
        pairs = make_pairs(rows, size, seed=47)
        if split == "train" and args.reviewed:
            pairs.extend(reviewed_pairs(args.reviewed, rows))
        datasets[split] = pair_batches(pairs, tokenizer, world, rank, seed=47)
        kinds[split] = dict(Counter(r["kind"] for r in pairs[: datasets[split][2]]))
    model, lm, trainable = build_sharded_model(args.checkpoint, None, device)
    reference = {
        split: frozen_gaps(model, data, pad) for split, data in datasets.items()
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True)
    model.train()
    batch, groups, _ = datasets["train"]
    for i, indices in enumerate(groups):
        optimizer.zero_grad(set_to_none=True)
        margin = gap(model, batch, indices, pad) - reference["train"][i]
        loss = -F.logsigmoid(args.beta * margin).mean()
        loss.backward()
        norm = model.clip_grad_norm_(1.0)
        if not torch.isfinite(norm):
            raise ValueError(f"Nonfinite norm on update {i}")
        optimizer.step()
        if rank == 0 and i % 10 == 0:
            print(f"Update {i + 1}/{len(groups)}", flush=True)
    values = torch.cat(frozen_gaps(model, datasets["validation"], pad))
    base = torch.cat(reference["validation"])
    metrics = torch.stack(
        [
            torch.tensor(len(values), device=device),
            (values > base).sum(),
            (values > 0).sum(),
            (base > 0).sum(),
            (values - base).sum(),
        ]
    ).double()
    dist.all_reduce(metrics)
    n, better, raw, raw_base, delta = metrics.tolist()
    save_checkpoint(model, lm, tokenizer, args.output / "checkpoint", "passage", rank)
    if rank == 0:
        write_json(
            args.output / "run.json",
            dict(
                start=args.checkpoint,
                parameters=trainable,
                lr=args.lr,
                beta=args.beta,
                seed=47,
                steps=len(groups),
                pairs=kinds,
                validation_pairs=int(n),
                increased_relative_preference=int(better),
                higher_raw_logp_before=int(raw_base),
                higher_raw_logp_after=int(raw),
                mean_change_chosen_minus_rejected_logp=delta / n,
                complete=True,
            ),
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
