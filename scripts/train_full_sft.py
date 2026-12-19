#!/usr/bin/env python3
"""Full-parameter Qwen training on English–Spanish scripture passages using torchrun."""

import argparse
import json
import math
import os
from functools import partial
from hashlib import sha256
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.distributed.fsdp import (
    FullStateDictConfig,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers import AutoModelForCausalLM, AutoTokenizer

from project.file_io import atomic_text
from project.passage_sft import (
    BASE_MODEL,
    BASE_REVISION,
    encode_marked,
    encode_parallel,
    encode_passages,
    encode_responses,
    make_batches,
    make_passages,
    read_split,
)


class TranslationLoss(nn.Module):
    def __init__(self, lm):
        super().__init__()
        self.lm = lm

    def forward(self, ids, mask, labels, per_sequence=False):
        hidden = self.lm.model(
            input_ids=ids, attention_mask=mask, use_cache=False
        ).last_hidden_state
        expected = labels[:, 1:]
        supervised = expected != -100
        logits = self.lm.lm_head(hidden[:, :-1][supervised])
        if per_sequence:
            logps = -F.cross_entropy(
                logits.float(), expected[supervised], reduction="none"
            )
            return (
                hidden.new_zeros(expected.shape, dtype=logps.dtype)
                .masked_scatter(supervised, logps)
                .sum(dim=1)
            )
        return F.cross_entropy(logits.float(), expected[supervised], reduction="sum")


def local_batch(examples, indices, rank, world, pad):
    local = indices[rank::world]
    # FSDP collectives need a forward on every rank, including uneven final batches.
    real = bool(local)
    selected = [examples[i] for i in (local or indices[:1])]
    width = max(len(tokens) for tokens, _ in selected)
    ids = torch.full((len(selected), width), pad, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    mask = torch.zeros_like(ids)
    count = 0
    for j, (tokens, first_target) in enumerate(selected):
        n = len(tokens)
        ids[j, :n] = torch.tensor(tokens)
        mask[j, :n] = 1
        labels[j, first_target:n] = ids[j, first_target:n]
        count += n - first_target
    return (ids.cuda(), mask.cuda(), labels.cuda()), (count if real else 0)


@torch.no_grad()
def validate(model, examples, batches, rank, world, pad):
    model.eval()
    totals = torch.zeros(2, dtype=torch.float64, device="cuda")
    for indices in batches:
        batch, count = local_batch(examples, indices, rank, world, pad)
        loss = model(*batch)
        totals[0] += loss.detach() * bool(count)
        totals[1] += count
    dist.all_reduce(totals)
    model.train()
    return (totals[0] / totals[1]).item()


def write_json(path, payload):
    with atomic_text(path) as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def build_sharded_model(checkpoint, revision, local_rank):
    lm = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        revision=revision,
        torch_dtype=torch.float32,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    layer_type = type(lm.model.layers[0])
    trainable = sum(param.numel() for param in lm.parameters() if param.requires_grad)
    if trainable != sum(param.numel() for param in lm.parameters()):
        raise ValueError("Expected all base model parameters to be trainable")
    model = FSDP(
        TranslationLoss(lm),
        device_id=local_rank,
        use_orig_params=True,
        auto_wrap_policy=partial(
            transformer_auto_wrap_policy, transformer_layer_cls={layer_type}
        ),
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        ),
    )
    apply_activation_checkpointing(
        model,
        checkpoint_wrapper_fn=partial(
            checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT
        ),
        check_fn=lambda module: isinstance(module, layer_type),
    )
    return model, lm, trainable


def save_checkpoint(model, lm, tokenizer, destination, prompt_format, rank):
    policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, policy):
        state = model.state_dict()
    if rank == 0:
        weights = {
            key.removeprefix("lm."): value.to(torch.bfloat16)
            for key, value in state.items()
        }
        staging = destination.with_name("." + destination.name + ".partial")
        lm.save_pretrained(staging, state_dict=weights, safe_serialization=True)
        tokenizer.save_pretrained(staging)
        if prompt_format is not None:
            write_json(staging / "translation_format.json", {"format": prompt_format})
        staging.rename(destination)
        del weights
    del state
    dist.barrier()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--data", type=Path, default=Path("data/processed/bible_es"))
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument(
        "--format",
        choices=("passage", "marked", "marked-original", "parallel"),
        default="passage",
    )
    p.add_argument(
        "--match-original-batches",
        action="store_true",
        help="For an English-only marked control, use the same verse batches as original-language SFT",
    )
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--tokens-per-gpu", type=int, default=3072)
    p.add_argument("--seed", type=int, default=37)
    p.add_argument("--paired-curriculum", type=Path)
    p.add_argument("--curriculum-arm", choices=("ordinary", "choices", "decisions"))
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Check the full forward, update, eval and checkpoint path",
    )
    args = p.parse_args()
    if bool(args.paired_curriculum) != bool(args.curriculum_arm):
        p.error("--paired-curriculum and --curriculum-arm must be used together")
    if args.match_original_batches and args.format != "marked":
        p.error("--match-original-batches requires --format marked")
    if min(args.epochs, args.tokens_per_gpu, args.lr) <= 0:
        p.error("--epochs, --lr and --tokens-per-gpu must be positive")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    if args.output.exists():
        raise ValueError(f"Choose a fresh output directory: {args.output}")
    dist.barrier()
    if rank == 0:
        args.output.mkdir(parents=True)
    dist.barrier()
    torch.manual_seed(args.seed)
    revision = BASE_REVISION if args.model == BASE_MODEL else None
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    pad = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    training = read_split(args.data, "train")
    validation = read_split(args.data, "validation")
    paired = {}
    if args.paired_curriculum:
        rows = json.loads(args.paired_curriculum.read_text())
        for arm in ("ordinary", "choices", "decisions"):
            paired[arm] = encode_responses(
                [r[arm]["prompt"] for r in rows],
                [r[arm]["target"] for r in rows],
                tokenizer,
            )
    epochs = []
    for epoch in range(1 if args.smoke else args.epochs):
        if paired:
            examples = paired[args.curriculum_arm]
        elif args.format == "parallel":
            examples = encode_parallel(training, tokenizer)
        elif args.format.startswith("marked"):
            examples = encode_marked(
                training, tokenizer, with_original=args.format == "marked-original"
            )
        else:
            examples = encode_passages(
                make_passages(training, args.seed + epoch), tokenizer
            )
        batch_template = (
            encode_marked(training, tokenizer, with_original=True)
            if args.match_original_batches
            else examples
        )
        if paired:
            batch_template = [
                max(pair, key=lambda x: len(x[0]))
                for pair in zip(*paired.values(), strict=True)
            ]
        batches = make_batches(
            batch_template, world, args.tokens_per_gpu, args.seed + epoch
        )
        if args.smoke:
            batches = sorted(
                batches, key=lambda b: max(len(examples[i][0]) for i in b), reverse=True
            )[:3]
        epochs.append((examples, batches))
    if args.format == "parallel":
        dev = encode_parallel(validation, tokenizer)
    elif args.format.startswith("marked"):
        dev = encode_marked(
            validation, tokenizer, with_original=args.format == "marked-original"
        )
    else:
        dev = encode_passages(make_passages(validation), tokenizer)
    dev_batches = make_batches(dev, world, args.tokens_per_gpu, args.seed)
    if args.smoke:
        dev_batches = dev_batches[:2]
    total_steps = sum(len(batches) for _, batches in epochs)
    if rank == 0:
        print(f"Training for {total_steps} steps on {world} GPUs", flush=True)
    model, lm, trainable = build_sharded_model(args.model, revision, local_rank)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    start = time.monotonic()
    run = {
        "base_model": args.model,
        "base_revision": getattr(lm.config, "_commit_hash", None),
        "trainable_parameters": trainable,
        "world_size": world,
        "lr": args.lr,
        "seed": args.seed,
        "tokens_per_gpu": args.tokens_per_gpu,
        "epochs": len(epochs),
        "format": args.format,
        "match_original_batches": args.match_original_batches,
        "steps": total_steps,
        "train_sha256": json.loads((args.data / "manifest.json").read_text())["splits"][
            "train"
        ]["sha256"],
        "validation_sha256": json.loads((args.data / "manifest.json").read_text())[
            "splits"
        ]["validation"]["sha256"],
        "smoke": args.smoke,
        "checkpoints": [],
    }
    best = float("inf")
    if paired or args.format == "parallel":
        run["batch_order_sha256"] = sha256(
            json.dumps([b for _, b in epochs]).encode()
        ).hexdigest()
        run["supervised_tokens_per_epoch"] = sum(
            len(ids) - offset for ids, offset in epochs[0][0]
        )
        run["input_and_target_tokens_per_epoch"] = sum(
            len(ids) for ids, _ in epochs[0][0]
        )
    if paired:
        run.update(
            curriculum_arm=args.curriculum_arm,
            curriculum_sha256=sha256(args.paired_curriculum.read_bytes()).hexdigest(),
            curriculum_rows=len(rows),
        )

    def record(event):
        if rank == 0:
            event["elapsed_seconds"] = round(time.monotonic() - start, 1)
            with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(event) + "\n")
            print(json.dumps(event), flush=True)

    step = 0
    base_loss = validate(model, dev, dev_batches, rank, world, pad)
    run["base_validation_nll"] = base_loss
    record({"step": 0, "validation_nll": base_loss})
    if rank == 0:
        write_json(args.output / "run.json", run)
    for epoch, (examples, batches) in enumerate(epochs, start=1):
        for index, indices in enumerate(batches, start=1):
            step += 1
            warmup = max(1, round(total_steps * 0.04))
            progress = max(0, step - warmup) / max(1, total_steps - warmup)
            scale = min(1.0, step / warmup) * (
                0.1 + 0.45 * (1 + math.cos(math.pi * progress))
            )
            for group in optimizer.param_groups:
                group["lr"] = args.lr * scale
            batch, count = local_batch(examples, indices, rank, world, pad)
            total_tokens = sum(len(examples[i][0]) - examples[i][1] for i in indices)
            optimizer.zero_grad(set_to_none=True)
            loss = model(*batch) * bool(count)
            (loss * (world / total_tokens)).backward()
            norm = model.clip_grad_norm_(1.0)
            if not torch.isfinite(norm):
                raise ValueError(f"Nonfinite gradient at step {step}")
            optimizer.step()
            if step <= 3 or step % 10 == 0:
                scalar = loss.detach().clone()
                dist.all_reduce(scalar)
                record(
                    {
                        "step": step,
                        "epoch": epoch,
                        "train_nll": scalar.item() / total_tokens,
                        "lr": args.lr * scale,
                        "target_tokens": total_tokens,
                        "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    }
                )
            if (
                (not paired or step == total_steps)
                and index in {len(batches) // 2, len(batches)}
                and (not args.smoke or index == len(batches))
            ):
                current = validate(model, dev, dev_batches, rank, world, pad)
                record({"step": step, "epoch": epoch, "validation_nll": current})
                if current < best:
                    best = current
                    destination = args.output / f"step-{step}"
                    save_checkpoint(
                        model, lm, tokenizer, destination, args.format, rank
                    )
                    run["best_checkpoint"] = destination.name
                run["checkpoints"].append({"step": step, "validation_nll": current})
                if rank == 0:
                    write_json(args.output / "run.json", run)
    if rank == 0:
        run["complete"] = True
        write_json(args.output / "run.json", run)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
