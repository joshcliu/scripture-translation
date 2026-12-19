#!/usr/bin/env python3
"""Full-parameter Gemma 4 text SFT and paired Spanish generation on two 48 GiB GPUs."""

import argparse
from collections import Counter
import gc
from hashlib import sha256
from pathlib import Path
import random
import sys
import time
import json

import torch
from accelerate import dispatch_model, init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from safetensors import safe_open
from torch.nn import functional as F
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
)
from transformers.optimization import Adafactor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from project.file_io import atomic_text
from project.passage_sft import (
    make_passages,
    marked_prompt,
    read_split,
    translation_chat_prompt,
    verse_contexts,
)
from project.translation_memory import TrainingMemory, with_examples
from scripts.benchmark_model_sizes import testament, write_json
from scripts.evaluate_full_sft import score


def sample_parts(rows, per_testament, seed):
    parts = make_passages(rows)
    rng = random.Random(seed)
    chosen = set()
    for group in ("OT", "NT"):
        pool = [i for i, p in enumerate(parts) if testament(p[0]["id"]) == group]
        chosen.update(rng.sample(pool, per_testament))
    return [p for i, p in enumerate(parts) if i in chosen]


def prepare(rows, contexts, memory, tokenizer):
    examples = []
    for row in rows:
        demos = memory.examples([row["input"]])
        text = marked_prompt(row["input"], *contexts[row["id"]])
        prompt = translation_chat_prompt(tokenizer, with_examples(text, demos))
        examples.append((row, prompt, [d["id"] for d in demos]))
    return examples


def teacher_inputs(examples, tokenizer, turn_end):
    raw = tokenizer([p for _, p, _ in examples], add_special_tokens=False).input_ids
    gold = tokenizer(
        [r["output"] for r, _, _ in examples], add_special_tokens=False
    ).input_ids
    return [
        (prompt + target + [turn_end], len(prompt)) for prompt, target in zip(raw, gold)
    ]


def token_loss(model, batch, pad):
    width = max(len(seq) for seq, _ in batch)
    ids = torch.full((len(batch), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    for i, (seq, offset) in enumerate(batch):
        ids[i, : len(seq)] = torch.tensor(seq)
        mask[i, : len(seq)] = 1
        labels[i, offset : len(seq)] = ids[i, offset : len(seq)]
    targets = labels[:, 1:]
    positions = targets.ne(-100).any(dim=0).nonzero().flatten()
    device = model.get_input_embeddings().weight.device
    gold = targets.index_select(1, positions)
    logits = model(
        input_ids=ids.to(device),
        attention_mask=mask.to(device),
        use_cache=False,
        logits_to_keep=positions.to(device),
    ).logits
    return F.cross_entropy(
        logits.flatten(0, 1).float(), gold.flatten().to(logits.device), reduction="sum"
    ), int(gold.ne(-100).sum())


@torch.no_grad()
def validation_loss(model, examples, pad, batch_size):
    model.eval()
    loss, count = 0.0, 0
    for i in range(0, len(examples), batch_size):
        total, n = token_loss(model, examples[i : i + batch_size], pad)
        loss += total.item()
        count += n
    return loss / count


@torch.inference_mode()
def generate(model, tokenizer, examples, parts, output, batch_size):
    model.eval()
    ordered = sorted(examples, key=lambda e: len(e[1]))
    drafts = {}
    for start in range(0, len(ordered), batch_size):
        batch = ordered[start : start + batch_size]
        x = tokenizer(
            [p for _, p, _ in batch],
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(model.get_input_embeddings().weight.device)
        y = model.generate(
            **x,
            do_sample=False,
            max_new_tokens=256,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )
        ids = y[:, x.input_ids.size(1) :].tolist()
        stops = set(
            model.generation_config.eos_token_id
            if isinstance(model.generation_config.eos_token_id, list)
            else [model.generation_config.eos_token_id]
        )
        for (row, _, retrieved), seq in zip(batch, ids):
            end = next((i + 1 for i, t in enumerate(seq) if t in stops), len(seq))
            text = tokenizer.decode(
                seq[:end], skip_special_tokens=True, clean_up_tokenization_spaces=False
            ).strip()
            drafts[row["id"]] = (
                text,
                end,
                "token_limit" if end == 256 and seq[end - 1] not in stops else "stop",
                retrieved,
            )
        print(f"{output.stem} {len(drafts)}/{len(examples)}", flush=True)
    rows = []
    for part in parts:
        keys = [r["id"] for r in part]
        vals = [drafts[k] for k in keys]
        rows.append(
            {
                "ids": keys,
                "source": [r["input"] for r in part],
                "reference": [r["output"] for r in part],
                "testament": testament(keys[0]),
                "translation": "\n".join(d[0] for d in vals),
                "tokens": sum(d[1] for d in vals),
                "stop": "token_limit"
                if any(d[2] == "token_limit" for d in vals)
                else "stop",
                "retrieved_ids": [d[3] for d in vals],
            }
        )
    with atomic_text(output) as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return score(rows)


def install_optimizers(model, lr):
    seen = Counter()
    handles = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            raise ValueError(f"Frozen text parameter: {name}")
        # The tied vocabulary matrix is too large for Adafactor's transient FP32 copies on GPU.
        target = (
            torch.nn.Parameter(param.detach().cpu())
            if param.numel() > 300_000_000
            else param
        )
        optimizer = Adafactor(
            [target],
            lr=lr,
            relative_step=False,
            scale_parameter=False,
            warmup_init=False,
            weight_decay=0.0,
        )

        def update(p, *, t=target, opt=optimizer, key=name):
            if t is not p:
                t.grad = p.grad.detach().cpu()
            opt.step()
            if t is not p:
                with torch.no_grad():
                    p.copy_(t)
            opt.zero_grad(set_to_none=True)
            p.grad = None
            seen[key] += 1

        handles.append(param.register_post_accumulate_grad_hook(update))
    return handles, seen


def parameter_sample(model):
    return torch.cat(
        [
            p.detach()
            .flatten()[torch.arange(32, device=p.device) * (p.numel() - 1) // 31]
            .cpu()
            for p in model.parameters()
        ]
    )


def verify_pretrained_text(model, folder):
    """Check shapes and actual values in the text tensors of the multimodal release."""
    mapping = json.loads((folder / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    prefix = "model.language_model."
    weights = model.state_dict()
    count = 0
    for shard in sorted(set(mapping.values())):
        with safe_open(str(folder / shard), framework="pt") as source:
            for key in source.keys():
                if not key.startswith(prefix):
                    continue
                actual = weights["model." + key.removeprefix(prefix)]
                tensor = source.get_slice(key)
                region = tuple(slice(0, min(4, n)) for n in actual.shape)
                if list(actual.shape) != tensor.get_shape() or not torch.equal(
                    actual[region].cpu(), tensor[region].to(actual.dtype)
                ):
                    raise ValueError(f"Pretrained text tensor differs: {key}")
                count += 1
    if not count:
        raise ValueError("No text tensors found in native checkpoint")
    return count


def load_text_model(folder):
    config = AutoConfig.from_pretrained(folder).text_config
    if config.model_type != "gemma4_text" or config.num_hidden_layers != 60:
        raise ValueError("Expected Gemma 4 31B text backbone")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(
            config, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
    # Name every module explicitly so multimodal source prefixes cannot default to GPU 0.
    devices = {"lm_head": 0}
    for name, module in model.model.named_children():
        if name == "layers":
            devices.update(
                {f"model.layers.{i}": int(i >= 18) for i in range(len(module))}
            )
        else:
            devices[f"model.{name}"] = 0

    def device(key):
        return int(key.startswith("model.layers.") and int(key.split(".")[2]) >= 18)

    expected = model.state_dict()
    loaded = set()
    mapping = json.loads((folder / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    prefix = "model.language_model."
    for shard in sorted(set(mapping.values())):
        with safe_open(str(folder / shard), framework="pt") as source:
            for key in source.keys():
                if key.startswith(prefix):
                    name = "model." + key.removeprefix(prefix)
                    value = source.get_tensor(key)
                    if name in loaded or expected[name].shape != value.shape:
                        raise ValueError(f"Invalid tensor {name}")
                    set_module_tensor_to_device(
                        model,
                        name,
                        device(name),
                        value=value,
                        dtype=expected[name].dtype,
                    )
                    loaded.add(name)
        print(f"Loaded {len(loaded)} text tensors through {shard}", flush=True)
    if set(expected) - loaded != {"lm_head.weight"} or not config.tie_word_embeddings:
        raise ValueError(f"Incomplete text backbone: {set(expected) - loaded}")
    model.lm_head.weight = model.model.embed_tokens.weight
    for name, buf in list(model.named_buffers()):
        if buf.device.type == "cpu":
            set_module_tensor_to_device(model, name, device(name), value=buf)
    model.generation_config = GenerationConfig.from_pretrained(folder)
    return dispatch_model(model, device_map=devices)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--results", required=True, type=Path)
    p.add_argument("--pilot", required=True, type=Path)
    p.add_argument("--data", default=Path("data/processed/bible_es"), type=Path)
    args = p.parse_args()
    if torch.cuda.device_count() != 2:
        p.error("Expose two GPUs with CUDA_VISIBLE_DEVICES")
    if args.output.exists() or (args.results.exists() and any(args.results.iterdir())):
        p.error("Choose fresh output and result directories")
    results = args.results
    results.mkdir(parents=True, exist_ok=True)
    seed = 34035
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = load_text_model(args.model)
    if any(p.device.type != "cuda" for p in model.parameters()):
        raise ValueError("Every trainable text parameter must reside on a GPU")
    verified = verify_pretrained_text(model, args.model)
    print(f"Verified {verified} native text tensors", flush=True)
    turn_end = tokenizer.convert_tokens_to_ids("<turn|>")
    if turn_end not in model.generation_config.eos_token_id:
        raise ValueError("Unexpected Gemma chat turn terminator")
    memory = TrainingMemory(args.data)
    records = {}
    teacher = {}
    for split, size in (("train", 256), ("validation", 64)):
        chosen = rng.sample(read_split(args.pilot, split), size)
        records[split] = [r["id"] for r in chosen]
        inputs = prepare(
            chosen, verse_contexts(read_split(args.data, split)), memory, tokenizer
        )
        teacher[split] = teacher_inputs(inputs, tokenizer, turn_end)
    test = read_split(args.data, "test")
    parts = sample_parts(test, 40, seed)
    inputs = prepare(
        [r for part in parts for r in part], verse_contexts(test), memory, tokenizer
    )
    run = {
        "seed": seed,
        "base_revision": "842da3794eaa0b77d5f08bae87a17459d91ff475",
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "verified_pretrained_tensors": verified,
        "optimizer": "Adafactor, post-accumulate gradient updates",
        "lr": 2e-5,
        "batch_size": 4,
        "steps": 64,
        "records": records,
        "test_verses": len(inputs),
        "test_ids": [r["id"] for part in parts for r in part],
    }
    write_json(results / "run.json", run)
    sample = parameter_sample(model)
    run["before_nll"] = validation_loss(
        model, teacher["validation"], tokenizer.pad_token_id, 4
    )
    run["before"] = generate(
        model, tokenizer, inputs, parts, results / "before.jsonl", 12
    )
    write_json(results / "run.json", run)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.train()
    hooks, seen = install_optimizers(model, run["lr"])
    start = time.monotonic()
    for i in range(0, len(teacher["train"]), 4):
        total, n = token_loss(
            model, teacher["train"][i : i + 4], tokenizer.pad_token_id
        )
        loss = total / n
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite training loss at {i}")
        loss.backward()
        print(f"step {i // 4 + 1}/64, nll {loss.item():.4f}", flush=True)
    for h in hooks:
        h.remove()
    if len(seen) != len(list(model.parameters())) or set(seen.values()) != {64}:
        raise ValueError("Incomplete full-parameter gradient coverage")
    model.gradient_checkpointing_disable()
    after_sample = parameter_sample(model)
    run.update(
        training_seconds=round(time.monotonic() - start, 2),
        updated_tensors=len(seen),
        sampled_values=sample.numel(),
        sampled_values_changed=int((after_sample != sample).sum()),
        sample_sha256=sha256(
            after_sample.view(torch.uint8).numpy().tobytes()
        ).hexdigest(),
    )
    run["after_nll"] = validation_loss(
        model, teacher["validation"], tokenizer.pad_token_id, 4
    )
    run["after"] = generate(
        model, tokenizer, inputs, parts, results / "after.jsonl", 12
    )
    write_json(results / "run.json", run)
    staging = args.output.with_name(args.output.name + ".partial")
    if staging.exists():
        raise FileExistsError(staging)
    model.save_pretrained(staging, max_shard_size="3GB")
    tokenizer.save_pretrained(staging)
    write_json(
        staging / "translation_format.json",
        {"format": "marked", "chat_template": True, "multi_gpu": True},
    )
    staging.rename(args.output)
    del model, total, loss
    gc.collect()
    torch.cuda.empty_cache()
    run["complete"] = True
    write_json(results / "run.json", run)


if __name__ == "__main__":
    main()
