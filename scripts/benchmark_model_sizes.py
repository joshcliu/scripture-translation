#!/usr/bin/env python3
"""Compare local translation models on identical Recovery Version verses."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import secrets
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from project.bible_books import OLD_TESTAMENT_BOOKS
from project.file_io import atomic_text
from project.passage_sft import make_passages, marked_prompt, read_split, verse_contexts
from project.translation_memory import TrainingMemory, with_examples


OLD = {book.lower() for book in OLD_TESTAMENT_BOOKS}


def testament(verse_id):
    return "OT" if verse_id.split("_")[0] in OLD else "NT"


def select_passages(rows, split):
    parts = make_passages(rows)
    if split == "test":
        return parts
    rng = random.Random(34035)
    selected = set()
    for group in ("OT", "NT"):
        eligible = [
            i for i, part in enumerate(parts) if testament(part[0]["id"]) == group
        ]
        selected.update(rng.sample(eligible, 40))
    return [part for i, part in enumerate(parts) if i in selected]


def http_json(url, key, body=None, timeout=300):
    data = None if body is None else json.dumps(body).encode()
    request = Request(
        url,
        data=data,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


@contextmanager
def serve(binary, weights, slots, log, context_per_slot=2048):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    key = secrets.token_hex(24)
    command = [
        str(binary.resolve()),
        "-m",
        str(weights.resolve()),
        "--alias",
        "translator",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "999",
        "-np",
        str(slots),
        "-c",
        str(slots * context_per_slot),
        "-t",
        "4",
        "--jinja",
        "--reasoning",
        "off",
    ]
    with (
        log.open("a") as handle,
        subprocess.Popen(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            env={**os.environ, "LLAMA_API_KEY": key},
        ) as proc,
    ):
        try:
            deadline = time.monotonic() + 480
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"Model server exited with {proc.returncode}. See {log}"
                    )
                try:
                    if http_json(url + "/health", key, timeout=3).get("status") == "ok":
                        break
                except (URLError, TimeoutError):
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(f"Model did not load. See {log}")
            yield url, key
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def write_json(path, value):
    with atomic_text(path) as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def main():
    from scripts.compare_robustness import REVIEW, diagnostics
    from scripts.evaluate_full_sft import score

    p = argparse.ArgumentParser(description=__doc__)
    backend = p.add_mutually_exclusive_group(required=True)
    backend.add_argument(
        "--server", type=Path, help="Path to llama-server for GGUF inference"
    )
    backend.add_argument(
        "--native-checkpoint", type=Path, help="Run the repository's full-SFT decoder"
    )
    p.add_argument("--weights", type=Path, help="GGUF weights for llama-server")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/processed/bible_es"))
    p.add_argument("--split", choices=("validation", "test"), default="validation")
    p.add_argument("--slots", type=int, default=12)
    p.add_argument(
        "--single-verse-prompt",
        action="store_true",
        help="Keep the training examples and give only the target English verse",
    )
    args = p.parse_args()
    if args.slots < 1:
        p.error("--slots must be positive")
    if bool(args.server) != bool(args.weights):
        p.error("--server and --weights are used together")
    args.output.mkdir(parents=True, exist_ok=True)
    data = read_split(args.data, args.split)
    parts = select_passages(data, args.split)
    context = verse_contexts(data)
    memory = TrainingMemory(args.data)
    ids = {v["id"] for part in parts for v in part}
    if args.split == "validation":
        ids.update(REVIEW)
    prompts = {}
    retrieval = {}
    for row in data:
        vid = row["id"]
        if vid in ids:
            examples = memory.examples([row["input"]])
            instruction = marked_prompt(row["input"], *context[vid])
            if args.single_verse_prompt:
                instruction = (
                    "Translate the following English verse into Spanish in the style of "
                    "the Recovery Version. Preserve the speaker, emphasis and repetition. "
                    "Output only the translation.\n\n" + row["input"]
                )
            prompts[vid] = with_examples(instruction, examples)
            retrieval[vid] = [e["id"] for e in examples]
    assert prompts.keys() == ids
    generation = {
        "temperature": 0,
        "seed": 34035,
        "max_tokens": 256,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    checkpoint = args.weights or args.native_checkpoint
    signature = {
        "weights": checkpoint.name,
        "size_bytes": checkpoint.stat().st_size
        if args.weights
        else sum(f.stat().st_size for f in checkpoint.glob("*.safetensors")),
        "split": args.split,
        "generation": generation if args.server else "native-marked-greedy",
        "prompts_sha256": sha256(
            json.dumps(prompts, sort_keys=True).encode()
        ).hexdigest(),
    }
    cache_path = args.output / "responses.json"
    responses = {}
    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
        if cached["signature"] != signature:
            raise ValueError("Existing responses use different inputs or weights")
        responses = cached["responses"]
    pending = [
        k for k in sorted(prompts, key=lambda k: len(prompts[k])) if k not in responses
    ]
    if pending and args.native_checkpoint:
        from project.full_model import FullBibleTranslator

        model = FullBibleTranslator(str(args.native_checkpoint))
        sources = {r["id"]: r["input"] for r in data}
        for start in range(0, len(pending), args.slots):
            chunk = pending[start : start + args.slots]
            outputs = model.generate(
                [[sources[k]] for k in chunk], prompts=[prompts[k] for k in chunk]
            )
            for vid, output in zip(chunk, outputs):
                responses[vid] = {
                    "text": output.text,
                    "stop": output.stop,
                    "tokens": output.tokens,
                }
            write_json(cache_path, {"signature": signature, "responses": responses})
            print(f"{len(responses)}/{len(prompts)} verses", flush=True)
    elif pending:
        with serve(
            args.server, args.weights, args.slots, args.output / "server.log"
        ) as (url, key):

            def translate(vid):
                answer = http_json(
                    url + "/v1/chat/completions",
                    key,
                    {
                        "model": "translator",
                        "messages": [{"role": "user", "content": prompts[vid]}],
                        **generation,
                    },
                )
                choice = answer["choices"][0]
                return vid, {
                    "text": (choice["message"]["content"] or "").strip(),
                    "stop": choice["finish_reason"],
                    "tokens": answer["usage"]["completion_tokens"],
                }

            with ThreadPoolExecutor(max_workers=args.slots) as pool:
                for start in range(0, len(pending), args.slots * 4):
                    chunk = pending[start : start + args.slots * 4]
                    responses.update(pool.map(translate, chunk))
                    write_json(
                        cache_path, {"signature": signature, "responses": responses}
                    )
                    print(f"{len(responses)}/{len(prompts)} verses", flush=True)
    rows = []
    for part in parts:
        vids = [r["id"] for r in part]
        outputs = [responses[k] for k in vids]
        rows.append(
            {
                "ids": vids,
                "source": [r["input"] for r in part],
                "reference": [r["output"] for r in part],
                "testament": testament(vids[0]),
                "translation": "\n".join(r["text"] for r in outputs),
                "tokens": sum(r["tokens"] for r in outputs),
                "stop": "token_limit"
                if any(r["stop"] in ("length", "token_limit") for r in outputs)
                else "stop",
                "retrieved_ids": [retrieval[k] for k in vids],
            }
        )
    with atomic_text(args.output / "predictions.jsonl") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if args.split == "validation":
        write_json(
            args.output / "reading.json",
            {
                r["id"]: {
                    "source": r["input"],
                    "reference": r["output"],
                    "translation": responses[r["id"]]["text"],
                }
                for r in data
                if r["id"] in REVIEW
            },
        )
    original = "marked-retrieval" if args.split == "validation" else "selected-test"
    base = Path("inference/robustness") / original / "predictions.jsonl"
    baseline = {
        tuple(r["ids"]): r for r in map(json.loads, base.read_text().splitlines())
    }
    previous = [baseline[tuple(r["ids"])] for r in rows]
    for a, b in zip(rows, previous):
        for field in ("source", "reference", "retrieved_ids"):
            if a[field] != b[field]:
                raise ValueError(f"Mismatch in {field} for {a['ids']}")
    scores = {}
    for name, sample in (("candidate", rows), ("previous", previous)):
        scores[name] = {
            "all": score(sample),
            "diagnostics": diagnostics(sample)[0],
            **{
                g: score([r for r in sample if r["testament"] == g])
                for g in ("OT", "NT")
            },
        }
    write_json(args.output / "scores.json", scores)
    print(json.dumps(scores["candidate"]["all"]), flush=True)


if __name__ == "__main__":
    main()
