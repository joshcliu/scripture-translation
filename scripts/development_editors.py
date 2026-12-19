"""Run matched Gemma revisions and the five-system development comparison."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import secrets
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.translation_memory import TrainingMemory
from scripts.benchmark_model_sizes import serve, http_json
from scripts.build_translation_benchmark import (
    ROOT,
    digest,
    load_json,
    dump,
    write_rows,
    section,
)
from scripts.run_source_revision import RUN, translation_prompt
from scripts.translation_benchmark import (
    Panel,
    indexed,
    lines,
    check_ids,
    paired,
    scores,
)

STUDY = ROOT / "inference/dev_editor"
WORK = ROOT / "results/dev-editor-01"
MEMORY = ROOT / "results/benchmark-v1/training/aligned"
ARMS = (
    "draft-english",
    "draft-original",
    "edited-english",
    "edited-original",
    "google",
)
CONTRASTS = [
    ("google", "edited-english"),
    ("google", "edited-original"),
    ("edited-english", "edited-original"),
    ("draft-english", "edited-english"),
    ("draft-original", "edited-original"),
    ("draft-english", "draft-original"),
]


def key(vid, draft):
    return sha256((vid + "\0" + draft).encode()).hexdigest()


def edit(args):
    panel = Panel("dev", references=False)
    train_hash = digest(MEMORY / "train.jsonl")
    if train_hash != panel.manifest["training_pools"]["aligned"]["train"]["sha256"]:
        raise ValueError("Retrieval pool changed")
    mem = TrainingMemory(MEMORY)
    drafts = [indexed(lines(WORK / (name + ".jsonl"))) for name in ARMS[:2]]
    for ds in drafts:
        check_ids(panel.ids, ds)
    ids = panel.ids[args.shard :: args.shards]
    reading = set(panel.info["review_ids"])
    ids.sort(key=lambda v: v not in reading)
    model = load_json(ROOT / "inference/model_sizes/models.json")["models"]["gemma-31b"]
    directory = WORK / f"editor-{args.shard}-of-{args.shards}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "outputs.jsonl"
    run = {
        "input_sha256": panel.info["input_sha256"],
        "training_sha256": train_hash,
        "model": model,
        "drafts": {name: digest(WORK / (name + ".jsonl")) for name in ARMS[:2]},
        "seed": 61206,
        "temperature": 0,
        "examples": 12,
        "slots": 5,
        "context_per_slot": 4096,
        "prompt_function_sha256": sha256(
            getsource(translation_prompt).encode()
        ).hexdigest(),
        "shard": args.shard,
        "shards": args.shards,
    }
    if (directory / "run.json").exists() and load_json(directory / "run.json") != run:
        raise ValueError("Editor configuration changed")
    dump(directory / "run.json", run)
    done = indexed(lines(path)) if path.exists() else {}
    tasks = []
    for v in ids:
        r = panel.full[v]
        if drafts[0][v]["retrieved_ids"] != drafts[1][v]["retrieved_ids"]:
            raise ValueError(f"Draft retrieval mismatch at {v}")
        examples = mem.examples([r["english"]], count=12)
        ex_ids = [x["id"] for x in examples]
        if len(ex_ids) != 12 or ex_ids[:2] != drafts[0][v]["retrieved_ids"]:
            raise ValueError(f"Unmatched examples at {v}")
        for text in dict.fromkeys(ds[v]["translation"] for ds in drafts):
            prompt = translation_prompt(
                {**r, "examples": examples}, "original" in r, False, text
            )
            k = key(v, text)
            ph = sha256(prompt.encode()).hexdigest()
            if k in done:
                if done[k]["prompt_sha256"] != ph:
                    raise ValueError(f"Changed prompt at {v}")
                continue
            tasks.append((k, v, prompt, ph, ex_ids))
    if not tasks:
        return
    with serve(
        RUN / "runtime/launch-server",
        RUN / "weights/gemma-31b" / model["file"],
        5,
        directory / "server.log",
        context_per_slot=4096,
    ) as (url, auth):

        def translate(task):
            k, v, prompt, ph, ex_ids = task
            for limit in (256, 512):
                body = {
                    "model": "translator",
                    "messages": [{"role": "user", "content": prompt}],
                    "seed": 61206,
                    "max_tokens": limit,
                    "temperature": 0,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                res = http_json(url + "/v1/chat/completions", auth, body)
                choice = res["choices"][0]
                if (
                    choice["finish_reason"] == "stop"
                    and choice["message"]["content"].strip()
                ):
                    return {
                        "id": k,
                        "verse": v,
                        "translation": choice["message"]["content"].strip(),
                        "stop": "stop",
                        "max_tokens": limit,
                        "prompt_sha256": ph,
                        "retrieved_ids": ex_ids,
                        "usage": res["usage"],
                    }
                if choice["finish_reason"] != "length":
                    break
            raise ValueError(f"Incomplete editor output at {v}")

        # Keep a bounded queue, flush completed requests, and preserve the early reading panel.
        with (
            path.open("a", encoding="utf-8", buffering=1) as out,
            ThreadPoolExecutor(max_workers=5) as pool,
        ):
            for j in range(0, len(tasks), 40):
                batch = tasks[j : j + 40]
                for fut in as_completed(pool.submit(translate, t) for t in batch):
                    print(json.dumps(fut.result(), ensure_ascii=False), file=out)
                print(
                    f"{min(j + 40, len(tasks))}/{len(tasks)} remaining at start of run",
                    flush=True,
                )


def assemble(args):
    p = Panel("dev", references=False)
    ids = p.info["review_ids"] if args.reading_only else p.ids
    generated = {}
    settings = []
    for shard in range(args.shards):
        path = WORK / f"editor-{shard}-of-{args.shards}" / "outputs.jsonl"
        part = indexed(lines(path))
        settings.append(load_json(path.parent / "run.json"))
        if generated.keys() & part.keys():
            raise ValueError("Overlapping editor shards")
        generated.update(part)
    folder = WORK / "reading-outputs" if args.reading_only else STUDY
    expected = set()
    for arm in ("english", "original"):
        drafts = indexed(lines(STUDY / f"draft-{arm}.jsonl"))
        check_ids(p.ids, drafts)
        ed = []
        for v in ids:
            r = generated[key(v, drafts[v]["translation"])]
            if r["verse"] != v or r["stop"] != "stop":
                raise ValueError(f"Invalid revision at {v}")
            ed.append({**r, "id": v, "draft_key": r["id"]})
            expected.add(r["id"])
        path = folder / f"edited-{arm}.jsonl"
        write_rows(path, ed)
        if not args.reading_only:
            if any(
                run["drafts"]["draft-" + arm] != digest(STUDY / f"draft-{arm}.jsonl")
                for run in settings
            ):
                raise ValueError("Edited a different draft file")
            dump(
                path.with_suffix(".run.json"),
                {
                    "name": f"Gemma revision of {arm}-trained Qwen",
                    "shard_settings": settings,
                    "original_available": sum("original" in p.full[v] for v in ids),
                    "verses": len(ids),
                    "predictions_sha256": digest(path),
                },
            )
    if not args.reading_only:
        check_ids(expected, generated)


def ballot(args):
    p = Panel("dev")
    folder = WORK / "reading-outputs" if args.reading_only else STUDY
    systems = {
        n: indexed(
            lines((folder if n.startswith("edited") else STUDY) / (n + ".jsonl"))
        )
        for n in ARMS
    }
    target = STUDY / "ballot.jsonl"
    if target.exists():
        raise ValueError("Reading ballot already frozen")
    rng = secrets.SystemRandom()
    ballots = []
    keys = {}
    for v in p.info["review_ids"]:
        grouped = {}
        for n, rows in systems.items():
            grouped.setdefault(rows[v]["translation"], []).append(n)
        texts = list(grouped)
        rng.shuffle(texts)
        labels = {chr(65 + i): t for i, t in enumerate(texts)}
        ballots.append({**p.full[v], "reference": p.refs[v], "candidates": labels})
        keys[v] = {a: grouped[t] for a, t in labels.items()}
    rng.shuffle(ballots)
    write_rows(target, ballots)
    dump(STUDY / "key.json", {"ballot_sha256": digest(target), "mapping": keys})


def score_all():
    p = Panel("dev")
    out = {n: p.predictions(STUDY / (n + ".jsonl")) for n in ARMS}
    if (STUDY / "ballot.jsonl").exists():
        ballot_path = STUDY / "ballot.jsonl"
        keys = load_json(STUDY / "key.json")
        ballots = indexed(lines(ballot_path))
        check_ids(p.info["review_ids"], ballots)
        check_ids(ballots, keys["mapping"])
        if keys["ballot_sha256"] != digest(ballot_path):
            raise ValueError("Ballot checksum changed")
        for v, row in ballots.items():
            mapping = keys["mapping"][v]
            check_ids(mapping, row["candidates"])
            names = [name for group in mapping.values() for name in group]
            if sorted(names) != sorted(ARMS) or row["reference"] != p.refs[v]:
                raise ValueError(f"Invalid reading packet for {v}")
            for label, group in mapping.items():
                for name in group:
                    if out[name][0][v] != row["candidates"][label]:
                        raise ValueError(
                            f"Reading differs from full output for {name} at {v}"
                        )
    stats = {n: scores(p, outputs) for n, (outputs, _) in out.items()}
    summary = {
        "verses": len(p.ids),
        "chapters": stats["google"]["chapters"],
        "sources": {n: meta for n, (_, meta) in out.items()},
        "systems": stats,
        "comparisons": {
            f"{b} minus {a}": paired(stats[a], stats[b]) for a, b in CONTRASTS
        },
    }
    dump(STUDY / "scores.json", summary)


def reading():
    import numpy as np

    panel = Panel("dev", references=False)
    ballots = indexed(lines(STUDY / "ballot.jsonl"))
    ratings = indexed(lines(STUDY / "ratings.jsonl"))
    k = load_json(STUDY / "key.json")
    keys = k["mapping"]
    if k["ballot_sha256"] != digest(STUDY / "ballot.jsonl"):
        raise ValueError("Ballot checksum changed")
    check_ids(panel.info["review_ids"], ballots)
    check_ids(ballots, ratings)
    check_ids(ballots, keys)
    table = {}
    for v, r in ratings.items():
        if r["ballot_sha256"] != k["ballot_sha256"] or not r["reason"].strip():
            raise ValueError(v)
        grades = r["ranks"]
        check_ids(ballots[v]["candidates"], grades)
        if any(type(x) is not int or x < 0 for x in grades.values()):
            raise ValueError(v)
        if sorted(set(grades.values()) - {0}) != list(
            range(1, max(grades.values()) + 1)
        ):
            raise ValueError(v)
        table[v] = {n: grades[label] for label, arms in keys[v].items() for n in arms}
        check_ids(ARMS, table[v])
    results = {
        "n": len(table),
        "ballot_sha256": k["ballot_sha256"],
        "ratings_sha256": digest(STUDY / "ratings.jsonl"),
        "meaning_errors": {a: sum(row[a] == 0 for row in table.values()) for a in ARMS},
        "paired": {},
    }
    for a, b in CONTRASTS:
        arr = np.array(
            [
                [
                    row[a] == 0,
                    row[b] == 0,
                    0 < row[b] < row[a],
                    0 < row[a] < row[b],
                    0 < row[a] == row[b],
                ]
                for row in table.values()
            ],
            dtype=int,
        )
        rng = np.random.default_rng(80112)
        draws = np.zeros((5000, 5))
        for s in sorted({section(v) for v in table}):
            block = arr[[section(v) == s for v in table]]
            draws += block[rng.integers(len(block), size=(len(draws), len(block)))].sum(
                axis=1
            )

        def intv(xs):
            return [round(float(x), 2) for x in np.percentile(xs, [2.5, 97.5])]

        n = arr.sum(axis=0)
        mutual = sum(n[2:])
        den = draws[:, 2:].sum(axis=1)
        ok = den > 0
        results["paired"][f"{b} vs {a}"] = {
            "introduced": int(((arr[:, 0] == 0) & (arr[:, 1] == 1)).sum()),
            "corrected": int(((arr[:, 0] == 1) & (arr[:, 1] == 0)).sum()),
            "error_delta_pp_interval": intv(
                100 * (draws[:, 1] - draws[:, 0]) / len(arr)
            ),
            "mutually_faithful": int(mutual),
            "candidate_voice_wins": int(n[2]),
            "baseline_voice_wins": int(n[3]),
            "voice_ties": int(n[4]),
            "net_voice_preference_pp_interval": intv(
                100 * (draws[ok, 2] - draws[ok, 3]) / den[ok]
            )
            if ok.any()
            else None,
        }
    dump(STUDY / "reading-scores.json", results)


if __name__ == "__main__":
    par = argparse.ArgumentParser(description=__doc__)
    par.add_argument(
        "stage", choices=("edit", "assemble", "ballot", "score", "reading")
    )
    par.add_argument("--shard", type=int, default=0)
    par.add_argument("--shards", type=int, default=2)
    par.add_argument("--reading-only", action="store_true")
    args = par.parse_args()
    if not 0 <= args.shard < args.shards:
        par.error("Invalid shard")
    if args.stage in ("edit", "assemble", "ballot"):
        {"edit": edit, "assemble": assemble, "ballot": ballot}[args.stage](args)
    elif args.stage == "score":
        score_all()
    else:
        reading()
