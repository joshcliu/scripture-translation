#!/usr/bin/env python3
"""Audit the scale benchmark and compute paired chapter-bootstrap intervals."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sacrebleu.metrics import CHRF

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from project.file_io import atomic_text
from project.passage_sft import read_split
from scripts.benchmark_model_sizes import select_passages
from scripts.evaluate_full_sft import score


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def chapter_scores(rows, chapter_ids, draws, metric):
    stats = np.asarray(
        metric._extract_corpus_statistics(
            [row["translation"] for row in rows],
            [["\n".join(row["reference"]) for row in rows]],
        )
    )
    group = np.zeros((draws.shape[1], stats.shape[1]), dtype=np.int64)
    np.add.at(group, chapter_ids, stats)
    return np.array([metric._compute_score_from_stats(s).score for s in draws @ group])


def bootstrap_design(ids):
    chapters = [p[0].rsplit("_", 1)[0] for p in ids]
    unique = sorted(set(chapters))
    by_chapter = {name: i for i, name in enumerate(unique)}
    chapter_ids = [by_chapter[c] for c in chapters]
    draws = np.random.default_rng(523).multinomial(
        len(unique), np.full(len(unique), 1 / len(unique)), 1500
    )
    return chapter_ids, draws


def compare(root, data, split):
    folders = sorted((root / split).glob("*/scores.json"))
    if not folders:
        return {}
    parts = select_passages(read_split(data, split), split)
    ids = [tuple(row["id"] for row in part) for part in parts]
    chapter_ids, draws = bootstrap_design(ids)
    metric = CHRF(word_order=2)
    archive = "marked-retrieval" if split == "validation" else "selected-test"
    path = Path("inference/robustness") / archive / "predictions.jsonl"
    baseline = {tuple(row["ids"]): row for row in read_rows(path)}
    baseline = [baseline[key] for key in ids]
    samples = {"tuned-qwen3-4b": chapter_scores(baseline, chapter_ids, draws, metric)}
    train_ids = {r["id"] for r in read_split(data, "train")}
    table = {}
    for f in folders:
        name = f.parent.name
        rows = read_rows(f.parent / "predictions.jsonl")
        if [tuple(row["ids"]) for row in rows] != ids:
            raise ValueError(f"Mismatched passage boundaries in {name}")
        for row, old, part in zip(rows, baseline, parts):
            if row["source"] != [v["input"] for v in part] or row["reference"] != [
                v["output"] for v in part
            ]:
                raise ValueError(f"Mismatched source or reference in {name}")
            used = row["retrieved_ids"]
            if used != old["retrieved_ids"] or not all(
                i in train_ids for group in used for i in group
            ):
                raise ValueError(f"Mismatched retrieval in {name}")
        outputs = json.loads((f.parent / "responses.json").read_text())["responses"]
        texts = [outputs[k]["text"] for part in ids for k in part]
        samples[name] = chapter_scores(rows, chapter_ids, draws, metric)
        table[name] = {
            "chrf_pp": json.loads(f.read_text())["candidate"]["all"]["chrf_pp"],
            "single_line_verses": sum(len(t.splitlines()) == 1 for t in texts),
            "empty_verses": sum(not t for t in texts),
            "individual_verbatim": sum(
                outputs[v["id"]]["text"] == v["output"] for part in parts for v in part
            ),
        }
    pairs = [(k, "tuned-qwen3-4b") for k in table]
    pairs.extend(
        [
            ("gemma-31b", "hy-7b"),
            ("gemma-31b-sft", "gemma-31b"),
            ("index-35b", "index-2b"),
            ("index-2b-sft", "index-2b-native"),
            ("index-2b-single", "index-2b"),
            ("index-35b-single", "index-35b"),
        ]
    )
    intervals = {
        f"{a} minus {b}": np.percentile(samples[a] - samples[b], [2.5, 97.5]).tolist()
        for a, b in pairs
        if a in samples and b in samples
    }
    return {
        "verses": sum(map(len, parts)),
        "chapters": draws.shape[1],
        "systems": table,
        "paired_chrf_delta_95": intervals,
    }


def large_pilot(root):
    folder = root / "large-sft"
    if not (folder / "after.jsonl").is_file():
        return {}
    groups = {name: read_rows(folder / f"{name}.jsonl") for name in ("before", "after")}
    ids = [tuple(r["ids"]) for r in groups["before"]]
    for name, path in [
        (
            "tuned-qwen3-4b",
            Path("inference/robustness/selected-test/predictions.jsonl"),
        ),
        ("gemma-31b-q8", root / "test/gemma-31b/predictions.jsonl"),
    ]:
        lookup = {tuple(r["ids"]): r for r in read_rows(path)}
        groups[name] = [lookup[k] for k in ids]
    fields = ("ids", "source", "reference", "retrieved_ids")
    expected = [[r[f] for f in fields] for r in groups["tuned-qwen3-4b"]]
    for name, rows in groups.items():
        if expected != [[r[f] for f in fields] for r in rows]:
            raise ValueError(f"Large-pilot examples differ for {name}")
    chapter_ids, draws = bootstrap_design(ids)
    metric = CHRF(word_order=2)
    samples = {
        name: chapter_scores(rows, chapter_ids, draws, metric)
        for name, rows in groups.items()
    }
    return {
        "scores": {name: score(rows) for name, rows in groups.items()},
        "chapters": draws.shape[1],
        "paired_chrf_delta_95": {
            f"after minus {name}": np.percentile(
                samples["after"] - sample, [2.5, 97.5]
            ).tolist()
            for name, sample in samples.items()
            if name != "after"
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/processed/bible_es"))
    args = parser.parse_args()
    results = {s: compare(args.results, args.data, s) for s in ("validation", "test")}
    results["large_sft"] = large_pilot(args.results)
    with atomic_text(args.results / "comparison.json") as f:
        json.dump(results, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
