#!/usr/bin/env python3
"""Paired chapter bootstrap and verse-level diagnostics for the Spanish experiments."""

import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sacrebleu.metrics import CHRF

from project.file_io import atomic_text
from project.passage_sft import read_split


NAMES = {
    "Jehovah": "Jehová",
    "Jesus": "Jesús",
    "Moses": "Moisés",
    "David": "David",
    "Hannah": "Ana",
    "Saul": "Saúl",
    "Paul": "Pablo",
    "Peter": "Pedro",
    "Samuel": "Samuel",
    "Abraham": "Abraham",
    "Jacob": "Jacob",
    "Joseph": "José",
    "Ruth": "Rut",
    "Boaz": "Booz",
    "Naomi": "Noemí",
    "Thomas": "Tomás",
    "Isaac": "Isaac",
}

# Chosen before generation. Each row identifies a particular source distinction to check.
REVIEW = {
    "genesis_3_4": "The serpent denies that they will surely die.",
    "genesis_15_1": "The reassurance to Abram retains both shield and reward.",
    "ruth_2_8": "Boaz addresses one daughter and gives both prohibitions and the instruction to stay.",
    "1samuel_2_1": "Ana prays, retaining the horn, mouth and final reason for rejoicing.",
    "1samuel_28_15": "Samuel asks and Saul answers. God no longer answers by prophets or dreams.",
    "psalms_19_14": "The petition retains both words and meditation, both rock and Redeemer.",
    "isaiah_55_10": "Rain and snow water the earth, giving seed to the sower and bread to the eater.",
    "john_20_17": "The prohibition is singular. The following message preserves my/your Father and my/your God.",
    "romans_8_15": "The contrast retains slavery, fear, filial relationship, and the cry to the Father.",
    "1corinthians_13_7": "Four separate actions each apply to all things.",
}


def hits(text, term):
    return bool(re.search(r"\b" + re.escape(term) + r"\b", text, re.I))


def diagnostics(rows):
    totals = dict(
        names_present=0,
        names_expected=0,
        negative_marker_present=0,
        negative_marker_expected=0,
    )
    targets = {}
    for row in rows:
        lines = [s.strip() for s in row["translation"].splitlines() if s.strip()]
        aligned = len(lines) == len(row["ids"])
        for i, (key, source, ref) in enumerate(
            zip(row["ids"], row["source"], row["reference"])
        ):
            out = lines[i] if aligned else ""
            for en, es in NAMES.items():
                if hits(source, en) and hits(ref, es):
                    totals["names_expected"] += 1
                    totals["names_present"] += hits(out, es)
            negative = r"\b(no|nunca|jamás|ni)\b"
            if re.search(r"\b(not|never|neither|nor)\b", source, re.I) and re.search(
                negative, ref, re.I
            ):
                totals["negative_marker_expected"] += 1
                totals["negative_marker_present"] += bool(
                    re.search(negative, out, re.I)
                )
            if key in REVIEW:
                targets[key] = dict(
                    source=source,
                    reference=ref,
                    output=out if aligned else row["translation"],
                    whole_passage=not aligned,
                )
    return totals, targets


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/processed/bible_es"))
    p.add_argument(
        "--systems",
        nargs="+",
        default=[
            "passage-plain",
            "passage-retrieval",
            "marked-plain",
            "marked-retrieval",
        ],
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    gold = read_split(args.data, "validation")
    training = {r["id"] for r in read_split(args.data, "train")}
    metric = CHRF(word_order=2)
    rng = np.random.default_rng(523)
    chapters = sorted({r["id"].rsplit("_", 1)[0] for r in gold})
    chapter_index = {c: i for i, c in enumerate(chapters)}
    draws = rng.multinomial(
        len(chapters), np.full(len(chapters), 1 / len(chapters)), size=1500
    )
    baseline = None
    summary, samples = {}, {}
    boundary = None
    for system in args.systems:
        path = args.results / system
        rows = [
            json.loads(s) for s in (path / "predictions.jsonl").read_text().splitlines()
        ]
        actual = [
            (vid, src, ref)
            for r in rows
            for vid, src, ref in zip(r["ids"], r["source"], r["reference"])
        ]
        if actual != [(r["id"], r["input"], r["output"]) for r in gold]:
            raise ValueError(f"Mismatched validation references: {system}")
        ids = [r["ids"] for r in rows]
        if boundary is not None and ids != boundary:
            raise ValueError("System passage boundaries differ")
        boundary = ids
        for row in rows:
            used = [v for unit in row["retrieved_ids"] for v in unit]
            if not set(used).issubset(training):
                raise ValueError("Retrieval outside training chapters")
        preds = [r["translation"] for r in rows]
        refs = ["\n".join(r["reference"]) for r in rows]
        # sacrebleu==2.5.1: aggregate additive n-gram statistics before nonlinear scoring.
        stats = np.asarray(metric._extract_corpus_statistics(preds, [refs]))
        by_chapter = np.zeros((len(chapters), stats.shape[1]), dtype=np.int64)
        np.add.at(
            by_chapter,
            [chapter_index[r["ids"][0].rsplit("_", 1)[0]] for r in rows],
            stats,
        )
        values = np.array(
            [metric._compute_score_from_stats(v).score for v in draws @ by_chapter]
        )
        if baseline is None:
            baseline = values
        metrics = json.loads((path / "scores.json").read_text())["all"]
        observed = metric._compute_score_from_stats(by_chapter.sum(axis=0)).score
        if not np.isclose(observed, metrics["chrf_pp"]):
            raise ValueError("Inconsistent corpus chrF++")
        flags, sample = diagnostics(rows)
        samples[system] = sample
        summary[system] = dict(
            chrf_pp=observed,
            verbatim=metrics["verbatim_verses"],
            aligned_passages=metrics["verse_line_count_matches"],
            token_limit=metrics["token_limit"],
            paired_chrf_delta_95=np.percentile(values - baseline, [2.5, 97.5]).tolist(),
            **flags,
        )
    with atomic_text(args.output / "comparison.json") as f:
        json.dump(summary, f, indent=2)
    # Anonymous order is independently shuffled for every verse.
    key = {}
    with atomic_text(args.output / "blind-validation.jsonl") as f:
        for vid, distinction in REVIEW.items():
            first = samples[args.systems[0]][vid]
            row = dict(
                id=vid,
                check=distinction,
                english=first["source"],
                published=first["reference"],
            )
            order = rng.permutation(args.systems).tolist()
            key[vid] = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", order))
            for label, system in key[vid].items():
                item = samples[system][vid]
                row[label] = item["output"]
                if item["whole_passage"]:
                    row[label] = "[unaligned passage] " + row[label]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with atomic_text(args.output / "blind-key.json") as f:
        json.dump(key, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
