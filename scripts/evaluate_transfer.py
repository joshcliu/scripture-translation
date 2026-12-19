#!/usr/bin/env python3
"""Compare zero-shot translation with two online Recovery Version editions."""

import argparse
import hashlib
from html import unescape
import json
from pathlib import Path
import re
import sys
from functools import lru_cache

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from project.file_io import atomic_text
from project.full_model import FullBibleTranslator
from project.passage_sft import LANGUAGES, make_passages, read_split
from project.recovery_version_scraper import fetch_text


# Entire chapters from the English test split, covering narrative, dialogue and epistles.
CHAPTERS = [
    ("matthew", 40, 9),
    ("john", 43, 14),
    ("romans", 45, 12),
    ("1corinthians", 46, 2),
]


def strip_html(text):
    return unescape(re.sub(r"<[^>]+>", "", text)).strip()


def chinese_verses(html, chapter):
    # Each h3 delimits a chapter. Paragraphs contain inline superscript verse IDs.
    chapters = re.split(r"<h3\b[^>]*>", html, flags=re.I)
    (chapter_html,) = (
        sec
        for sec in chapters[1:]
        if re.search(rf"第\s*{chapter}\s*章", sec.split("</h3>", 1)[0])
    )
    paragraphs = re.findall(
        r'<p\s+class="calibre2"[^>]*>(.*?)</p>', chapter_html, re.S | re.I
    )
    parts = re.split(r"<sup>\s*(\d+)\s*</sup>", "".join(paragraphs), flags=re.I)
    if strip_html(parts[0]):
        raise ValueError("Chinese verse text before first marker")
    return [(int(n), strip_html(body)) for n, body in zip(parts[1::2], parts[2::2])]


def japanese_verses(html, chapter):
    pattern = rf'{chapter}:<a\s+name="(\d+)">\1</a></td>\s*<td\b[^>]*>(.*?)</td>'
    verses = []
    for n, cell in re.findall(pattern, html, flags=re.I | re.S):
        body = re.sub(r"<sup\b[^>]*>.*?</sup>", "", cell, flags=re.I | re.S)
        number, text = int(n), strip_html(body)
        # A printed outline heading can split one verse into consecutive rows (John 6:51).
        if verses and verses[-1][0] == number and verses[-1][1] != text:
            verses[-1] = (number, verses[-1][1] + text)
        else:
            verses.append((number, text))
    return verses


def aligned_editions(rows_in_split, chapters, fetch):
    samples = {lang: [] for lang in ("ja", "zh-hant")}
    for book, number, chapter in chapters:
        rows = [
            r for r in rows_in_split if r["id"].rsplit("_", 1)[0] == f"{book}_{chapter}"
        ]
        expected = [int(r["id"].rsplit("_", 1)[1]) for r in rows]
        sources = {
            "zh-hant": (
                f"https://line.twgbr.org/recoveryversion/bible/{number}.html",
                chinese_verses,
            ),
            "ja": (
                f"https://recoveryversion.jp/mb/read_List.php?f_BookNo={number}&f_ChapterNo={chapter}",
                japanese_verses,
            ),
        }
        for lang, (url, parser) in sources.items():
            verses = parser(fetch(url), chapter)
            if (
                not expected
                or [n for n, _ in verses] != expected
                or not all(t for _, t in verses)
            ):
                raise ValueError(f"Verse alignment failed for {lang} {book} {chapter}")
            for row, (_, target) in zip(rows, verses):
                samples[lang].append(
                    dict(id=row["id"], input=row["input"], output=target, url=url)
                )
    return samples


def prepare(args):
    samples = aligned_editions(
        read_split(args.data, "test"), CHAPTERS, lru_cache(32)(fetch_text)
    )
    for lang, rows in samples.items():
        with atomic_text(args.output / f"{lang}.jsonl") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{lang}: {len(rows)} aligned test verses")


def prepare_pilot(args):
    plan = {
        "train": {
            "matthew": (40, (3, 5, 6, 8)),
            "john": (43, (1, 6, 10, 15)),
            "romans": (45, (1, 3, 5, 6)),
            "1corinthians": (46, (1, 3, 12, 15)),
        },
        "validation": {
            "mark": (41, (2,)),
            "john": (43, (2,)),
            "romans": (45, (8,)),
            "1corinthians": (46, (13,)),
        },
    }
    manifest = {"splits": {}}
    fetch = lru_cache(32)(fetch_text)
    for split, books in plan.items():
        chapters = [(b, n, c) for b, (n, numbers) in books.items() for c in numbers]
        gold = read_split(args.data, split)
        sheets = aligned_editions(gold, chapters, fetch)
        ids = {r["id"] for r in sheets["ja"]}
        sheets["es"] = [r for r in gold if r["id"] in ids]
        if any({r["id"] for r in rows} != ids for rows in sheets.values()):
            raise ValueError("Multilingual verse sets differ")
        path = args.output / f"{split}.jsonl"
        with atomic_text(path) as handle:
            for lang, rows in sheets.items():
                for row in rows:
                    item = dict(row, id=f"{lang}_{row['id']}", lang=lang)
                    handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        manifest["splits"][split] = dict(
            verses=sum(len(v) for v in sheets.values()),
            verses_per_language=len(ids),
            chapters=chapters,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        print(split, manifest["splits"][split], flush=True)
    with atomic_text(args.output / "manifest.json") as handle:
        json.dump(manifest, handle, indent=2)


def evaluate(args):
    from sacrebleu.metrics import CHRF

    translator = FullBibleTranslator(args.checkpoint)
    result = {}
    languages = ("zh-hant", "ja", "es") if args.include_es else ("zh-hant", "ja")
    for lang in languages:
        if lang == "es":
            chapters = {f"{book}_{chapter}" for book, _, chapter in CHAPTERS}
            rows = [
                r
                for r in read_split(args.data, "test")
                if r["id"].rsplit("_", 1)[0] in chapters
            ]
            data = "".join(
                json.dumps(r, ensure_ascii=False) + "\n" for r in rows
            ).encode()
        else:
            data = (args.references / f"{lang}.jsonl").read_bytes()
            rows = [json.loads(s) for s in data.splitlines()]
        parts = make_passages(rows)
        predictions, targets = [], []
        contains_script = re.compile(
            {
                "ja": r"[\u3040-\u30ff]",
                "zh-hant": r"[\u3400-\u9fff]",
                "es": r"[A-Za-z]",
            }[lang]
        )
        with atomic_text(args.output / f"{lang}-predictions.jsonl") as handle:
            for i in range(0, len(parts), 12):
                batch = parts[i : i + 12]
                outputs = translator.generate(
                    [[v["input"] for v in p] for p in batch], LANGUAGES[lang]
                )
                for p, out in zip(batch, outputs):
                    predictions.append(out.text)
                    targets.append("\n".join(v["output"] for v in p))
                    row = dict(
                        ids=[v["id"] for v in p],
                        url=p[0].get("url"),
                        translation=out.text,
                        stop=out.stop,
                    )
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        metric = CHRF(word_order=0)
        result[lang] = dict(
            checkpoint=args.checkpoint,
            passages=len(parts),
            verses=sum(map(len, parts)),
            chrf=metric.corpus_score(predictions, [targets]).score,
            metric=str(metric.get_signature()),
            passages_with_target_script=sum(
                bool(contains_script.search(s)) for s in predictions
            ),
            reference_sha256=hashlib.sha256(data).hexdigest(),
        )
    with atomic_text(args.output / "scores.json") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps(result))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--data", type=Path, default=Path("data/processed/bible_es"))
    prep.add_argument("--output", type=Path, required=True)
    pilot = sub.add_parser("prepare-pilot")
    pilot.add_argument("--data", type=Path, default=Path("data/processed/bible_es"))
    pilot.add_argument("--output", type=Path, required=True)
    run = sub.add_parser("evaluate")
    run.add_argument("--references", type=Path, required=True)
    run.add_argument("--include-es", action="store_true")
    run.add_argument("--data", type=Path, default=Path("data/processed/bible_es"))
    run.add_argument("--checkpoint", required=True)
    run.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "prepare-pilot":
        prepare_pilot(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
