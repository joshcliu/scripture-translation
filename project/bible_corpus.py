"""Assemble a bilingual testament from complete, verse-addressed book exports."""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit

from .bible_books import (
    CHAPTERS,
    NEW_TESTAMENT_BOOKS,
    OLD_TESTAMENT_BOOKS,
    chapter_reference,
)
from .data_pipeline import (
    RawRecord,
    align_bible_records,
    length_ratio,
    load_raw_records,
    pairs_to_training_examples,
    write_jsonl,
)
from .file_io import atomic_text
from .recovery_version_scraper import SITE_BASE_URLS


def _read_book(directory: Path, book: str, language: str) -> list[RawRecord]:
    path = directory / f"recovery_version_{book.lower()}_{language}.json"
    rows = load_raw_records(path)
    counts: dict[int, int] = {}
    for row in rows:
        url = row.metadata.get("source_url")
        verse = row.metadata.get("verse")
        if not isinstance(url, str) or type(verse) is not int:
            raise ValueError(
                f"Missing or invalid verse coordinates in {path}: {row.id}"
            )
        canonical, chapter = chapter_reference(url)
        if (
            urlsplit(url).netloc != urlsplit(SITE_BASE_URLS[language]).netloc
            or canonical != book
            or row.id != f"{book.lower()}_{chapter}_{verse}"
            or verse != counts.get(chapter, 0) + 1
        ):
            raise ValueError(
                f"Inconsistent reference or verse order in {path}: {row.id}"
            )
        if re.search(r"<[^>]+>|[\ufffd\u200b\ufeff]", row.text) or not any(
            c.isalpha() for c in row.text
        ):
            raise ValueError(f"Check damaged verse text in {path}: {row.id}")
        counts[chapter] = verse
    if set(counts) != set(range(1, CHAPTERS[book] + 1)):
        raise ValueError(
            f"Incomplete chapter coverage in {path}: found {sorted(counts)}"
        )
    return rows


def _chapter_groups(rows: list[dict[str, str]]):
    """Connect chapters that share any complete normalized source or target verse."""
    first: dict[tuple[str, str], str] = {}
    neighbors: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        chapter = row["id"].rsplit("_", 1)[0]
        links = neighbors[chapter]
        for field in ("input", "output"):
            normalized = " ".join(re.findall(r"\w+", row[field].casefold()))
            previous = first.setdefault((field, normalized), chapter)
            if previous != chapter:
                links.add(previous)
                neighbors[previous].add(chapter)
    while neighbors:
        pending = [next(iter(neighbors))]
        group = set()
        while pending:
            chapter = pending.pop()
            if chapter in group:
                continue
            group.add(chapter)
            pending.extend(neighbors.pop(chapter) - group)
        yield group


def split_chapters(
    rows: list[dict[str, str]], fixed: dict[str, str] | None = None
) -> dict[str, list[dict[str, str]]]:
    """Keep frozen evaluation chapters and place linked verses in the same split."""
    fixed = fixed or {}
    assigned = {}
    eligible = []
    for group in _chapter_groups(rows):
        prior = {fixed[ch] for ch in group if ch in fixed}
        if len(prior) > 1:
            raise ValueError(
                f"Shared verses link incompatible frozen splits: {sorted(group)}"
            )
        if prior:
            split = prior.pop()
        elif len(group) > 1 or (not fixed and any(ch.endswith("_1") for ch in group)):
            split = "train"
        else:
            eligible.extend(group)
            continue
        assigned.update(dict.fromkeys(group, split))

    eligible.sort(key=lambda ch: hashlib.sha256(ch.encode()).digest())
    added = assigned.keys() - fixed.keys()
    new_count = len(eligible) + len(added)
    target = max(1, round(new_count * 0.10)) if new_count else 0
    for split in ("validation", "test"):
        need = max(0, target - sum(assigned[ch] == split for ch in added))
        if need > len(eligible):
            raise ValueError(f"Too few independent chapters for the {split} split")
        assigned.update(dict.fromkeys(eligible[:need], split))
        del eligible[:need]

    splits = {name: [] for name in ("train", "validation", "test")}
    for row in rows:
        chapter = row["id"].rsplit("_", 1)[0]
        splits[assigned.get(chapter, "train")].append(row)
    return splits


def build_testament(testament: str, source: Path, target: Path, output: Path) -> Path:
    return _build_corpus({testament: (source, target)}, output)


def build_bible(raw_root: Path, output: Path) -> Path:
    directories = {
        name: (raw_root / name, raw_root / f"{name}_es") for name in ("ot", "nt")
    }
    return _build_corpus(directories, output)


def _build_corpus(directories: dict[str, tuple[Path, Path]], output: Path) -> Path:
    books = {"nt": NEW_TESTAMENT_BOOKS, "ot": OLD_TESTAMENT_BOOKS}
    by_book = {}
    excluded = []
    review = []
    for name, (source, target) in directories.items():
        for book in books[name]:
            english = _read_book(source, book, "en")
            spanish = _read_book(target, book, "es")
            pairs = align_bible_records(english, spanish)
            kept = {pair.id for pair in pairs}
            excluded.extend(row.id for row in english if row.id not in kept)
            review.extend(
                pair.id for pair in pairs if length_ratio(pair.source, pair.target) > 4
            )
            by_book[book] = pairs_to_training_examples(pairs, "bible", "Spanish")

    rows = [row for book_rows in by_book.values() for row in book_rows]
    if len(directories) == 2:
        testament = "all"
        split_dir = output / "bible_es"
        nt_rows = [row for book in NEW_TESTAMENT_BOOKS for row in by_book[book]]
        fixed = {
            row["id"].rsplit("_", 1)[0]: name
            for name, part in split_chapters(nt_rows).items()
            for row in part
        }
        splits = split_chapters(rows, fixed)
    else:
        testament = next(iter(directories))
        split_dir = output / f"{testament}_es"
        splits = split_chapters(rows)
        for book, book_rows in by_book.items():
            write_jsonl(book_rows, output / testament / f"{book.lower()}_es.jsonl")
        write_jsonl(rows, output / f"{testament}_es_full.jsonl")

    summary = {}
    for name, part in splits.items():
        path = write_jsonl(part, split_dir / f"{name}.jsonl")
        summary[name] = {
            "verses": len(part),
            "chapters": sorted({r["id"].rsplit("_", 1)[0] for r in part}),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    manifest = {
        "source_language": "en",
        "target_language": "es",
        "testament": testament,
        "paired_raw_verses": len(rows) + len(excluded),
        "training_examples_before_split": len(rows),
        "excluded_note_references": excluded,
        "length_ratio_over_4_for_review": review,
        "usable_pairs_by_book": {
            book: len(book_rows) for book, book_rows in by_book.items()
        },
        "splits": summary,
    }
    if testament == "all":
        division = {
            book.lower(): name for name, names in books.items() for book in names
        }
        manifest["usable_pairs_by_testament"] = {
            name: {
                split: sum(
                    division[row["id"].rsplit("_", 2)[0]] == name for row in part
                )
                for split, part in splits.items()
            }
            for name in directories
        }
    manifest_path = split_dir / "manifest.json"
    with atomic_text(manifest_path) as handle:
        handle.write(json.dumps(manifest, indent=2) + "\n")
    return manifest_path
