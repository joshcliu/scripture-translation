"""Published Spanish lookup and English-only retrieval from training chapters."""

from collections import Counter, defaultdict
from functools import lru_cache
from heapq import nlargest
from math import log
import json
import re
import unicodedata

from .bible_books import BOOKS, normalize_book_name
from .config import REPO_ROOT
from .passage_sft import read_split

DATA = REPO_ROOT / "data/processed/bible_es"


def normalized_text(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


@lru_cache(maxsize=2)
def published_index(directory):
    return {
        r["id"]: r
        for split in ("train", "validation", "test")
        for r in read_split(directory, split)
    }


def published_spanish(reference, english=None, directory=DATA):
    match = re.fullmatch(r"(.+?)\s+(\d+):(\d+)(?:\s*[-–]\s*(\d+))?", reference.strip())
    if not match:
        raise ValueError(
            "Expected a verse reference such as John 14:16 or 1 Samuel 1:13–15"
        )
    book, chapter, first, last = match.groups()
    book = normalize_book_name(book)
    start, end = int(first), int(last or first)
    if book not in {name.lower() for name in BOOKS} or not 1 <= start <= end:
        raise ValueError(f"Invalid book or verse range: {reference}")
    index = published_index(directory)
    rows = []
    for verse in range(start, end + 1):
        key = f"{book}_{int(chapter)}_{verse}"
        if key not in index:
            raise ValueError(
                f"No numbered verse text for {key} in the aligned Recovery Version"
            )
        rows.append(index[key])
    if english is not None and normalized_text(english) != normalized_text(
        " ".join(r["input"] for r in rows)
    ):
        raise ValueError(
            "The supplied English differs from the published verse at this reference"
        )
    return "\n".join(r["output"] for r in rows)


def words(text):
    return re.findall(r"[^\W_]+", text.casefold())


class TrainingMemory:
    """BM25 over training English, returning distinct bilingual examples."""

    def __init__(self, directory=DATA):
        self.rows = read_split(directory, "train")
        postings = defaultdict(list)
        lengths = []
        for i, row in enumerate(self.rows):
            tokens = words(row["input"])
            lengths.append(len(tokens))
            for term, count in Counter(tokens).items():
                postings[term].append((i, count))
        mean = sum(lengths) / len(lengths)
        self.index = {}
        for term, entries in postings.items():
            idf = log(1 + (len(lengths) - len(entries) + 0.5) / (len(entries) + 0.5))
            self.index[term] = (
                idf,
                [
                    (
                        i,
                        idf
                        * 2.2
                        * count
                        / (count + 1.2 * (0.25 + 0.75 * lengths[i] / mean)),
                    )
                    for i, count in entries
                ],
            )

    def examples(self, verses, count=2):
        if count < 1:
            raise ValueError("Example count must be positive")
        query = set(words(" ".join(verses))).intersection(self.index)
        terms = sorted(query, key=lambda term: (-self.index[term][0], term))[:12]
        scores = Counter()
        for term in terms:
            for i, weight in self.index[term][1]:
                scores[i] += weight
        seen = {tuple(words(v)) for v in verses}
        examples = []

        def ranking(i):
            return scores[i], -i

        candidates = (
            nlargest(32, scores, key=ranking)
            if count <= 2
            else sorted(scores, key=ranking, reverse=True)
        )
        for i in candidates:
            row = self.rows[i]
            key = tuple(words(row["input"]))
            if key not in seen:
                examples.append(row)
                seen.add(key)
                if len(examples) == count:
                    break
        return examples


def with_examples(prompt, examples):
    if not examples:
        return prompt
    pairs = "\n\n".join(
        "English: " + r["input"] + "\nSpanish: " + r["output"] for r in examples
    )
    return "Examples of published wording:\n" + pairs + "\n\n" + prompt


def word_pattern(term):
    return re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.I)


def matching_terms(sources, path):
    if path is None:
        return {}
    with open(path, encoding="utf-8") as handle:
        terms = json.load(handle)
    if not isinstance(terms, dict) or not all(
        isinstance(k, str) and k.strip() and isinstance(v, str) and v.strip()
        for k, v in terms.items()
    ):
        raise ValueError(
            "Expected a JSON object mapping English names or terms to Spanish"
        )
    source = "\n".join(sources)
    return {en: es for en, es in terms.items() if word_pattern(en).search(source)}


def glossary_prompt(prompt, terms):
    hints = [f"{en} = {es}" for en, es in terms.items()]
    return (
        (
            "Use these published Spanish forms in the translation:\n"
            + "\n".join(hints)
            + "\n\n"
            + prompt
        )
        if hints
        else prompt
    )


def with_glossary(prompt, sources, path):
    return glossary_prompt(prompt, matching_terms(sources, path))
