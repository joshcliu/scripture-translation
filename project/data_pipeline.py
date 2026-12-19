from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from .bible_books import chapter_reference, normalize_book_name
from .file_io import atomic_text


WHITESPACE_RE = re.compile(r"\s+")
PUNCTUATION_RE = re.compile(r"\s+([,.;:!?])")
PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+", flags=re.MULTILINE)

BIBLE_INSTRUCTION = (
    "Translate the following verse into {target_lang} in a strictly literal and "
    "faithful manner, preserving structure and terminology."
)
MINISTRY_INSTRUCTION = (
    "Translate the following text into {target_lang} in a natural and readable way, "
    "preserving the spiritual meaning and tone."
)


@dataclass(frozen=True)
class RawRecord:
    id: str
    text: str
    metadata: dict[str, object]


@dataclass(frozen=True)
class AlignedPair:
    id: str
    source: str
    target: str
    metadata: dict[str, object]


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).strip("\ufeff")
    cleaned = WHITESPACE_RE.sub(" ", text).strip()
    return PUNCTUATION_RE.sub(r"\1", cleaned)


def load_raw_records(path: str | Path) -> list[RawRecord]:
    file_path = Path(path)
    suffix = "".join(file_path.suffixes[-2:]) if len(file_path.suffixes) > 1 else file_path.suffix
    if suffix in {".json", ".pdf.json"}:
        return _load_json_records(file_path)
    if suffix in {".jsonl", ".pdf.jsonl"}:
        return _load_jsonl_records(file_path)
    if suffix in {".txt", ".pdf.txt"}:
        return _load_text_records(file_path)
    raise ValueError(f"Unsupported file type for {file_path}")


def _load_json_records(path: Path) -> list[RawRecord]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict):
        if "records" in payload:
            raw_items = payload["records"]
        elif "paragraphs" in payload:
            raw_items = payload["paragraphs"]
        elif "text" in payload:
            raw_items = [payload]
        else:
            raw_items = list(payload.values())
    elif isinstance(payload, list):
        raw_items = payload
    else:
        raise ValueError(f"Unsupported JSON payload in {path}")
    return [_record_from_mapping(item, index) for index, item in enumerate(raw_items, start=1)]


def _load_jsonl_records(path: Path) -> list[RawRecord]:
    records: list[RawRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            records.append(_record_from_mapping(payload, index))
    return records


def _load_text_records(path: Path) -> list[RawRecord]:
    content = path.read_text(encoding="utf-8")
    blocks = [block.strip() for block in PARAGRAPH_SPLIT_RE.split(content) if block.strip()]
    if not blocks:
        return []

    records: list[RawRecord] = []
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if all("\t" in line for line in lines):
            for line in lines:
                record_id, text = line.split("\t", 1)
                records.append(RawRecord(record_id.strip(), normalize_text(text), {}))
        else:
            text = normalize_text(" ".join(lines))
            record_id = f"{path.stem}_{len(records) + 1:04d}"
            records.append(RawRecord(record_id, text, {"format": "paragraph"}))
    return records


def _record_from_mapping(item: dict, index: int) -> RawRecord:
    if not isinstance(item, dict):
        raise ValueError("Each JSON record must be an object")
    text = next((item[k] for k in ("text", "source", "content") if k in item), None)
    if text is None:
        raise ValueError(f"Missing text field in record {item}")
    if not isinstance(text, str):
        raise ValueError(f"Expected text in record {index}")
    record_id = _canonical_verse_id(item) or item.get("id") or f"record_{index:04d}"
    metadata = {
        key: value
        for key, value in item.items()
        if key not in {"id", "text", "source", "target", "content"}
    }
    return RawRecord(id=str(record_id), text=normalize_text(str(text)), metadata=metadata)


def _canonical_verse_id(record: dict) -> str | None:
    if not {"book", "chapter", "verse"}.issubset(record):
        return None
    chapter, verse = int(record["chapter"]), int(record["verse"])
    if chapter < 1 or verse < 1:
        raise ValueError(f"Invalid verse coordinates: {chapter}:{verse}")
    url = record.get("source_url", "")
    if isinstance(url, str) and re.search(r"/\d{2}_[^/]+_\d+\.htm$", url):
        book, url_chapter = chapter_reference(url)
        if chapter != url_chapter:
            raise ValueError(f"Chapter {chapter} disagrees with {url}")
        key = f"{normalize_book_name(book)}_{chapter}_{verse}"
        # Older scrapes incorporated the page title (including its chapter).
        legacy_key = f"{normalize_book_name(book)}{chapter}_{chapter}_{verse}"
        if record.get("id") and _normalize_verse_id(str(record["id"])) not in {key, legacy_key}:
            raise ValueError(f"Verse ID {record['id']} disagrees with {url}, verse {verse}")
    elif record.get("id"):
        # Bilingual exports may have localized book labels and a shared ID.
        return _normalize_verse_id(str(record["id"]))
    else:
        book = str(record["book"])
    return f"{normalize_book_name(book)}_{chapter}_{verse}"


def _normalize_verse_id(record_id: str) -> str:
    match = re.fullmatch(r"(.+?)_(\d+)_(\d+)", record_id)
    if match:
        return f"{normalize_book_name(match[1])}_{int(match[2])}_{int(match[3])}"
    return record_id


def _index_verses(records: list[RawRecord]) -> dict[str, RawRecord]:
    result = {}
    for record in records:
        key = _normalize_verse_id(record.id)
        if key in result:
            raise ValueError(f"Duplicate verse ID: {key}")
        result[key] = record
    return result


def align_bible_records(source_records: list[RawRecord], target_records: list[RawRecord]) -> list[AlignedPair]:
    sources = _index_verses(source_records)
    targets = _index_verses(target_records)
    if sources.keys() != targets.keys():
        raise ValueError(f"Unpaired verses: missing targets {sorted(sources.keys() - targets.keys())[:10]}, "
                         f"missing sources {sorted(targets.keys() - sources.keys())[:10]}")
    pairs: list[AlignedPair] = []
    for key, source in sources.items():
        target = targets[key]
        pairs.append(
            AlignedPair(
                id=key,
                source=source.text,
                target=target.text,
                metadata={"source": source.metadata, "target": target.metadata},
            )
        )
    return clean_pairs(pairs, mode="bible")


def align_ministry_records(source_records: list[RawRecord], target_records: list[RawRecord]) -> list[AlignedPair]:
    if len(source_records) != len(target_records):
        raise ValueError(f"Ministry paragraph counts differ: {len(source_records)} and {len(target_records)}")
    pair_count = len(source_records)
    pairs: list[AlignedPair] = []
    for index in range(pair_count):
        source = source_records[index]
        target = target_records[index]
        if (source.id != target.id and source.metadata.get("format") != "paragraph"
                and target.metadata.get("format") != "paragraph"):
            raise ValueError(f"Mismatched paragraph IDs: {source.id}, {target.id}")
        pair_id = source.id if source.id == target.id else f"paragraph_{index + 1:04d}"
        pairs.append(
            AlignedPair(
                id=pair_id,
                source=source.text,
                target=target.text,
                metadata={"source": source.metadata, "target": target.metadata},
            )
        )
    return clean_pairs(pairs, mode="ministry")


def clean_pairs(pairs: list[AlignedPair], mode: str) -> list[AlignedPair]:
    cleaned: list[AlignedPair] = []
    for pair in pairs:
        source = normalize_text(pair.source)
        target = normalize_text(pair.target)
        if not source or not target or any("\ufffd" in text for text in (source, target)):
            raise ValueError(f"Empty or damaged text at {pair.id}")
        if mode == "bible" and (is_note_reference(source) or is_note_reference(target)):
            continue
        if mode == "ministry" and length_ratio(source, target) > 4:
            raise ValueError(f"Check paragraph alignment at {pair.id}")
        cleaned.append(AlignedPair(id=pair.id, source=source, target=target, metadata=pair.metadata))
    return cleaned


def is_note_reference(text: str) -> bool:
    return bool(re.fullmatch(r"[\[(]?\s*(?:see (?:the )?note|v[eé]a(?:se)? (?:la )?nota)"
                             r"\s+\d+[a-z]?\.?\s*[\])]?", text, re.IGNORECASE))


def length_ratio(source: str, target: str) -> float:
    counts = len(source.split()), len(target.split())
    return max(counts) / max(1, min(counts))


def build_instruction(mode: str, target_lang: str) -> str:
    if target_lang.casefold() in {"es", "spanish"}:
        target_lang = "Spanish"
    if mode == "bible":
        return BIBLE_INSTRUCTION.format(target_lang=target_lang)
    if mode == "ministry":
        return MINISTRY_INSTRUCTION.format(target_lang=target_lang)
    raise ValueError(f"Unsupported mode '{mode}'")


def render_prompt(instruction: str, text: str) -> str:
    return f"Instruction:\n{instruction}\n\nInput:\n{text}\n\nOutput:"


def pairs_to_training_examples(
    pairs: list[AlignedPair], mode: str, target_lang: str
) -> list[dict[str, str]]:
    instruction = build_instruction(mode, target_lang)
    return [
        {
            "id": pair.id,
            "instruction": instruction,
            "input": pair.source,
            "output": pair.target,
        }
        for pair in pairs
    ]


def write_jsonl(examples: list[dict[str, str]], output_path: str | Path) -> Path:
    path = Path(output_path)
    with atomic_text(path) as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")
    return path


def prepare_dataset(
    mode: str,
    source_path: str | Path,
    target_path: str | Path,
    target_lang: str,
    output_path: str | Path,
) -> Path:
    source_records = load_raw_records(source_path)
    target_records = load_raw_records(target_path)
    if mode == "bible":
        pairs = align_bible_records(source_records, target_records)
    elif mode == "ministry":
        pairs = align_ministry_records(source_records, target_records)
    else:
        raise ValueError(f"Unsupported mode '{mode}'")
    if not pairs:
        raise ValueError("No usable aligned examples")
    examples = pairs_to_training_examples(pairs, mode=mode, target_lang=target_lang)
    return write_jsonl(examples, output_path)
