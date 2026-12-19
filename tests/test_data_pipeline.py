from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from project.data_pipeline import (
    RawRecord,
    align_bible_records,
    align_ministry_records,
    load_raw_records,
    prepare_dataset,
)
from project.bible_corpus import split_chapters


class DataPipelineTests(unittest.TestCase):
    def test_prepare_bible_dataset_writes_instruction_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "bible.jsonl"
            source = Path(temp_dir) / "en.json"
            target = Path(temp_dir) / "es.json"
            for path, text in (
                (
                    source,
                    "In the beginning was the Word, and the Word was with God, and the Word was God.",
                ),
                (target, "En el principio era la Palabra."),
            ):
                path.write_text(json.dumps([{"id": "john_1_1", "text": text}]))
            prepare_dataset(
                mode="bible",
                source_path=source,
                target_path=target,
                target_lang="Spanish",
                output_path=output_path,
            )

            lines = output_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            first = json.loads(lines[0])
            self.assertIn("strictly literal and faithful", first["instruction"])
            self.assertEqual(
                first["input"],
                "In the beginning was the Word, and the Word was with God, and the Word was God.",
            )

    def test_prepare_ministry_dataset_uses_ordered_paragraph_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "ministry.jsonl"
            source = Path(temp_dir) / "en.txt"
            target = Path(temp_dir) / "es.txt"
            source.write_text("First paragraph.\n\nSecond paragraph.", encoding="utf-8")
            target.write_text("Primer párrafo.\n\nSegundo párrafo.", encoding="utf-8")
            prepare_dataset(
                mode="ministry",
                source_path=source,
                target_path=target,
                target_lang="Spanish",
                output_path=output_path,
            )

            lines = output_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            first = json.loads(lines[0])
            self.assertIn("natural and readable", first["instruction"])
            self.assertEqual(first["output"], "Primer párrafo.")
            self.assertEqual(json.loads(lines[1])["output"], "Segundo párrafo.")

    def test_legacy_numbered_verse_ids_notes_and_punctuation(self):
        en = [
            RawRecord("1_john_1_1", "An introduction:", {}),
            RawRecord("1_john_1_2", "See note 2.", {}),
        ]
        es = [
            RawRecord("1john_1_2", "Véase la nota 2.", {}),
            RawRecord("1john_1_1", "Una introduccio\u0301n.", {}),
        ]
        pairs = align_bible_records(en, es)
        self.assertEqual(
            [(r.id, r.target) for r in pairs], [("1john_1_1", "Una introducción.")]
        )
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            align_bible_records(en, es[:-1])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            align_bible_records(en + en, es)
        with self.assertRaisesRegex(ValueError, "Empty"):
            align_bible_records(
                [RawRecord("a", "", {})], [RawRecord("a", "Texto.", {})]
            )

    def test_legacy_chapter_title_ids_align_using_the_page_address(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "verses.json"
            p.write_text(
                json.dumps(
                    [
                        {
                            "book": "1 JOHN 2",
                            "chapter": 2,
                            "verse": 5,
                            "id": "1_john_2_2_5",
                            "text": "Some text",
                            "source_url": "https://text.recoveryversion.bible/62_1John_2.htm",
                        }
                    ]
                )
            )
            self.assertEqual(load_raw_records(p)[0].id, "1john_2_5")

    def test_tab_separated_paragraphs_and_misalignment(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ministry.txt"
            p.write_text("a\tOne\nb\tTwo")
            records = load_raw_records(p)
            self.assertEqual([r.id for r in records], ["a", "b"])
            with self.assertRaisesRegex(ValueError, "counts differ"):
                align_ministry_records(records, records[:1])
            with self.assertRaisesRegex(ValueError, "Mismatched paragraph IDs"):
                align_ministry_records(records, records[::-1])

    def test_chapter_split_is_stable_with_no_shared_source_leakage(self):
        rows = [
            {"id": f"john_{n}_1", "input": str(n), "output": str(n)}
            for n in range(1, 22)
        ]
        rows[2]["input"] = "Duplicated."
        rows[4]["input"] = "duplicated!"
        splits = split_chapters(rows)
        train_ids = {row["id"] for row in splits["train"]}
        self.assertTrue({"john_1_1", "john_3_1", "john_5_1"} <= train_ids)
        for key, part in split_chapters(rows[::-1]).items():
            self.assertEqual({r["id"] for r in part}, {r["id"] for r in splits[key]})
        self.assertEqual(sum(map(len, splits.values())), len(rows))


if __name__ == "__main__":
    unittest.main()
