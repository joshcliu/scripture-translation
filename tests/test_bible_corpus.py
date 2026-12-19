import hashlib
import json
import re
import tempfile
import unittest
from itertools import combinations
from pathlib import Path

from project.bible_books import BOOKS, NEW_TESTAMENT_BOOKS
from project.bible_corpus import build_bible, build_testament, split_chapters


class CorpusTests(unittest.TestCase):
    def test_local_nt_rebuilds(self):
        self._check_rebuild(whole_bible=False)

    def test_combined_corpus_rebuilds_and_preserves_nt_splits(self):
        self._check_rebuild(whole_bible=True)

    def _check_rebuild(self, whole_bible):
        data = Path(__file__).resolve().parents[1] / "data"
        if not (data / "raw/nt").is_dir():
            self.skipTest("Requires local source exports and frozen splits")
        if whole_bible and not (data / "raw/ot").is_dir():
            self.skipTest("Requires local Old Testament exports")
        nt_books = {book.lower() for book in NEW_TESTAMENT_BOOKS}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            if whole_bible:
                manifest_path = build_bible(data / "raw", output)
            else:
                manifest_path = build_testament(
                    "nt", data / "raw/nt", data / "raw/nt_es", output
                )
            for generated in output.rglob("*"):
                if generated.is_file():
                    baseline_path = data / "processed" / generated.relative_to(output)
                    self.assertEqual(
                        hashlib.sha256(generated.read_bytes()).digest(),
                        hashlib.sha256(baseline_path.read_bytes()).digest(),
                        baseline_path,
                    )

            manifest = json.loads(manifest_path.read_text())
            unique = {field: [] for field in ("chapter", "input", "output", "id")}
            for name, info in manifest["splits"].items():
                file = manifest_path.parent / f"{name}.jsonl"
                self.assertEqual(
                    hashlib.sha256(file.read_bytes()).hexdigest(), info["sha256"]
                )
                rows = [json.loads(line) for line in file.read_text().splitlines()]
                self.assertEqual(len(rows), info["verses"])
                unique["id"].append({r["id"] for r in rows})
                chapters = {r["id"].rsplit("_", 1)[0] for r in rows}
                self.assertEqual(chapters, set(info["chapters"]))
                if whole_bible:
                    nt_split = data / "processed/nt_es" / f"{name}.jsonl"
                    baseline = [
                        json.loads(line) for line in nt_split.read_text().splitlines()
                    ]
                    subset = [r for r in rows if r["id"].rsplit("_", 2)[0] in nt_books]
                    self.assertEqual(subset, baseline)
                    by_testament = manifest["usable_pairs_by_testament"]
                    self.assertEqual(by_testament["nt"][name], len(subset))
                    self.assertEqual(by_testament["ot"][name], len(rows) - len(subset))
                elif name != "train":
                    self.assertFalse(any(ch.endswith("_1") for ch in chapters))
                unique["chapter"].append(chapters)
                for field in ("input", "output"):
                    unique[field].append(
                        {tuple(re.findall(r"\w+", r[field].casefold())) for r in rows}
                    )
            for field, parts in unique.items():
                for a, b in combinations(parts, 2):
                    self.assertFalse(a & b, field)

            self.assertEqual(
                len(set.union(*unique["chapter"])), 1189 if whole_bible else 260
            )
            books = BOOKS if whole_bible else NEW_TESTAMENT_BOOKS
            self.assertEqual(set(manifest["usable_pairs_by_book"]), set(books))
            kept = set.union(*unique["id"])
            excluded = set(manifest["excluded_note_references"])
            self.assertFalse(kept & excluded)
            self.assertEqual(len(kept | excluded), manifest["paired_raw_verses"])
            if whole_bible:
                for language in ("en", "es"):
                    raw_ids = set()
                    for testament in ("ot", "nt"):
                        folder = testament if language == "en" else testament + "_es"
                        for path in (data / "raw" / folder).glob("*.json"):
                            for record in json.loads(path.read_bytes()):
                                self.assertNotIn(record["id"], raw_ids)
                                raw_ids.add(record["id"])
                    self.assertEqual(kept | excluded, raw_ids)

    def test_linked_ot_chapters_follow_frozen_nt_even_across_languages(self):
        rows = [
            {"id": "john_3_1", "input": "First saying.", "output": "Primero"},
            {"id": "isaiah_40_1", "input": "FIRST SAYING", "output": "Segundo"},
            {"id": "psalms_2_1", "input": "Another saying", "output": "segundo!"},
        ]
        rows.extend(
            {"id": f"genesis_{n}_1", "input": f"English {n}", "output": f"Español {n}"}
            for n in range(1, 16)
        )
        split = split_chapters(rows, {"john_3": "validation"})
        self.assertTrue(
            {r["id"] for r in rows[:3]} <= {r["id"] for r in split["validation"]}
        )
        with self.assertRaisesRegex(ValueError, "incompatible frozen"):
            split_chapters(rows, {"john_3": "validation", "psalms_2": "test"})
