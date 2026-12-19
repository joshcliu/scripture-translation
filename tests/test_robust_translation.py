import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from unittest.mock import Mock

from project.full_model import Translation
from project.inference import _generate_with_context
from project.passage_sft import marked_prompt, verse_contexts
from project.preference_pairs import reviewed_pairs
from project.translation_memory import (
    TrainingMemory,
    published_spanish,
    with_examples,
    with_glossary,
)
from scripts.evaluate_transfer import japanese_verses


class RobustTranslationTests(unittest.TestCase):
    def test_retry_changes_only_marked_source_and_checks_the_name(self):
        model = Mock()
        model.generate.side_effect = [
            [Translation("Oró Hanán.", 5, "eos")],
            [Translation("Oró Ana.", 5, "eos")],
        ]
        source = ["Hannah prayed."]
        result = _generate_with_context(
            model, source, "Spanish", True, "Hannah went in.", "", [], {"Hannah": "Ana"}
        )
        self.assertEqual(result.text, "Oró Ana.")
        retry = model.generate.call_args
        self.assertEqual(retry.args[0], [source])
        self.assertIn("Previous verse: Hannah went in.", retry.kwargs["prompts"][0])
        self.assertIn("Verse to translate: Ana prayed.", retry.kwargs["prompts"][0])

    def test_glossary_includes_only_terms_in_the_requested_verse(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "names.json"
            path.write_text(json.dumps({"Hannah": "Ana", "Samuel": "Samuel"}))
            prompt = with_glossary("Translate.", ["Hannah prayed."], path)
            self.assertIn("Hannah = Ana", prompt)
            self.assertNotIn("Samuel", prompt)
            self.assertEqual(
                with_glossary("Translate.", ["Hannahson"], path), "Translate."
            )

    def test_same_english_can_have_different_published_wording(self):
        index = {
            "john_1_1": {"input": "Indeed.", "output": "Así es."},
            "john_1_2": {"input": "Indeed.", "output": "Ciertamente."},
        }
        with patch("project.translation_memory.published_index", return_value=index):
            self.assertEqual(
                published_spanish("John 1:1–2", "Indeed.\nIndeed."),
                "Así es.\nCiertamente.",
            )
            with self.assertRaisesRegex(ValueError, "differs"):
                published_spanish("John 1:2", "An entirely different verse.")
            with self.assertRaisesRegex(ValueError, "No numbered verse"):
                published_spanish("John 1:3")

    def test_context_stops_at_chapter_and_excluded_verse_and_contains_no_spanish(self):
        data = [
            dict(id="mark_9_43", input="x", output="secreto"),
            dict(id="mark_9_45", input="y", output="secreto"),
            dict(id="mark_9_46", input="z", output="secreto"),
            dict(id="mark_10_1", input="w", output="secreto"),
        ]
        contexts = verse_contexts(data)
        self.assertEqual(contexts["mark_9_43"], ("", ""))
        self.assertEqual(contexts["mark_9_45"], ("", "z"))
        self.assertEqual(contexts["mark_10_1"], ("", ""))
        self.assertNotIn("secreto", marked_prompt("y", *contexts["mark_9_45"]))

    def test_retrieval_reads_only_training_and_excludes_same_english(self):
        rows = [
            dict(id=str(i), input=s, output=t)
            for i, (s, t) in enumerate(
                [
                    ("A fountain.", "Una fuente."),
                    ("A living fountain!", "Una fuente viva."),
                    ("A living fountain", "Otra forma."),
                    ("A well and a fountain.", "Un pozo y una fuente."),
                ]
            )
        ]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
            (root / "train.jsonl").write_bytes(raw)
            (root / "manifest.json").write_text(
                json.dumps(
                    {
                        "splits": {
                            "train": {
                                "sha256": hashlib.sha256(raw).hexdigest(),
                                "verses": len(rows),
                            }
                        }
                    }
                )
            )
            memory = TrainingMemory(root)
            result = memory.examples(["a fountain"])
            self.assertEqual(len(result), 2)
            self.assertNotIn("0", [r["id"] for r in result])
            self.assertTrue(with_examples("translate", result).endswith("translate"))

    def test_reviewed_preferences_cannot_use_held_out_verses(self):
        row = dict(
            id="john_1_1",
            english="Example.",
            published="Ejemplo.",
            A="Ejemplo.",
            B="Un ejemplo.",
            preference="A",
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "ballot.jsonl"
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "training split"):
                reviewed_pairs(path, [])
            result = reviewed_pairs(
                path, [dict(id="john_1_1", input="Example.", output="Ejemplo.")]
            )
            self.assertEqual(result[0]["chosen"], "Ejemplo.")

    def test_japanese_verse_split_by_outline(self):
        html = '<td>6:<a name="51">51</a></td><td>甲</td><td>見出し</td><td>6:<a name="51">51</a></td><td>乙</td>'
        self.assertEqual(japanese_verses(html, 6), [(51, "甲乙")])
