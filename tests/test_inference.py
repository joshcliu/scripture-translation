from __future__ import annotations

import unittest
from unittest.mock import patch

from project.data_pipeline import build_instruction, render_prompt
from project.inference import build_prompt, translate
from project.model_loader import HuggingFaceTranslationBackend, load_model
from project.terminology import apply_terminology
from project.validation import run_validation


class InferenceTests(unittest.TestCase):
    def setUp(self):
        load_model.cache_clear()
        self.addCleanup(load_model.cache_clear)
        self.enterContext(patch("project.model_loader._has_real_adapter_weights", return_value=False))

    def test_clean_spanish_and_multisentence_verse_survive_postprocessing(self):
        target = "Era espiritual. No bebió vino. No bebió vino."
        cleaned = HuggingFaceTranslationBackend._cleanup_generated_text(" " + target + "\nInput:")
        self.assertEqual(apply_terminology(cleaned, "bible"), target)

    def test_stop_requires_content_before_the_newline(self):
        line = HuggingFaceTranslationBackend._translation_line
        self.assertEqual(line("\n"), ("", False))
        self.assertEqual(line("\nOutput:\n"), ("", False))
        self.assertEqual(line("\n\nDijo Moisés."), ("Dijo Moisés.", False))
        self.assertEqual(line("\n\nDijo Moisés.\n"), ("Dijo Moisés.", True))

    def test_served_prompt_matches_training(self):
        self.assertEqual(build_prompt("Verse", "bible", "es"),
                         render_prompt(build_instruction("bible", "Spanish"), "Verse"))

    def test_translation_is_deterministic(self) -> None:
        text = "In the beginning was the Word"
        first = translate(text, mode="bible", target_lang="es")
        second = translate(text, mode="bible", target_lang="es")
        self.assertEqual(first, second)

    def test_terminology_is_enforced(self) -> None:
        text = "God's economy is to dispense Himself into His chosen people."
        output = translate(text, mode="ministry", target_lang="es")
        self.assertIn("economía de Dios", output)
        self.assertIn("impartir", output)

    def test_modes_produce_distinct_behavior(self) -> None:
        text = "In the beginning was the Word"
        bible_output = translate(text, mode="bible", target_lang="es")
        ministry_output = translate(text, mode="ministry", target_lang="es")
        self.assertNotEqual(bible_output, ministry_output)

    def test_validation_suite_passes(self) -> None:
        results = run_validation()
        self.assertTrue(all(result.passed for result in results), results)


if __name__ == "__main__":
    unittest.main()
