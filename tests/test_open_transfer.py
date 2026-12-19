import unittest

from scripts.build_translation_benchmark import load_json
from scripts.score_open_transfer import (
    REPORT,
    contrast_scores,
    load_panel,
    load_predictions,
    summarize,
)
from scripts.translation_benchmark import paired, read_scores


class OpenTransferTests(unittest.TestCase):
    def test_archived_inputs_and_runs_match(self):
        panel = load_panel()
        corpus = load_json(REPORT / "corpus.json")
        key = load_json(REPORT / "before/key.json")
        prompts = set()
        for system, arm in (("base", "baseline"), ("general", "candidate")):
            _, meta = load_predictions(panel, system)
            self.assertEqual(meta["train_sha256"], corpus["splits"]["train"]["sha256"])
            self.assertEqual(meta["predictions_sha256"], key[arm]["predictions_sha256"])
            prompts.add(meta["prompts_sha256"])
        self.assertEqual(len(prompts), 1)

    def test_reproduce_pre_sft_comparison(self):
        try:
            import numpy  # noqa: F401
            import sacrebleu  # noqa: F401
        except ImportError:
            self.skipTest("benchmark extras required")

        panel = load_panel()
        folder = REPORT / "before"
        archived = load_json(folder / "scores.json")
        review = load_json(REPORT / "contrast-review.json")
        systems = {}
        for name in ("base", "general"):
            rows, meta = load_predictions(panel, name)
            self.assertEqual(
                review[name]["predictions_sha256"], meta["predictions_sha256"]
            )
            outputs = {v: rows[v]["translation"] for v in panel.ids}
            systems[name] = summarize(panel, outputs)
            systems[name]["contrasts"] = contrast_scores(
                panel, rows, review[name]["assessments"]
            )
            for metric in ("balanced_chrf", "corpus_chrf"):
                self.assertAlmostEqual(
                    systems[name][metric], archived["systems"][name][metric]
                )
            self.assertEqual(
                systems[name]["contrasts"], archived["systems"][name]["contrasts"]
            )
        comparison = paired(systems["base"], systems["general"])
        expected = archived["comparison"]
        self.assertAlmostEqual(comparison["balanced_delta"], expected["balanced_delta"])
        for actual, saved in zip(
            comparison["paired_chapter_95_interval"],
            expected["paired_chapter_95_interval"],
            strict=True,
        ):
            self.assertAlmostEqual(actual, saved)
        self.assertEqual(
            read_scores(folder, folder / "ratings.jsonl"), expected["reading"]
        )
