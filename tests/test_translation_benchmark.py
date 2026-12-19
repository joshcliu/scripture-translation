from pathlib import Path
import tempfile
import unittest

from scripts.benchmark_diagnostics import DIAGNOSTICS, cases, score
from scripts.build_translation_benchmark import (
    BENCH,
    ROOT,
    HeldText,
    OverlapIndex,
    VERSION,
    chapter,
    load_json,
    write_rows,
)
from scripts.score_open_transfer import load_panel
from scripts.translation_benchmark import (
    Panel,
    check_eligibility,
    export_inputs,
    lines,
    make_review,
    read_scores,
    scores,
    paired,
)


class TranslationBenchmarkTests(unittest.TestCase):
    def test_exact_and_failed_submissions_have_known_paired_scores(self):
        try:
            import numpy  # noqa: F401
            import sacrebleu  # noqa: F401
        except ImportError:
            self.skipTest("benchmark extras required")
        p = load_panel()
        perfect = scores(p, {v: p.refs[v] for v in p.ids})
        failed = scores(p, {v: "" for v in p.ids})
        self.assertAlmostEqual(perfect["balanced_chrf"], 100)
        self.assertEqual(failed["balanced_chrf"], 0)
        self.assertEqual(failed["empty"], len(p.ids))
        metric = paired(perfect, perfect)
        self.assertEqual(metric["paired_chapter_95_interval"], [0, 0])
        self.assertEqual(metric["chapters_tied"], perfect["chapters"])

    def test_duplicate_filter_handles_both_languages_and_short_refrains(self):
        idx = OverlapIndex()
        text = " ".join(f"word{n}" for n in range(20))
        idx.add(text)
        self.assertTrue(idx.matches(text.replace("word19", "another")))
        self.assertFalse(idx.matches(" ".join(f"word{n}" for n in range(8))))
        guard = HeldText([{"input": "Jesus wept.", "output": "JESÚS lloró."}])
        self.assertTrue(
            guard.matches({"input": "A different English.", "output": "Jesús, lloró!"})
        )
        self.assertFalse(
            guard.matches({"input": "Jesus rejoiced.", "output": "Jesús se alegró."})
        )

    @unittest.skipUnless(
        (BENCH / "dev.inputs.jsonl").is_file(), "Local benchmark inputs required"
    )
    def test_quick_source_export_and_strict_coverage(self):
        panel = Panel("quick", references=False)
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "rows.jsonl"
            export_inputs(panel, "english", p)
            self.assertEqual(
                {frozenset(r) for r in lines(p)}, {frozenset(("id", "english"))}
            )
            rows = [{"id": v, "translation": ""} for v in panel.full]
            write_rows(p, rows)
            out, _ = panel.predictions(p)
            self.assertEqual(list(out), panel.ids)
            write_rows(p, rows + [rows[0]])
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                panel.predictions(p)
            write_rows(p, rows[1:])
            with self.assertRaisesRegex(ValueError, "Missing"):
                panel.predictions(p)

    def test_prospective_chapter_exclusion_and_confirmation_guard(self):
        m = load_json(BENCH / "manifest.json")
        with self.assertRaises(ValueError):
            check_eligibility({}, m)
        run = dict(
            version=VERSION,
            name="MT",
            base_models=["MT@rev"],
            reserved_data_excluded=True,
            target_access="none",
            project_checkpoints=[],
            retrieval_sha256=[],
        )
        check_eligibility(run, m)
        with self.assertRaisesRegex(ValueError, "Checkpoint"):
            check_eligibility(
                {
                    **run,
                    "project_checkpoints": [
                        {"train_sha256": "legacy", "validation_sha256": "legacy"}
                    ],
                },
                m,
            )
        with self.assertRaisesRegex(ValueError, "retrieval"):
            check_eligibility({**run, "retrieval_sha256": ["legacy"]}, m)

    @unittest.skipUnless(
        (BENCH / "dev.inputs.jsonl").is_file(), "Local benchmark inputs required"
    )
    def test_protected_chapters(self):
        dev, held = (
            Panel("dev", references=False),
            Panel("confirmation", references=False),
        )
        protected = set(held.manifest["reserved_chapters"])
        self.assertFalse({chapter(v) for v in dev.ids} & protected)
        self.assertEqual({chapter(v) for v in held.ids}, protected)
        self.assertFalse(
            protected & set(held.manifest["historical_challenge_chapters"])
        )

    @unittest.skipUnless(
        all((ROOT / "inference" / name).is_file() for name in DIAGNOSTICS.values()),
        "Local diagnostic cases required",
    )
    def test_diagnostics_do_not_export_answers_and_grade_both_orders(self):
        for suite, field in (("wording", "choice"), ("meaning", "error")):
            data = cases(suite)
            for k, (code, prompt, gold) in data.items():
                self.assertNotIn(code, k)
                self.assertNotIn("primary_key", prompt)
                self.assertNotIn("condition", prompt)
                self.assertNotIn("error", prompt)
            out = {k: {field: gold} for k, (code, prompt, gold) in data.items()}
            perfect = score(suite, data, out)
            if suite == "wording":
                self.assertEqual(perfect["correct_both_orders"], 96)
                key = next(
                    k for k, v in data.items() if v[0].startswith("1/") and v[2] == "A"
                )
                out[key]["choice"] = "B"
                self.assertEqual(score(suite, data, out)["correct_both_orders"], 95)
            else:
                self.assertEqual(perfect["observed"]["false_alarms"], 0)
                self.assertEqual(perfect["observed"]["caught"], 12)

    def test_blind_reading_is_bound_to_the_exact_pairs(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("benchmark extras required")
        panel = load_panel()
        panel.info = {**panel.info, "review_ids": panel.info["review_ids"][:2]}
        outputs = {v: "Igual." for v in panel.ids}
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "reading"
            make_review(panel, (outputs, {}), (outputs, {}), folder, 8)
            records = lines(folder / "ratings-template.jsonl")
            for r in records:
                r.update(A_error=False, B_error=False, voice="tie", reason="Same")
            path = folder / "ratings.jsonl"
            write_rows(path, records)
            self.assertEqual(read_scores(folder, path)["voice_ties"], 2)
            records[0]["ballot_sha256"] = "other"
            write_rows(path, records)
            with self.assertRaisesRegex(ValueError, "another ballot"):
                read_scores(folder, path)
