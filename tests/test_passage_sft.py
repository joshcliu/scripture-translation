import unittest
from types import SimpleNamespace
from unittest.mock import patch

from project.full_model import VerseLineStop
from project.inference import translate
from project.passage_sft import (
    encode_marked,
    encode_passages,
    make_batches,
    make_passages,
    passage_prompt,
)
from scripts.evaluate_transfer import chinese_verses, japanese_verses


class CharacterTokenizer:
    eos_token_id = 0

    def __call__(self, texts, **kwargs):
        return {"input_ids": [list(map(ord, s)) for s in texts]}


class PassageTests(unittest.TestCase):
    def test_original_sft_and_translation_use_the_same_marked_verse(self):
        rows = [
            dict(
                id="john_1_1",
                input="First",
                output="Uno",
                language="greek",
                original="λόγος",
            ),
            dict(
                id="john_1_2",
                input="Next",
                output="Dos",
                language="greek",
                original="οὗτος",
            ),
        ]
        expected = encode_marked(rows, CharacterTokenizer(), with_original=True)
        with patch("project.inference._full_translator") as load:
            model = load.return_value
            model.prompt_format = "marked-original"
            model.generate.return_value = [SimpleNamespace(text="salida", stop="eos")]
            translate(
                "First\nNext",
                "bible",
                "es",
                "checkpoint",
                original=("greek", "λόγος\nοὗτος"),
            )
            for row, (ids, first), call in zip(
                rows, expected, model.generate.call_args_list, strict=True
            ):
                self.assertEqual(
                    call.kwargs["prompts"][0], "".join(map(chr, ids[:first]))
                )
                self.assertEqual("".join(map(chr, ids[first:-1])), " " + row["output"])
            with self.assertRaisesRegex(ValueError, "one aligned"):
                translate(
                    "First\nNext",
                    "bible",
                    "es",
                    "checkpoint",
                    original=("greek", "λόγος"),
                )

    def test_chat_turn_terminator_stops_even_when_it_differs_from_tokenizer_eos(self):
        tokenizer = SimpleNamespace(eos_token_id=1, decode=lambda *args, **kwargs: "a")
        stop = VerseLineStop(tokenizer, [1], [12], eos_ids=[1, 106, 50])
        self.assertEqual(stop.advance([42]), [False])
        self.assertEqual(stop.advance([106]), [True])
        self.assertEqual(stop.reasons, ["eos"])

    def test_secondary_editions_keep_only_the_numbered_verse_bodies(self):
        chinese = (
            '<h3 id="C1John">約翰福音 第 1 章</h3><p class="calibre2"><sup>1</sup>甲</p>'
            '<h3 id="C2John">約翰福音 第 2 章</h3><div class="O1">綱目</div>'
            '<p class="calibre2"><sup>1</sup>乙<b>丙</b><sup>2</sup>丁</p>'
        )
        japanese = (
            '<tr><td>2:<a NAME="1">1</a></td><td>これ<a class=notes>'
            "<sup><b>1</b></sup></a>は<b>本文</b>。</td></tr>"
        )
        self.assertEqual(chinese_verses(chinese, 2), [(1, "乙丙"), (2, "丁")])
        self.assertEqual(japanese_verses(japanese, 2), [(1, "これは本文。")])

    def test_passages_cover_chapters_without_bridging_removed_notes(self):
        ids = ["mark_9_43", "mark_9_45", "mark_9_47", "mark_9_48", "mark_10_1"]
        rows = [{"id": key} for key in ids]
        passages = make_passages(rows)
        self.assertEqual(
            [[r["id"] for r in p] for p in passages],
            [[ids[0]], [ids[1]], ids[2:4], [ids[4]]],
        )
        self.assertEqual([r for p in make_passages(rows, seed=4) for r in p], rows)

    def test_shared_prompt_has_no_target_and_loss_includes_eos(self):
        rows = [{"input": "EN1", "output": "ES1"}, {"input": "EN2", "output": "ES2"}]
        ((tokens, first),) = encode_passages([rows], CharacterTokenizer())
        self.assertEqual(
            "".join(map(chr, tokens[:first])), passage_prompt(["EN1", "EN2"])
        )
        self.assertNotIn("ES1", passage_prompt(["EN1", "EN2"]))
        self.assertEqual("".join(map(chr, tokens[first:-1])), " ES1\nES2")
        self.assertEqual(tokens[-1], CharacterTokenizer.eos_token_id)

    def test_dynamic_batches_cover_examples_and_fit_both_devices(self):
        examples = [([0] * (1 + i % 14), 0) for i in range(1577)]
        batches = make_batches(examples, 2, 32, 37)
        self.assertEqual(
            sorted(i for batch in batches for i in batch), list(range(len(examples)))
        )
        for group in batches:
            self.assertLessEqual(
                ((len(group) + 1) // 2) * max(len(examples[i][0]) for i in group), 32
            )

    def test_batch_generation_stops_independently_after_real_lines(self):
        pieces = ["", "\n", "Hola", ".\n\n", "Amén"]
        tokenizer = SimpleNamespace(
            eos_token_id=0, decode=lambda ids, **_: pieces[ids[0]]
        )
        stop = VerseLineStop(tokenizer, [1, 2, 3], [9, 9, 3])
        self.assertEqual(stop.advance([1, 2, 2]), [False, False, False])
        self.assertEqual(stop.advance([2, 3, 1]), [False, False, False])
        self.assertEqual(stop.advance([3, 4, 2]), [True, False, True])
        self.assertEqual(stop.advance([0, 0, 0]), [True, True, True])
        self.assertEqual(stop.reasons, ["verse_lines", "eos", "token_limit"])
        self.assertEqual(stop.lengths, [3, 4, 3])

    def test_full_translation_keeps_generated_lines_and_passes_target_language(self):
        with patch("project.inference._full_translator") as load:
            generate = load.return_value.generate
            generate.side_effect = [
                [SimpleNamespace(text="彼\n彼\n彼", stop="eos")],
                [SimpleNamespace(text="主", stop="eos")],
            ]
            answer = translate(
                "One\nTwo\nThree\nFour", "bible", "ja", checkpoint="full"
            )
            self.assertEqual(answer, "彼\n彼\n彼\n主")
            self.assertEqual(generate.call_args.args, ([["Four"]], "Japanese"))
            self.assertEqual(generate.call_count, 2)
            self.assertTrue(passage_prompt(["One"], "Japanese").endswith("Japanese:"))

    def test_full_translation_flags_a_missing_verse(self):
        with patch("project.inference._full_translator") as load:
            load.return_value.generate.return_value = [
                SimpleNamespace(text="Uno", stop="eos")
            ]
            with self.assertWarnsRegex(
                UserWarning, "Input verses 1–2 produced 1 translation lines"
            ):
                self.assertEqual(
                    translate("One\nTwo", "bible", "es", checkpoint="full"), "Uno"
                )
