# English–Spanish translation data

These counts describe a historical local build. Raw exports and processed splits are excluded from this checkout. Use the following workflow only with authorized inputs. The [open transfer study](../inference/open_transfer/README.md) has a separate public-domain dataset and does not require these files.

The raw English exports are under `raw/ot/` and `raw/nt/`. The corresponding Spanish exports are under `raw/ot_es/` and `raw/nt_es/`. Each row retains its chapter URL, local book label, chapter, verse, and text. The numeric book prefix in the URL identifies the same book in both languages. The canonical training ID for 1 John 2:5 is `1john_2_5`.

The full build matches 31,103 bilingual references. All 23,145 numbered Old Testament verses have a paired target. Three New Testament entries are note pointers, leaving 31,100 usable examples. The training split contains every book.

| Split | Old Testament verses | New Testament verses | Chapters |
| --- | ---: | ---: | ---: |
| Training | 18,812 | 6,460 | 951 |
| Validation | 2,108 | 677 | 119 |
| Test | 2,225 | 818 | 119 |

With the repository's Qwen tokenizer and completion prompt, one training epoch contains 999,949 supervised completion tokens, including the final newline and EOS. The longest tokenized example across all three splits is 289 tokens including its prompt.

From the repository root, regenerate the joint training and evaluation files offline:

```sh
python3 scripts/prepare_data.py --mode bible --testament all --lang Spanish \
  --raw-root data/raw --output data/processed
```

For the standalone New Testament, pass `--testament nt --source data/raw/nt --target data/raw/nt_es` in place of `--testament all --raw-root data/raw`. The equivalent `ot` option takes `raw/ot` and `raw/ot_es`.

Preparation checks 39 Old Testament books and 929 chapters, plus 27 New Testament books and 260 chapters. It aligns numbered verse bodies by canonical ID and checks each book for matching verse sets and consecutive verse numbers. It normalizes Unicode and spacing, preserves punctuation and repeated phrases, and excludes entries consisting only of an editorial note pointer. The manifest records each exclusion and flags length ratios above four for review. Unnumbered headings are outside this verse corpus. For example, the English site includes a superscription before Psalm 51:1, while the Spanish chapter page begins with the numbered verse. [English Psalm 51](https://text.recoveryversion.bible/19_Psalms_51.htm) · [Spanish Psalm 51](https://texto.versionrecobro.org/19_Psalms_51.htm)

Spanish targets preserve the edition’s literal `*en` where it appears. The publisher uses the asterisk to signal a distinction in the underlying Greek preposition. [Publisher’s explanation](https://www.lsm.org/es/hwmr/pdfs/SummerTraining2007/ST07-CSEpJnExt-08.pdf#page=6)

| Output under `processed/` | Purpose |
| --- | --- |
| `bible_es/train.jsonl` | Joint Old and New Testament training examples |
| `bible_es/validation.jsonl` | Model selection and error analysis |
| `bible_es/test.jsonl` | Final evaluation after model selection |
| `bible_es/manifest.json` | Per-book totals, exclusion IDs, length flags, chapter assignments, per-testament split counts, and split hashes |
| `nt_es/` | Standalone New Testament splits and manifest used by the earlier baseline |
| `nt_es_full.jsonl` and `nt/*_es.jsonl` | Whole-NT and per-book parallel corpora, including evaluation chapters |
| `john_es.jsonl` | Historical John 1 input for the first Bible adapter |

Each example contains `id`, `instruction`, `input`, and `output`. The split unit is a whole chapter. The joint corpus preserves every New Testament chapter’s earlier assignment, including the chapter-one material seen by the historical adapter.

Chapters sharing a whole English verse or Spanish translation are connected, including across testament boundaries. Matching ignores case and punctuation. A connected group inherits any frozen New Testament assignment. Other multi-chapter groups go to training. Eligible Old Testament chapters are sorted by the SHA-256 of their canonical chapter ID to fill validation and test, targeting 10% of the Old Testament chapters each. The remaining chapters go to training. Similar passages with different wording may occur across splits.

The older Bible checkpoints predate this rebuild. Git commit `046b317` retains the 490-row version of `nt_es_full.jsonl` used by the second run. Ministry source files contain two paired example paragraphs and are prepared separately.
