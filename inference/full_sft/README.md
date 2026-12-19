# First full-parameter Recovery Version translation run

## Checkpoint

On sketch5, the selected model is in `runs/passage-full-01/step-419`. It contains the Hugging Face model configuration, BF16 weights and tokenizer. Run from the private project environment on an available GPU.

```sh
# Run from the repository root.
source .venv/bin/activate
./translate --mode bible --lang es --checkpoint runs/passage-full-01/step-419 \
  --text "Incline Your ear to me; / Deliver me speedily."
```

## Training and selection

The earlier Bible adapter trained on a 490-row New Testament file. This experiment started from the pretrained `Qwen/Qwen3-4B-Base` at revision `906bfd4b4dc7f14ee4320094d8b41684abff8539`. All 4,022,468,096 parameters received gradient updates on two NVIDIA RTX 6000 Ada GPUs. Training used AdamW with a peak learning rate of 1e-5, a 4% warmup and cosine decay, BF16 computation, FP32 master weights and a limit of 3,072 padded tokens per GPU.

The model saw 25,272 training verses from both testaments in each pass. New groupings of one to four adjacent verses gave 13,080 and 13,101 training passages across the two epochs, with 989,522 and 989,551 supervised tokens respectively. A whole-chapter validation split supplied 2,785 verses in 975 passages. The criterion for model selection was mean negative log likelihood per Spanish target token, including the end-of-text token. Lower values show that the model assigned the published wording a higher probability.

| Training point | Optimizer step | Validation loss |
| --- | ---: | ---: |
| Pretrained | 0 | 0.8282 |
| Half an epoch | 209 | 0.5576 |
| One epoch, selected | 419 | **0.5111** |
| One and a half epochs | 628 | 0.5303 |
| Two epochs | 838 | 0.5305 |

The second pass reduced the training loss while increasing the validation loss. The run took about 22 minutes from initial validation through the final validation on sketch5. Training software was PyTorch 2.4.0+cu121, Transformers 4.53.3 and Accelerate 1.10.1. [Run configuration](run.json) · [Training metrics](metrics.jsonl) · Corpus manifest (local `../../data/processed/bible_es/manifest.json`)

## Spanish against the published edition

Both models translated the same 1,049 passages, drawn from 119 test chapters. They received only English verse text, the same instructions and the same greedy decoder. The decoder stops at EOS, a newline after the requested number of verse lines, or a source-derived token limit. chrF++ measures the overlap of character and word sequences with the published Spanish on a 0–100 scale. Verbatim matches require the published spelling, case and punctuation. When output and reference line counts differ, the passage receives zero verbatim verse matches.

| Held-out split | Verses | Pretrained chrF++ | Full SFT chrF++ | Verbatim verses, pretrained → full SFT |
| --- | ---: | ---: | ---: | ---: |
| Old Testament | 2,225 | 57.27 | 72.01 | 0 → 39 |
| New Testament | 818 | 57.44 | 68.53 | 0 → 17 |
| Both | 3,043 | 57.31 | **71.18** | **0 → 56 (1.84%)** |

| Passage-level check | Pretrained | Full SFT |
| --- | ---: | ---: |
| Expected number of nonempty verse lines | 1,023 / 1,049 | 1,046 / 1,049 |
| Empty translations | 14 | 0 |
| Reached token limit | 1 | 0 |
| Matched the reference count of printed poetry breaks | 251 / 282 | 269 / 282 |
| Matched the reference count of *Jehová* when the English used *Jehovah* | 297 / 409 | 404 / 409 |
| Used *benevolencia amorosa* when the edition used it for *lovingkindness* | 0 / 19 | 19 / 19 |

The terminology check requires the English and Spanish terms in the same reference verse, and checks for the Spanish phrase anywhere in the generated passage. Counts of breaks and names alone cannot establish correct placement or meaning. The tuned outputs with a missing line began at Deuteronomy 24:7, Ecclesiastes 1:1 and 1 Corinthians 9:22. The CLI now flags a line-count mismatch for review.

In the blinded reading I preferred full SFT on six passages and the base model on two. Both mishandled the opening address in Ruth. John 14 shows a substantive improvement in theological wording and imagery. Ecclesiastes shows why the translation still needs comparison with the source, even when its vocabulary sounds like the edition. These nine selected passages illustrate particular strengths and errors. The test chapters were held out from this fine-tuning run. Qwen's exposure to biblical material during pretraining is unknown.

Blinded reading with the reasons for each choice (local `review/reading.md`) · [Pretrained scores](base/scores.json) · [Full-SFT scores](tuned/scores.json) · Pretrained translations (local `base/predictions.jsonl`) · Full-SFT translations (local `tuned/predictions.jsonl`)

## Transfer to other published Recovery Versions

Both models translated Matthew 9, John 14, Romans 12 and 1 Corinthians 2 into Traditional Chinese and Japanese. All 106 English verses belong to the held-out split. The prompt changes only the requested language. Gold text is matched by book, chapter and verse, with headings and footnote markers removed before scoring. These scores use character-only chrF, which avoids relying on word segmentation in Chinese and Japanese. Compare the two models within each row.

| Edition | Pretrained chrF | Spanish-tuned chrF | Passages containing target script, pretrained → tuned |
| --- | ---: | ---: | ---: |
| Traditional Chinese | 27.09 | 1.00 | 37 / 37 → 4 / 37 |
| Japanese | 24.27 | 3.19 | 37 / 37 → 7 / 37 |

The Spanish-trained model often answered in Spanish under both prompts. The script check counts any Han character for Chinese and any kana for Japanese. It can count a mixed-language output or simplified Chinese. On John 14:16–18, for example, the tuned model answered in Spanish under both prompts. These four chapters give a direct test of Spanish-only transfer. A multilingual training comparison would need examples and independent validation chapters in each target language. [Chinese online edition](https://line.twgbr.org/recoveryversion/bible/43.html) · [Japanese online edition](https://recoveryversion.jp/mb/read_List.php?f_BookNo=43&f_ChapterNo=14) · [Pretrained scores](transfer-base/scores.json) · [Full-SFT scores](transfer-tuned/scores.json)
