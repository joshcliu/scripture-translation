# Spanish robustness and multilingual pilots

## Selected Spanish model

On sketch5, `runs/marked-01/step-823` with `--retrieval` was the strongest Spanish configuration under the validation selection rule. The model translates one marked verse, sees its adjacent English verses where available, and retrieves two bilingual examples from the training chapters. On the same 119 held-out chapters used in the first study, it improved chrF++ by 1.22 points and reproduced 79 of 3,043 verses verbatim (2.60%). The earlier passage model reproduced 56 (1.84%). The test corpus and published references matched the original split checksum. All 6,086 retrieved example IDs belonged to training.

| Original test set | Verses | Previous chrF++ | Selected chrF++ | Previous verbatim | Selected verbatim |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old Testament | 2,225 | 72.01 | 73.23 | 39 | 65 |
| New Testament | 818 | 68.53 | 69.77 | 17 | 14 |
| Both | 3,043 | 71.18 | **72.39** | 56 | **79** |

Both systems reproduced 35 of the same verses exactly. The selected model gained 44 exact matches and lost 21. It returned the expected verse count in all 1,049 passages, up from 1,046, and completed every generation within the token limit. The expected number of poetic breaks was preserved in 268 of 282 eligible passages, down from 269. chrF++ measures character and word overlap with the edition. A verbatim verse also matches spelling, capitalization and punctuation. [Selected test scores](selected-test/scores.json) · Test translations (local `selected-test/predictions.jsonl`) · [Previous scores](../full_sft/tuned/scores.json) · [Selection record](selection.json)

## Four-way Spanish validation

| Model and inference method | chrF++ | Verbatim verses / 2,785 | Aligned passages / 975 | Published name present / 912 | Negative marker present / 572 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing passage model | 71.11 | 73 | 972 | 902 | 569 |
| Passage plus retrieval | 71.28 | 77 | 972 | 900 | 568 |
| Marked verse | 71.81 | 78 | 975 | **910** | **571** |
| Marked verse plus retrieval | **72.24** | **84** | **975** | 905 | **571** |

The chapter-paired 95% bootstrap interval for the chrF++ improvement over the existing passage model was −0.09 to +0.43 for retrieval alone, +0.44 to +0.95 for marked verses alone, and +0.86 to +1.38 for the combined method. Adding retrieval to the marked checkpoint gave a further 0.43 points, with a 95% interval of +0.24 to +0.64. Intervals use 1,500 resamples of complete validation chapters. Passage retrieval alone hit the generation budget once. The other three methods stayed within budget. [Paired comparisons](conditional-chrf-intervals.json)

The name diagnostic counts each audited name once per eligible verse. The negative-marker diagnostic checks for a Spanish negative marker when both the English and the reference express one. Unaligned passages receive zero credit for these checks. Individual markers and line counts give limited evidence about the surrounding meaning.

The ten-verse reading exposed tradeoffs. Both marked models preserved gleaning in Ruth 2:8, whereas both passage models changed it to reaping. Both passage models retained *Mi Padre* in John 20:17, whereas both marked models lost the first possessive. All four produced a singular verb for the edition's plural address in Genesis 3:4. Blinded reading (local `comparison/reading.md`) · [Metrics and uncertainty](comparison/comparison.json)

## Published wording and proper names

The Spanish reference lookup returned the exact stored publisher text for all 31,100 aligned numbered verses across both testaments, checked against the raw Spanish scrape. It supports ranges within a chapter. Supplying English text as well as a reference checks the two agree. The three editorial pointers excluded from the parallel corpus have no numbered verse text in the lookup.

In a separate diagnostic, all four systems missed *Ana* for Hannah in 1 Samuel 2:1 during validation. On the nine verses naming Hannah in 1 Samuel 1, the selected model used *Ana* in five unaided, eight with a glossary prompt, and all nine with the glossary and a single retry for a missing name. We verified the last result through the translation CLI on the full 28-verse chapter. The glossary entry came from an observed validation error. This single-name check measures a targeted correction and was excluded from model selection and the reported Spanish benchmark. Initial drafts (local `name-regression.json`) · Retry drafts (local `name-regression-retry.json`) · CLI checks on the full chapter (local `name-cli.json`)

## Preference training

The DPO run used 576 reference-backed training pairs and 144 validation pairs, balanced across six deliberate error types. It increased the relative preference for the published wording on 142 of 144 validation pairs. The raw sequence-probability ranking already favored the published text on 143 of 144 before training and still did afterward.

On actual Spanish validation translations, DPO moved chrF++ from 71.11 to 71.21, with a chapter-paired 95% interval of −0.04 to +0.25 for that change. Verbatim matches fell from 73 to 71. Correct passage line counts increased from 972 to 974. This run used synthetic alternatives. Eight blinded pairs of real model drafts from training verses are ready for a bilingual reviewer. [Preference training record](preference-run.json) · [Generation results](preference-comparison/comparison.json) · Training ballot (local `training-ballot.jsonl`)

## Multilingual generation

The best multilingual checkpoint was `runs/multilingual-01/step-26`, after one epoch. Each score below uses character-only chrF on the same 106 English verses. Spanish-only denotes the first full-Bible Spanish SFT checkpoint, step 419. All three trained target languages were represented equally in the multilingual pilot.

| Published reference | Pretrained Qwen | Spanish-only SFT | Three-language SFT |
| --- | ---: | ---: | ---: |
| Spanish | 58.60 | **70.49** | 64.90 |
| Traditional Chinese | 27.09 | 1.00 | **37.97** |
| Japanese | 24.27 | 3.19 | **40.74** |

All 37 multilingual outputs per language contained the expected script. Two Chinese passages and one Japanese passage had a verse-line count mismatch. There were no token-limit stops. In John 14:18, the Chinese draft inverted the assurance about orphans and added a statement about making disciples. These four New Testament chapters establish transfer and expose substantial remaining problems with meaning. The Spanish result also reflects the very different corpus sizes. [Multilingual scores](multilingual/scores.json) · [Multilingual training run](multilingual-run.json) · [Matched Spanish baselines](multilingual-spanish-baselines.json) · [Chinese publisher text](https://line.twgbr.org/recoveryversion/bible/43.html) · [Japanese publisher text](https://recoveryversion.jp/mb/read_List.php?f_BookNo=43&f_ChapterNo=14)

## Experiment design

The four Spanish conditions use the same 2,785 validation verses, aggregated into the same 975 passages from 119 chapters. The passage checkpoint is the previous model at the end of its first epoch. The marked checkpoint starts from the same pretrained Qwen3-4B-Base, sees the same 25,272 training verses for one epoch and predicts one marked Spanish verse at a time. It receives up to one adjacent English verse on either side within the same chapter. The passage model had 419 optimizer updates at that point in a two-epoch schedule. The marked model had 823 updates in a one-epoch schedule. The comparison between training recipes includes those differences.

For each checkpoint, the retrieval condition adds two English–Spanish examples ranked by BM25 against training English. Up to twelve of the rarest matching query terms contribute. Exact normalized query matches and duplicate example texts are excluded. Each saved prediction records the training verse IDs used. Published lookup is a separate operation keyed by book, chapter, verse and edition.

Before inspecting validation outputs, the selection rule was to keep candidates that at least match the existing passage model on chrF++, verbatim verse count and correctly aligned passage count. Among qualifying candidates, prefer the highest verbatim count, breaking ties by chrF++. The preference pilot can also qualify on those same criteria. The ten preselected validation verses provide an additional qualitative check on omissions, names, negation, address and repetition. The original test chapters have already been examined in the first full-SFT study.

The DPO pilot starts from the existing Spanish passage model. Its six groups of controlled errors remove negation, change a person’s name, change the addressee, substitute a theological term, omit a poetic clause or repeat a poetic clause. The published verse is the preferred response. Its changes to actual translations are measured on the full validation set. A separate training-only ballot collects bilingual preferences on real drafts.

The multilingual pilot starts from pretrained Qwen and uses aligned Spanish, Traditional Chinese and Japanese examples from the outset. Each language contributes the same 574 training verses in 16 chapters and 105 validation verses in four different chapters. The transfer comparison uses the earlier four test chapters, totaling 106 verses in each language. The pilot covers the New Testament.

## Reproducing the comparisons

Run from the repository root with the full-SFT dependencies installed. Choose fresh output directories for training and generation.

To try the selected Spanish checkpoint on sketch5, give one English verse per line. To retrieve an existing published verse, supply its reference.

```sh
.venv/bin/python translate --mode bible --lang es --checkpoint runs/marked-01/step-823 \
  --retrieval --text "He who has ears to hear, let him hear."
./translate --mode bible --lang es --reference 'John 14:16–18'
```

```sh
torchrun --standalone --nproc-per-node=2 scripts/train_full_sft.py \
  --format marked --epochs 1 --output runs/marked-01

for format in passage marked; do
  if [ "$format" = marked ]; then model=runs/marked-01/step-823; else model=runs/passage-full-01/step-419; fi
  for method in plain retrieval; do
    flag=""
    if [ "$method" = retrieval ]; then flag=--retrieval; fi
    python scripts/evaluate_full_sft.py --checkpoint "$model" --split validation \
      --batch-size 40 $flag --output "results/robust-01/$format-$method"
  done
done
python scripts/compare_robustness.py --results results/robust-01 \
  --output results/robust-01/comparison

torchrun --standalone --nproc-per-node=2 scripts/train_preference.py \
  --checkpoint runs/passage-full-01/step-419 --output runs/preference-01

python scripts/evaluate_transfer.py prepare-pilot --output data/multilingual-robust-01
torchrun --standalone --nproc-per-node=2 scripts/train_full_sft.py \
  --data data/multilingual-robust-01 --epochs 2 --output runs/multilingual-01
```

The preference trainer also accepts `--reviewed ballot.jsonl`. A reviewer can mark A, B or tie and record the reason for each pair. The importer checks the English and the published reference against the training split and uses only affirmative A/B judgments. [Aligned multilingual sample manifest](multilingual-data-manifest.json)
