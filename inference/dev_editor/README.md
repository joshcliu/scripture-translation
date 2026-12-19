# Full development comparison of Qwen, Gemma revisions and Google Translate

Gemma revision produced the largest improvement in meaning and Recovery Version voice in this experiment. The Hebrew/Greek-informed Qwen followed by Gemma came closest to the published Spanish across 3,043 verses. The blinded reading favored both revised systems over Google and left the choice between the two revised systems open.

| Spanish translation | Balanced chrF++ ↑ | Corpus chrF++ ↑ | Exact verses / 3,043 | Meaning errors / 54, blind reading ↓ | Automatic flags / 3,043 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Google Translate | 65.48 | 66.15 | 17 | 7 | 722 |
| English-only Qwen | 69.55 | 71.44 | 71 | 11 | 896 |
| English + Hebrew/Greek Qwen | 70.53 | 72.34 | 73 | 17 | 883 |
| English-only Qwen → Gemma | 72.32 | 73.71 | 85 | 0 | 492 |
| English + Hebrew/Greek Qwen → Gemma | **72.76** | **74.15** | **99** | **0** | **492** |

Balanced chrF++ measures overlap with the published Spanish. It gives each of eight biblical sections equal weight. The revised original-informed pipeline led Google by **7.29 points** (chapter-paired 95% interval +6.59 to +8.00), winning 118 of 119 chapters. The revised English-only pipeline led Google by **6.85** (+6.14 to +7.56), winning 117 chapters. All five submissions covered every verse, and all model generations completed within their token limits. [Five full scorecards and paired intervals](scores.json)

Adding the original to Qwen improved draft wording by **0.98** (+0.71 to +1.26). After Gemma the advantage was **0.44** (+0.21 to +0.67) across 80 chapter wins and 39 losses. Gemma improved the two starting drafts by **2.77** points for English-only (+2.35 to +3.23) and **2.23** for original-informed (+1.91 to +2.60). The drafters agreed verbatim on 766 verses. After revision they agreed on 1,535. On the fixed reading, the original-informed draft had more meaning errors despite its better wording score, illustrating why the two outcomes are reported separately.

### Meaning and Recovery Version voice

The 54-verse blind reading found consequential errors in 11 English-only drafts, 17 original-informed drafts and seven Google translations. Both revisions cleared every detected draft error on this panel. Voice preferences below include only verses where both compared systems preserved meaning. Each interval estimates the candidate's wins minus its comparator's wins, as a percentage of mutually faithful pairs.

| Candidate | Comparator | Eligible | Candidate preferred | Comparator preferred | Tied | 95% interval for net voice preference |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Revised English-only | Google | 47 | 26 | 10 | 11 | +10.9 to +55.3 percentage points |
| Revised original-informed | Google | 47 | 25 | 10 | 12 | +10.0 to +53.2 |
| Revised original-informed | Revised English-only | 54 | 11 | 8 | 35 | −9.3 to +20.4 |
| Revised English-only | Its draft | 43 | 22 | 4 | 17 | +23.1 to +60.0 |
| Revised original-informed | Its draft | 37 | 15 | 2 | 20 | +16.3 to +52.6 |

Of the 35 voice ties between the revised pipelines, 21 were identical Spanish and 14 were different wordings judged equally effective. Zero observed errors in this fixed reading leaves uncertainty about unsampled verses. The separate targeted check below found shared errors in other chapters. Development contains 39 books and has already informed model selection. These results support using the revised original-informed pipeline as the working baseline for edition wording. Establishing a voice advantage over the revised English-only pipeline will require independent readers and fresh eligible chapters. [Paired reading outcomes](reading-scores.json) · [Benchmark and confirmation eligibility](../../benchmarks/spanish_v1/README.md#training-and-confirmation)

### Automatic meaning check

The reference-aware Qwen evaluator flagged **492** verses for each revised system. It flagged 407 of the same verses and 85 unique to each. Across 270 system-by-verse judgments on the fixed reading, it detected 21 of the reader's 35 error judgments and raised 29 flags on renderings the reader accepted. Counts include shared renderings credited to multiple systems. On the 48 calibration controls repeated on each GPU, it caught 8 and 9 of 12 observed errors on the two workers, and all 12 deliberately introduced errors on both. Each worker falsely flagged two observed faithful candidates and one constructed faithful candidate. These discrepancies limit what an automatic flag count can establish about meaning. [Automatic totals, calibration and reader agreement](automatic-meaning.json)

## Design

All five systems translate the same 3,043 English Recovery Version verses in 119 development chapters. The two full-parameter Qwen3-4B checkpoints were trained on matched verse targets. Each drafts one verse with neighboring English and the same two bilingual examples. The original-informed checkpoint also receives aligned Hebrew or Greek when available. For 42 verses the benchmark supplies English alone. Both arms use the filtered aligned training pool for retrieval. [Benchmark](../../benchmarks/spanish_v1/README.md) · [Matched checkpoints](../aligned_sft/README.md)

Gemma 4 31B revises each draft independently with the same ordinary editing prompt, English neighbors, aligned original when available, and twelve bilingual examples. Even the revision of the English-trained draft receives the available original. A comparison of the two edited arms therefore tests whether the source used by the **drafter** still matters after a common editor. Identical Spanish drafts on the same verse share a single revision. The editor receives no verse-specific Spanish suggestions, published target, footnotes or Life-study material. [Frozen protocol](protocol.json)

Google receives one English verse per native Google Sheets formula, with source and target languages set to English and Spanish. The three-column export is checked against every benchmark ID and English verse before its Spanish is scored. The service exposes no model identifier. The earlier 96-verse study used Google's website with the displayed Advanced option. Captured Google translations (local `google.jsonl`) · Service record (local `google.run.json`) · [Google's documentation](https://support.google.com/docs/answer/3093331?hl=en)

Five-way close reading uses the 54 verse IDs fixed in benchmark v1, each from a different chapter. For each verse, identical renderings appear once and the remaining candidates receive randomly assigned labels. The ballot includes neighboring English and the available original. For this reading, the displayed evidence was the marked English verse, the published Spanish, and the anonymous candidates. One AI reader graded material changes of meaning as zero and ranked the faithful candidates for diction, cadence, emphasis, parallelism and register, allowing ties. The 219 distinct renderings were graded and the ratings saved before the key was opened. The reader had encountered this benchmark's verses in prior work. Paired uncertainty is estimated by resampling chapters within each of the eight sections. This quantifies sampling across the represented chapters for the same reader. Independent bilingual readers could assess the reproducibility of those judgments. Blind ballot (local `ballot.jsonl`) · Verse-level grades and reasons (local `ratings.jsonl`) · [Paired reading results](reading-scores.json)

## What changed in individual verses

* **Genesis 5:31.** The original-informed draft gave Lamech's age as 770. The English-trained draft, Google, and both revised outputs gave 777.
* **1 Corinthians 9:20.** Both Qwen drafts dropped the main action in Paul's first comparison. Google restored the verb but rendered Paul as becoming a Jew. Both revisions retained the distinction between becoming **as** a Jew and becoming a Jew.
* **1 Kings 18:38.** Both drafts put the water in a circle. Both revisions recovered the trench. Google already had the trench and matched the published Spanish verse exactly.
* **Job 36:11.** All five preserved the promise and its condition. Google's ending *y sus años en deleite* was preferred for its cadence over the two revised endings, *en agradables circunstancias* and *en agradables cosas*. Decoded mappings (local `key.json`) · Reasons (local `ratings.jsonl`)

The supplementary check sampled verses where the evaluator flagged one or both edited arms. Within each of the three possible flag patterns, it selected the three lowest SHA-256 hashes of `dev-editor-flag-audit/VERSE_ID` outside the fixed 54. The reader saw the source, reference and anonymous edited Spanish before decoding the arms. Three of the nine verses contained a consequential issue in both revisions. In **Isaiah 59:2**, both made God's failure to hear sound like the purpose of hiding His face. The edition presents it as the result. Both also changed the number of possessors in **Deuteronomy 12:5** and made the judges in **Hosea 13:10** the topic of the request where the Spanish edition addresses the request to them. In **Ezekiel 3:17** both translations preserved the commission and differed only in punctuation, yet the evaluator flagged only one. Because all nine verses were selected from flagged cases, the three findings cannot estimate an overall error rate. All nine readings, flags and reasons (local `flag-audit.jsonl`)

## Reproduction

To rescore the archived Spanish, run `scripts/development_editors.py score` and `scripts/development_editors.py reading` with the benchmark dependencies installed. To regenerate Qwen on sketch5, run the following from the repository root for each arm, using its respective `ARM` and `TRACK`. The pairs are `english/context` and `original/original`.

```sh
ARM=english
TRACK=context
WORK=results/dev-editor-01
.venv/bin/python scripts/translation_benchmark.py inputs --split dev --track "$TRACK" --output "$WORK/$TRACK.jsonl"
.venv/bin/python scripts/benchmark_qwen.py "$WORK/$TRACK.jsonl" "runs/aligned-02-$ARM/step-1475" \
    "$WORK/draft-$ARM.jsonl" --memory results/benchmark-v1/training/aligned --examples 2 --batch-size 24
```

Use a fresh work directory on a new run. Copy both draft files and their `.run.json` sidecars to the study directory before assembly.

On sketch5, run one shard per available GPU. The editor caches only complete outputs and validates prompt, draft and model hashes before reuse.

```sh
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/development_editors.py edit --shards 2 --shard 0
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/development_editors.py edit --shards 2 --shard 1
.venv/bin/python scripts/development_editors.py assemble
.venv/bin/python scripts/development_editors.py score
.venv/bin/python scripts/development_editors.py reading
```

To reproduce the supplementary automatic flags, run `scripts/development_meaning.py run --shards 2 --shard N` for each shard with the project judge on sketch5 and then `scripts/development_meaning.py summarize`. Each shard also grades the benchmark's 48 known controls. A disagreement between the judge and the blinded reader is retained in the agreement counts.
