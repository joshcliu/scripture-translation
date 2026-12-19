# Recovery Version translation benchmark v1

This historical benchmark requires separately authorized local inputs and references. The archive contains its manifest, audit records and aggregate results. For a runnable comparison using the files in this checkout, see the [open transfer study](../../inference/open_transfer/README.md).

This benchmark measures English-to-Spanish translation against the published Spanish Recovery Version. The main research outcome is **consequential meaning errors per 100 reviewed verses**. Among pairs that both preserve the meaning, record which better preserves the edition’s voice. Balanced chrF++ gives an inexpensive signal on every verse while an experiment is running.

| Set | Verses | Chapters | Use |
| --- | ---: | ---: | --- |
| Quick | 216 | 54 | Screen a prompt, model or retrieval change on the same inputs |
| Development | 3,043 | 119 | Compare systems across eight sections of both testaments and prepare a blinded reading |
| Confirmation | 1,736 | 75 | Evaluate a frozen finalist trained and selected with the protected pools |
| Meaning controls | 48 candidates for 12 verses | 12 | Test an evaluator on genuine errors, faithful alternatives and controlled edits |
| Wording decisions | 96 decisions in both orders | 8 | Test source interpretation, including 32 cases with two faithful answers |

Quick is a subset of development. Development draws on 39 books. Confirmation covers 65, with Ruth represented in development. The two broad sets together cover all 66 books. Chapter selection and duplicate filtering are fixed in the [manifest](manifest.json).

## Start an experiment

Run from the repository root. CPU scoring needs only the benchmark extra. Each translator receives a source-only JSONL export. The default export contains a verse ID and English text. The context track adds neighboring English, and the original track also adds aligned Hebrew or Greek when available.

```sh
python -m pip install -e '.[benchmark]'
python scripts/translation_benchmark.py inputs --split quick --track english \
  --output results/benchmark-v1/quick.en.jsonl
```

Write one record per verse, for example `{"id":"genesis_5_1","translation":"…"}`, using the actual exported IDs. A blank translation counts as a failure. Missing, extra or duplicate IDs invalidate the submission. A complete development file may also be scored on quick. The scorer accepts archived multi-verse predictions after checking each English source and Spanish reference against the frozen corpus.

One command compares a candidate with the existing scripture-tuned Qwen. This example replays a real candidate that is included in the repository.

```sh
python scripts/translation_benchmark.py experiment benchmarks/spanish_v1/opus-predictions.jsonl \
  --name 'OPUS-MT, English verse, four beams' --track english --split quick \
  --output results/benchmark-v1/runs/opus-quick
```

Use `--baseline FILE` to change the incumbent. With `--split dev`, the same command saves a scorecard, a chapter-paired comparison, the normalized candidate translations, and a blind reading packet. It requires a new output directory, so earlier experiments remain reproducible. Record model revision, prompt, retrieval pool and decoding settings with each candidate. Use the target-assisted track for any run given hand-proposed Spanish phrases. Keep its comparisons with other assisted systems when evaluating how the translator would perform in deployment.

For a project Qwen checkpoint on sketch5, use the same marked-verse decoder as training. Here is the input-to-prediction command for the original-informed arm of the matched quick run.

```sh
python scripts/translation_benchmark.py inputs --split quick --track original \
  --output results/benchmark-v1/quick.original.jsonl
python scripts/benchmark_qwen.py results/benchmark-v1/quick.original.jsonl \
  runs/aligned-02-original/step-1475 results/benchmark-v1/original-candidate.jsonl \
  --memory results/benchmark-v1/training/aligned --examples 2
```

The runner saves retrieved verse IDs, stop reasons, model and data hashes, and a count of fallbacks to English. It translates every exported verse. The development set includes 42 verses without a reliable original alignment and confirmation includes 34. The English-only arm uses the context export and its English-trained checkpoint. To regenerate the open MT baseline, pass an English export and an output filename to `scripts/benchmark_opus.py` in a MarianMT environment with PyTorch, Transformers and SentencePiece. The default model revision matches the [archived weights and tokenizer](../../inference/mt_baselines/manifest.json).

## How to read a score

**Meaning.** Review one prespecified verse per sampled chapter, 54 on development and 53 on confirmation. Give the reader only the ballot and ratings template. Each row includes neighboring English, an original when available, published Spanish and two anonymous renderings. Give each rendering a boolean consequential-error grade. Count changed actors, addressees, quantities, polarity, relations, meaningful omissions and additions. A difference in wording is compatible with a faithful grade. Give a specific reason for every pair. If both preserve the meaning, choose A, B or a tie for voice, considering diction, cadence, parallelism, repetition and register. Otherwise leave voice null. Multiple readers can save independent ratings against the same ballot.

```sh
python scripts/translation_benchmark.py read-score benchmarks/spanish_v1/dev-reading \
  benchmarks/spanish_v1/dev-reading/ratings.jsonl --output results/benchmark-v1/replayed-reading.json
```

The scorer reports errors introduced and corrected, errors per 100, a paired 95% interval on their difference, voice preferences and ties. The interval resamples reviewed chapters within their sections and reflects chapter sampling for that reader. Reader disagreement is a separate source of uncertainty. On a final comparison, have bilingual readers grade independently and resolve disputed cases with the source before drawing a conclusion about meaning or feel.

**Edition wording.** SacreBLEU 2.5.1 scores individual Spanish verses as segments, using case-sensitive chrF++ with character orders 1–6 and word orders 1–2. Compute a corpus score inside each chapter, take the mean chapter score within each of eight sections, then average the eight sections equally. The four OT sections and four NT sections therefore carry equal total weight. The scorecard includes conventional corpus chrF++, exact matches, edition-term hits, poetry break counts, empty outputs and book and section breakdowns. Earlier reports often concatenated verse lines into passages, which changes the corpus score. The paired comparison resamples chapters 4,000 times within section, and lists the largest drops for inspection. A section with only one sampled chapter has no estimable within-section variance.

**Research loop.** Choose the baseline and proposed change before inspecting outputs. Use quick to screen, then run contenders on all development verses and grade their fixed blind readings. Give priority to fewer meaning errors, then to voice among faithful pairs. Use the chapter scores to localize gains and losses. Retain an inconclusive comparison when the reading is too small or the reviewers disagree. Freeze the finalists, prompts and retrieval settings before a confirmation comparison. Repeated inspection of the same confirmation answers turns that panel into development data for later experiments.

## Initial comparisons

| Translation workflow | Quick balanced chrF++ | Development balanced chrF++ | Development corpus chrF++ |
| --- | ---: | ---: | ---: |
| Gemma 4 31B, off the shelf with bilingual examples | 68.27 | 69.59 | 71.00 |
| Qwen3-4B, scripture SFT with bilingual examples | 68.48 | 69.44 | 71.50 |
| Index 2B, scripture SFT with bilingual examples | 65.20 | 66.07 | 67.89 |
| Hy-MT2 7B with bilingual examples | 64.93 | 64.89 | 66.20 |
| Helsinki OPUS-MT, English verse alone | 63.98 | 63.84 | 64.90 |

The first four rows rescore archived generations. OPUS translated all 3,043 development verses for this release. Gemma reached its token limit on one archived passage, which remains in its score. On the balanced development score, Gemma minus Qwen was +0.15 with a paired 95% interval of −0.34 to +0.65. For Romans through Philemon the difference was +2.71, while Qwen led in History by 1.31. Those sections contain different numbers of held-out chapters. [Machine-readable scores and section counts](baselines.json)

One AI reader graded the 54 anonymous pairs before opening the key. Qwen had consequential errors on 14 verses and Gemma on two. Both erred on the two shared failures, where they changed singular address to plural in Deuteronomy 28:45 and Psalm 147:12. In Revelation 4:8, Qwen repeated a present tense and lost the past in the threefold description of God. Gemma retained the temporal sequence. Among the 40 mutually faithful pairs, the reader preferred Gemma’s voice 19 times and Qwen’s 11 times, with 10 ties. These are development judgments by one reader for direct translation. Both models drafted the verse directly in this comparison. Anonymous ballot (local `dev-reading/ballot.jsonl`) · Reasons (local `dev-reading/ratings.jsonl`) · [Decoded totals](dev-reading/scores.json)

The full development comparison includes Google Translate and both matched Qwen checkpoints before and after Gemma revision on the same 3,043 verses. It includes a five-way masked reading on the 54 fixed verses. [Full development comparison](../../inference/dev_editor/README.md)

A second experiment sampled 100 fresh development verses across 58 chapters to compare an ordinary second Gemma edit with a source-checked edit. The report includes the anonymous passage-level reading packet, both readers' grades and a checker calibration on 48 controls. [Second-edit experiment](../../inference/second_edit/README.md)

On the separate 96-verse, eight-chapter challenge, Google Translate scored 72.20 corpus chrF++. Google drafts revised by Gemma reached 76.30, and Qwen drafts revised by the same editor reached 74.91. [Google challenge outputs and blind reading](../../inference/mt_baselines/README.md)

On sketch5 we also ran the two matched full-SFT checkpoints on the 216 quick verses. Each received the same two retrieved examples for every verse. English-only SFT scored 69.20, and original-informed SFT scored 69.80. The +0.60 difference had a paired 95% interval of −0.10 to +1.32. Both produced all 216 verses and stopped at EOS. One verse fell back to English because its original could not be aligned. English outputs (local `quick.english-sft.jsonl`) · Original-informed outputs (local `quick.original-sft.jsonl`)

To compare another translator directly to Google on the same English verses, export the 96 inputs with `python scripts/benchmark_baselines.py --google-inputs results/benchmark-v1/google96.en.jsonl`. Run the translator on those inputs, then pass its JSONL predictions to `python scripts/benchmark_baselines.py --google-candidate FILE`.

Reproduce the tables and diagnostics offline with `python scripts/benchmark_baselines.py --output results/benchmark-v1/baselines.json`.

## Test the evaluator and wording decisions

```sh
python scripts/benchmark_diagnostics.py inputs meaning --output results/benchmark-v1/judge-inputs.jsonl
python scripts/benchmark_diagnostics.py inputs wording --evidence --output results/benchmark-v1/choice-inputs.jsonl
```

Meaning inputs contain the English, original, published Spanish and one candidate. Return `{"id":"…","error":true}` or false. Wording inputs present two phrases and the source verse. Choose A or B when only one preserves the reading, or C when both are faithful. Return `{"id":"…","choice":"C"}`. The evidence option adds the English interpretive note. Inputs use opaque item IDs and omit answer keys and error labels. Grade either file with `python scripts/benchmark_diagnostics.py score SUITE --predictions FILE --output SCORE.json`.

On the observed controls, the archived judge detected 9 of 12 real meaning errors and wrongly flagged 2 of 12 faithful alternatives. On the edited controls, it detected 12 of 12 and wrongly flagged one. Gemma made the correct wording decision in both presentation orders on 89 of 96 items without the note and 92 with it. Use these controls when changing the evaluator or evidence format. Open translation quality requires its own reading. Calibration cases (local `../../inference/source_revision/calibration.json`) · Wording cases (local `../../inference/wording_decisions/panel.json`)

### Automated meaning flags on new translations

The reference-aware evaluator on sketch5 can read two submitted systems alongside all 48 calibration controls. It receives anonymous candidates, scores identical outputs for a verse once, and saves the flags, control results, and the exact IDs where a flag appeared or cleared. Its cache binds the prompts and model weights. A completed cache can be replayed locally.

```sh
python scripts/benchmark_meaning.py --split quick \
  benchmarks/spanish_v1/quick.english-sft.jsonl benchmarks/spanish_v1/quick.original-sft.jsonl \
  --output results/benchmark-v1/new-meaning-comparison
```

On the matched quick run, the evaluator flagged 76 of 216 English-only drafts and 65 original-informed drafts. It cleared 28 flags and introduced 17. On the independent grading of the 54 paired development verses, it caught 7 of the AI reader’s 16 error judgments across 108 translations and raised 11 flags on translations the reader accepted. These disagreements make individual flags worth inspecting before selecting a system. Supply `--reading DIRECTORY` on a matching pair to measure agreement against any completed blind reading. [Quick flags](meaning-quick/scores.json) · [Comparison with the blind reader](meaning-reading/scores.json)

## Training and confirmation

The historical corpus had already been used for training, checkpoint selection or reported evaluation. Development reuses its original test chapters. The confirmation reserve comes from its original **training** chapters. Legacy project checkpoints and their downstream editors are therefore ineligible for a clean confirmation claim. Exposure to public scripture during foundation-model pretraining is unknown.

The builder chooses confirmation chapters deterministically by book, skipping previously identified challenge and practice chapters. It reserves each whole chapter. One reserved verse whose wording overlaps previous evaluation material is excluded from the confirmation score. New training, checkpoint selection and bilingual retrieval exclude every reserved chapter and historical challenge chapter. Both training pools also remove exact normalized English or Spanish duplicates, exact normalized originals when available, and English or Spanish near-duplicates against the held material. The near-duplicate rule requires at least eight tokens and Jaccard similarity of at least 0.80 on five-word shingles. It catches substantial textual overlap. Paraphrases and shared subject matter can still occur.

| Pool | Training verses | Validation verses | Intended use |
| --- | ---: | ---: | --- |
| bilingual | 22,593 | 1,946 | English-only training or retrieval across all eligible verses |
| aligned | 22,252 | 1,910 | Matched English-only and original-informed training, or shared retrieval |

Both pools use the existing trainer’s manifest format. Use `--data results/benchmark-v1/training/aligned` for both arms of a matched SFT comparison and use its train file for retrieval. Some very short books contribute their only chapter to the reserve. The [bilingual audit](audit-bilingual.json) and [aligned audit](audit-aligned.json) verify the saved hashes, chapter exclusion and overlap checks. Source inputs alone suffice for generation, and scoring reads the hash-checked Spanish corpus separately.

To rebuild, obtain the two pinned source editions and three named input files as specified in the [aligned-source reproduction instructions](../../inference/aligned_sft/README.md). Run the builder from the project root. It verifies the source content and rejects a rebuild that would change the existing release manifest.

```sh
python scripts/build_translation_benchmark.py --source-files /path/to/source-files --wlc /path/to/morphhb/wlc
python scripts/translation_benchmark.py audit-training results/benchmark-v1/training/aligned
```

To score confirmation, put a `NAME.run.json` beside `NAME.jsonl`. Include the benchmark `version` (`recovery-en-es-v1`), run `name`, `base_models`, the `predictions_sha256`, and all project `project_checkpoints` as objects with `train_sha256` and `validation_sha256`. List every inference retrieval pool under `retrieval_sha256`. Use empty lists for project training and retrieval for a plain off-the-shelf system. Set `target_access` to `none` or `protected-training-only`. Set `reserved_data_excluded` to true after checking the full pipeline, including upstream drafts, model selection and retrieval. The scorer checks the declared hashes against the release pools. This is an exposure declaration by the experimenter. An undocumented training source, prompted target wording or repeated tuning on confirmation compromises the claim.

The Hebrew text is derived from OSHB. The Greek text uses the pinned Tischendorf export. Original-language fields are omitted for ambiguous mappings and unavailable or unsupported text, including Aramaic. The source-edition notes detail extraction, attribution and licenses. [Original-language sources](../../inference/aligned_sft/README.md#original-texts-and-alignment)
