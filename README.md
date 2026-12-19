# English–Spanish scripture translation research

**Paused · December 2026.** This repository records experiments in preserving meaning, terminology and cadence when translating scripture from English to Spanish. The [open transfer study](inference/open_transfer/README.md) is the place to resume. It includes a public-domain evaluation panel, saved predictions, scoring checks and the status of the unfinished comparison.

## What we learned

- On [3,043 development verses](inference/dev_editor/README.md), Qwen with Hebrew or Greek context followed by one Gemma revision scored 72.76 balanced chrF++ against the Spanish Recovery Version. Google Translate scored 65.48. This metric measures wording overlap. A [fresh 100-verse reading](inference/second_edit/README.md) found eight consequential errors that neither second-edit strategy fixed.
- [Five million tokens of Europarl pretraining](inference/pretraining_pilot/README.md) improved held-out parliamentary text loss. Before scripture fine-tuning, it reduced overlap with Reina-Valera 1909 by 4.12 balanced chrF++ points. The matched comparison after fine-tuning remains unverified. The two studies use different Spanish editions and different chapters.

## Check the archive

Use Python 3.11 or newer from the repository root. The benchmark extra enables CPU scoring of the saved predictions. These checks need no GPU or model download in a clean checkout.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[benchmark]'
.venv/bin/python -m unittest discover -s tests
.venv/bin/python scripts/validate_mvp.py
```

The smoke test uses mock backends in a fresh checkout. Tests specific to local corpora and private benchmark files skip when those files are absent. The current tree excludes source exports, training splits, model weights and passage-level Recovery Version submissions. Historical reports label local artifacts separately. The [original proposal](PROJECT.md) and [technical plan](IMPLEMENTATION.md) describe the early adapter design.

The historical commands below document the original work. Obtain permission for the intended use before collecting, training on or evaluating LSM material. This repository grants no rights to those texts. See [LSM’s policy](https://www.lsm.org/copyright-policy.html).

## Historical Recovery Version experiments

Full-parameter training started from `Qwen/Qwen3-4B-Base` and used both testaments. The earlier Bible and ministry adapter experiments are documented below.

The [Spanish research benchmark](benchmarks/spanish_v1/README.md) provides a 216-verse quick comparison, a 3,043-verse development scorecard, blinded meaning and voice review, and a 1,736-verse reserve for future training runs.

The two scripture-trained Qwen models, their Gemma revisions and Google Translate have been evaluated on every development verse. The report includes the five-way blind reading, paired chapter results and examples of meaning errors that survive revision. [Full development comparison](inference/dev_editor/README.md)

The [first full-training report](inference/full_sft/README.md) includes the sketch5 checkpoint path, validation history and held-out translation results.

The selected Spanish checkpoint on sketch5 is `runs/marked-01/step-823` with `--retrieval`. It scored 72.39 chrF++ on the held-out chapters and reproduced 79 of 3,043 verses verbatim. The [robustness experiments](inference/robustness/README.md) include the inference command, four-way Spanish comparison, preference optimization results and three-language pilot.

The [model-size comparison](inference/model_sizes/README.md) tests newer 2B, 4B, 7B, 31B and 35B models against the same published Spanish. On all 3,043 held-out verses, off-the-shelf Gemma 4 31B scored 71.82 chrF++ and reproduced 66 verses verbatim. Full-parameter tuning of Index 2B on 2,048 verses produced a 68.97 chrF++ model. A 256-verse training pilot on Gemma reduced its score to 6.66 with zero verbatim verses, despite improved validation loss.

On a separate 48-verse validation panel, Gemma revision brought the scripture-tuned Qwen drafts closer to the published Spanish. A blinded AI reading found five consequential errors in the original-informed drafts and zero after revision, including when the editor saw only English source evidence. The automatic evaluator missed three of twelve archived meaning errors. The [source and revision study](inference/source_revision/README.md) contains the matched controls, results by testament, and a proposed model informed by LSM’s published translation process.

The [matched full-SFT study](inference/aligned_sft/README.md) trained two Qwen3-4B models from the same base on 24,496 verses. Adding aligned Hebrew or Greek improved draft chrF++ from 70.79 to 72.12 on 16 fresh chapters. After identical Gemma revision the scores were 72.78 and 73.29. A blinded AI reading found consequential errors on four of 48 verses in each pipeline, with 11 voice preferences for original-trained drafts, nine for English-only and 23 ties among the 43 faithful pairs.

Giving Gemma twelve bilingual training examples improved chrF++ from 73.19 to 73.74 on the same 381 held-out verses. A blinded AI reader preferred the twelve-example wording on 14 verses and the two-example wording on six, with 25 ties among the faithful pairs. English footnotes and Life-study excerpts helped on individual interpretive decisions. [Editorial context experiment](inference/editor_context/README.md)

On eight newly held-out chapters, Gemma revision reduced consequential Spanish meaning errors from 10 to 2 in a 48-verse blind AI reading. Giving the editor two candidate phrases reduced the count to 1. Adding LSM explanations improved Gemma’s wording decisions from 89 to 92 out of 96 while leaving the whole-verse error count at 1. Full-parameter decision practice improved Qwen’s own recognition much more than its free translations. [Spanish wording and decision-training experiments](inference/wording_decisions/README.md)

On the same 96 English-to-Spanish test verses, Google Translate scored 72.20 chrF++, untuned Gemma scored 73.19, and the ordinary Qwen–Gemma pipeline scored 74.91. Giving the same Gemma editor a Google draft instead raised its score to 76.30, with one meaning error in 48 verses in a paired blind AI reading. [General translation baselines and matched draft comparison](inference/mt_baselines/README.md)

## Full-model training and inference

On a CUDA machine, install the training dependencies and run from the repository root. The training command uses two allocated GPUs and requires a new output directory.

```sh
pip install -e '.[full-sft]'
torchrun --standalone --nproc-per-node=2 scripts/train_full_sft.py --output runs/bible-full
```

Each epoch covers every training verse once, grouped into passages of one to four consecutive verses. Chapter boundaries and omitted editorial notes break passages. Only Spanish tokens and the end-of-text token contribute to the loss. Validation uses fixed one-to-three-verse passages and selects the saved checkpoint with the lowest Spanish token loss. The selected directory in `run.json` contains standalone Hugging Face model and tokenizer files.

```sh
best=$(python -c 'import json; from pathlib import Path; p=Path("runs/bible-full"); print(p/json.loads((p/"run.json").read_text())["best_checkpoint"])')
./translate --checkpoint "$best" --mode bible --lang es --text "He who has ears to hear, let him hear."
python scripts/evaluate_full_sft.py --checkpoint "$best" --output results/tuned
python scripts/evaluate_full_sft.py --checkpoint Qwen/Qwen3-4B-Base --output results/base
python scripts/make_passage_review.py --base results/base/predictions.jsonl \
  --tuned results/tuned/predictions.jsonl --output results/review
```

Supply one English verse per line for a longer passage. The same decoder serves the Python `translate(..., checkpoint=...)` API and the evaluation scripts. Both preserve generated verse boundaries and apply greedy decoding with source-derived limits.

For exact wording in the published Spanish edition, use a verse reference. An optional `--text` verifies that the supplied English matches the reference. This lookup works locally without model weights.

```sh
./translate --mode bible --lang es --reference 'John 14:16–18'
```

To train one verse at a time with adjacent English context, pass `--format marked` to `scripts/train_full_sft.py`. The CLI reads the prompt format from the saved checkpoint. To add two similar English–Spanish examples from the training chapters, pass `--retrieval` to the full-model CLI or to `scripts/evaluate_full_sft.py`. The retrieval index searches only English text.

The full Spanish CLI accepts an optional JSON glossary such as `--glossary configs/hannah_es.json`. It supplies terms appearing in the requested text. With a marked-verse checkpoint it retries a missing, single-word proper name once using the supplied Spanish spelling in the marked source.

The multilingual pilot uses four of the same held-out English chapters, paired by verse number with the online Traditional Chinese and Japanese Recovery Versions. Run the second command for each checkpoint to measure transfer. The CLI also accepts `--lang zh-Hant` or `--lang ja` with a full checkpoint.

```sh
python scripts/evaluate_transfer.py prepare --output data/transfer-eval
python scripts/evaluate_transfer.py evaluate --references data/transfer-eval \
  --checkpoint "$best" --output results/transfer-tuned
```

## What Is Included

- modular data loading for JSON, JSONL, text, and extracted PDF text exports
- Recovery Version Bible scraping into verse-level JSON from the official English and Spanish text-only sites
- Bible verse alignment by verse id
- ministry paragraph alignment by paragraph order
- cleaning and JSONL conversion for instruction-style fine-tuning
- `train_adapter(dataset_path, adapter_name)` with Tinker API hooks and a local mock mode
- `load_model(mode)` with dynamic adapter selection
- `translate(text, mode, target_lang)` with prompt construction and terminology enforcement
- a minimal CLI
- tools to build chapter-level training and evaluation splits from aligned English and Spanish exports

## Historical data preparation and adapter workflow

Scrape raw Recovery Version Bible text into verse JSON:

```bash
python3 scripts/scrape_recovery_version.py \
  --book John \
  --chapters 1-3 \
  --output data/raw/recovery_version_john_en.json
```

Scrape raw Spanish Recovery Version Bible text into verse JSON with matching verse ids:

```bash
python3 scripts/scrape_spanish_recovery_version.py \
  --book John \
  --chapters 1-3 \
  --output data/raw/recovery_version_john_es.json
```

Scrape the whole New Testament:

```bash
python3 scripts/scrape_new_testament.py --output-dir data/raw/nt
```

Scrape the whole Spanish New Testament:

```bash
python3 scripts/scrape_spanish_new_testament.py --output-dir data/raw/nt_es
```

Scrape the whole Old Testament:

```bash
python3 scripts/scrape_old_testament.py --output-dir data/raw/ot
```

Scrape the whole Spanish Old Testament:

```bash
python3 scripts/scrape_spanish_old_testament.py --output-dir data/raw/ot_es
```

Bulk scrapes wait 1.5 seconds between chapter requests and 3 seconds between books. Each book is replaced after all chapters parse successfully. The default reuses structurally complete files. Pass `--no-skip-existing` to refresh from the source. The Spanish OT uses the English index to locate the corresponding Spanish filenames.

Build the full English–Spanish Bible corpus from the four raw directories:

```bash
python3 scripts/prepare_data.py --mode bible --testament all --lang Spanish \
  --raw-root data/raw --output data/processed
```

Use `data/processed/bible_es/train.jsonl` for training and `validation.jsonl` for development. Reserve `test.jsonl` for the final comparison. The [data guide](data/README.md) describes the combined split policy, per-testament build options, and manifest. For a single book or matching subset, omit `--testament` and supply two raw files and an output JSONL filename.

Prepare ministry training data:

```bash
python3 scripts/prepare_data.py \
  --mode ministry \
  --source data/raw/ministry_en.txt \
  --target data/raw/ministry_es.txt \
  --lang Spanish \
  --output data/processed/ministry_es.jsonl
```

Run translation:

```bash
./translate --mode bible --lang es --text "In the beginning was the Word"
./translate --mode ministry --lang es --text "God's economy is to dispense Himself into His chosen people."
```

Trigger adapter training:

```bash
export TINKER_API_KEY=your_key_here
python3 scripts/train_adapter.py --dataset-path data/processed/bible_es/train.jsonl --adapter-name bible_adapter
python3 scripts/train_adapter.py --dataset-path data/processed/ministry_es.jsonl --adapter-name ministry_adapter
```

If `TINKER_API_KEY` is unset, or the `tinker` package is not installed, training runs in local mock mode and writes seed adapter manifests. With a real key, the trainer uses the official Tinker SDK, saves a sampler checkpoint, downloads the checkpoint archive, and extracts the LoRA files into the adapter directory.

You can keep `TINKER_API_KEY` in a local `.env` file at the repo root. The project will load it automatically for local runs.

Install the real training and inference dependencies with:

```bash
pip install -e '.[training,inference]'
```

## Validation

```bash
python3 -m unittest discover -s tests
python3 scripts/validate_mvp.py
# In the inference environment, require the actual Bible checkpoint.
python3 scripts/validate_mvp.py --require-trained bible
```

## Notes

- Spanish is the supervised target language. Traditional Chinese and Japanese are zero-shot evaluation targets.
- The local fallback translator is deterministic so repeated validation runs stay stable.
- The historical Bible adapter uses the Qwen3-4B-Instruct-2507 model specified in `configs/runtime.json`. The CLI reports its backend on stderr. The validation script exercises the original adapter and mock paths.
- Tinker setup uses `TINKER_API_KEY`, not a custom base URL.
- Use the Recovery Version scraper only where you have authorization to download and process the text.
