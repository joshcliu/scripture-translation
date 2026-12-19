# Qwen continued-pretraining pilot

The general-text arm completed five million training targets on sketch5. The reloaded checkpoint improved held-out Europarl loss from 2.084 to 1.864. Given an English sentence, its loss on the corresponding Spanish fell from 1.229 to 0.746. The [open transfer study](../open_transfer/README.md) tested free translation on public-domain scripture before supervised fine-tuning.

| Held-out Europarl task | Targets | Base Qwen NLL | General-pretrained Qwen NLL | Base perplexity | General-pretrained perplexity |
| --- | ---: | ---: | ---: | ---: | ---: |
| All tokens across both corpus modes | 50,000 | 2.084 | 1.864 | 8.04 | 6.45 |
| Spanish words after the paired English sentence, tokenized with Qwen (329 complete pairs) | 14,087 | 1.229 | 0.746 | 3.42 | 2.11 |

The training pool comprised 58,555 Spanish-only records and 34,263 bilingual records. Qwen updated all 4,022,468,096 parameters on two RTX 6000 Ada GPUs. The training loop, validation and checkpoint save took 44.9 minutes. The Spanish-continuation test supplies the preceding correct Spanish tokens while predicting each next token. It measures the probability assigned to the published continuation. The study's translation and voice outcomes require free generation on the scripture holdout.

The checkpoint was saved under `runs/cpt-pilot-01-general/final` on Sketch5. [Training record](general-run.json) · [Training curve](general-metrics.jsonl) · [Independent checkpoint reload and scores](general-evaluation.json)

The original plan compared base Qwen, general pretraining and Life-study pretraining before matched full-parameter fine-tuning. It reserved 1,736 verses across 75 chapters, including a fixed 53-verse reading panel. The three-way comparison was never run. [Frozen recipe and data hashes](protocol.json) · [Benchmark eligibility](../../benchmarks/spanish_v1/README.md#training-and-confirmation)

## General control

The control corpus is Europarl v7, aligned English and Spanish parliamentary proceedings. It gives a reproducible comparison with nonreligious writing in a single register. We sampled across the release with a fixed seed, removed duplicate sentences after case, punctuation and whitespace normalization on either side, and assigned each retained pair to exactly one split and mode. Each mode contributes 2.5 million predicted tokens, including sentence separators. One mode uses Spanish alone and the other keeps each English sentence with its Spanish counterpart. Both modes are packed into 1,000-target blocks, with a one-token causal prefix. The tensor arrays and training checkpoint live on sketch5. [Philipp Koehn's Europarl release](https://www.statmt.org/europarl/) · [Training and validation corpus counts](general-corpus.json)

## Spanish and bilingual ministry material

The ministry arm was paused. Obtain written permission covering the intended use before collecting or processing LSM material for this work. The general control used Europarl alone for training and validation. [LSM’s English policy](https://www.lsm.org/copyright-policy.html) · [Política en español](https://www.lsm.org/es/copyright-policy.html)

For an approved export, the useful identifiers are the biblical book, Life-study message number, edition, language, ordered paragraph or section locator, and scripture references discussed. Record the scope of approved use and source IDs with the corpus. Preserve the Spanish paragraph order, align corresponding English and Spanish spans within their message, and document one-to-many alignments. Audit embedded quotations and cited passages in both languages against held chapters before measuring the available Spanish-only and bilingual tokens. [Planned token budget and evaluation](protocol.json)

## Reproducing the general control on sketch5

Use a checkout with the Qwen3-4B-Base revision in the project Hugging Face cache. The corpus builder checks the upstream archive SHA-256 and materializes packed NumPy arrays. The training script verifies their checksums and completes 625 optimizer updates with 8,000 predicted tokens per update. Use fresh corpus and run directories when rebuilding.

```sh
export HF_HOME="$PWD/hf-cache"
export HF_HUB_OFFLINE=1
PILOT=results/cpt-pilot-01
mkdir -p "$PILOT"
curl --fail --location https://www.statmt.org/europarl/v7/es-en.tgz --output "$PILOT/es-en.tgz"
.venv/bin/python scripts/prepare_general_pretraining.py "$PILOT/es-en.tgz" "$PILOT/general-data"
CUDA_VISIBLE_DEVICES=0,1 .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=2 \
    scripts/train_cpt_pilot.py --data "$PILOT/general-data" --output runs/cpt-pilot-01-general
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/evaluate_cpt_control.py \
    --data "$PILOT/general-data" --run runs/cpt-pilot-01-general --output "$PILOT/general-reload.json"
```

The reload test first measures loss on every held-out token. It also reconstructs the complete aligned validation pairs and scores the Spanish sentence conditional on its English counterpart, excluding separator tokens and a potentially truncated final pair. The losses use natural logarithms. These measurements describe general parliamentary text.
