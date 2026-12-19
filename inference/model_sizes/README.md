# Model size and Spanish Recovery Version translation

## Full Spanish test

The test contains 2,225 Old Testament verses and 818 New Testament verses from 119 held-out chapters. chrF++ measures overlap with the published Spanish in character and word sequences on a 0–100 scale. A verbatim verse also matches spelling, case and punctuation.

| System | chrF++ | OT chrF++ | NT chrF++ | Verbatim verses / 3,043 |
| --- | ---: | ---: | ---: | ---: |
| Existing scripture-tuned Qwen3-4B | **72.39** | **73.23** | 69.77 | **79** |
| Gemma 4 31B, off the shelf | 71.82 | 72.47 | **69.79** | 66 |
| Index 2B, scripture SFT pilot | 68.97 | 69.75 | 66.51 | 38 |
| Tencent Hy-MT2 7B, off the shelf | 67.33 | 67.90 | 65.54 | 46 |
| Gemma 4 31B, scripture SFT pilot | 6.66 | 6.76 | 6.34 | 0 |

All five returned the expected number of verse lines in all 1,049 test passages. Off-the-shelf Gemma's full-test chrF++ was 0.57 points below the existing 4B, with a chapter-paired 95% interval of −0.99 to −0.19. It retained 1,108 of the 1,109 audited published names and all 675 audited negative markers. Qwen retained 1,105 and 673 respectively. These counts track individual markers within eligible verses. [Gemma test scores](test/gemma-31b/scores.json) · [Paired comparisons](comparison.json)

The exact matches overlap on 27 verses. Off-the-shelf Gemma alone reproduced 39 additional verses, and the existing Qwen alone reproduced 52. Qwen translations (local `../robustness/selected-test/predictions.jsonl`) · Gemma translations (local `test/gemma-31b/predictions.jsonl`)

Five test distinctions were selected before inspecting the finalists' outputs. In John 14:17 Gemma retained the movement from *con vosotros* to *en vosotros* but rendered the title as *Espíritu de la realidad*. The tuned 4B used the edition's *Espíritu de realidad*. The 7B substituted *Espíritu de verdad*. In Psalm 31:16 the tuned 4B reproduced *benevolencia amorosa*, whereas both off-the-shelf finalists used *misericordia*. All three retained the two negatives in Deuteronomy 1:29 and identified Ana and Jehová in 1 Samuel 1:5. In John 8:51 Gemma kept both the repeated affirmation and the categorical *jamás*. The 7B changed seeing death to tasting death. [Selected criteria](models.json) · Full Gemma translations (local `test/gemma-31b/predictions.jsonl`)

## Screening results

| Model | chrF++ | Verbatim verses / 229 | Correct passage line counts / 80 |
| --- | ---: | ---: | ---: |
| Existing scripture-tuned Qwen3-4B | 71.08 | 8 | 80 |
| Index-Translate 2B | 59.36 | 0 | 20 |
| Qwen3.5 4B | 65.35 | 2 | 72 |
| Tencent Hy-MT2 7B | 66.31 | 4 | 79 |
| Index-Translate 35B-A3B preview | 70.33 | 2 | 78 |
| Gemma 4 31B | 70.78 | 4 | 80 |

Within the Index family the 35B model gained 10.97 chrF++ over the 2B model. The paired 95% interval was +9.83 to +12.32 across the 52 represented chapters. Gemma was 0.30 points behind the existing 4B at this stage, with an interval of −1.57 to +0.93. Each interval uses 1,500 paired chapter resamples.

The 2B Index model sometimes translated neighboring English text as well. A follow-up gave both Index models a shorter instruction and just the target verse, retaining the same two training examples. Both now returned one line for all 229 verses. The 2B rose from 59.36 to 63.62 chrF++, while the 35B moved from 70.33 to 70.45. This follow-up was motivated by the observed formatting errors and excluded from the original winner selection. [2B prompt comparison](validation/index-2b-single/scores.json) · [35B prompt comparison](validation/index-35b-single/scores.json)

In the additional reading set, both large models retained the plural address in Genesis 3:4, the distinction between gleaning and reaping in Ruth 2:8, and the possessive pairing in John 20:17. Both kept the fourfold repetition in 1 Corinthians 13:7. Index 35B correctly named Ana in 1 Samuel 2:1 but also continued into the next verse. Gemma retained the name and stopped after the requested verse. The existing model had missed Ana, the plural, and the first possessive. These readings were checked against the English and published Spanish by the assistant. Gemma drafts (local `validation/gemma-31b/reading.json`) · Index 35B drafts (local `validation/index-35b/reading.json`) · Earlier blinded reading (local `../robustness/comparison/reading.md`)

## Fine-tuning the compact specialist

The Index checkpoint exposes 1,881,825,088 trainable text parameters. After 321 optimizer updates its held-out Spanish token loss fell from 1.583 to 0.707. Using the same native BF16 decoder and marked prompts before and after SFT, validation chrF++ rose from 56.21 to 68.27. The audited published names increased from 49/63 to 60/63 and negative markers from 33/40 to 40/40. Verbatim matches on this small sample fell from two to one. In 1 Corinthians 13:7 the original native draft translated the previous verse. The tuned draft translated the requested verse and retained all four actions. [Training record](compact-sft-run.json) · [Corpus manifest](pilot-manifest.json) · Before (local `validation/index-2b-native/reading.json`) · After (local `validation/index-2b-sft/reading.json`)

On all 3,043 test verses the tuned 2B reached 68.97 chrF++, versus 67.33 for off-the-shelf Hy-MT2 7B. The 7B reproduced 46 verses exactly and the tuned 2B reproduced 38. Both returned the expected verse count in all 1,049 passages. The compact SFT checkpoint on sketch5 is `runs/model-scale-01/compact-sft/step-321`. [Compact SFT test scores](test/index-2b-sft/scores.json) · [7B test scores](test/hy-7b/scores.json)

## What happened when we fine-tuned the 31B

All 30,697,345,280 text parameters participated in each of 64 updates on 256 training verses. On 64 separate validation verses, the average loss for predicting the next Spanish token given the published preceding words fell from 1.593 to 1.258. When the model had to generate its own preceding words, its translations deteriorated.

| Same 232 held-out verses, native BF16 | chrF++ | Verbatim verses | Passages hitting the 256-token limit / 80 |
| --- | ---: | ---: | ---: |
| Gemma before training | 71.76 | 4 | 0 |
| Gemma after training | 4.90 | 0 | 79 |

The paired chrF++ change was −66.86 points. The 95% interval, resampling the 54 represented chapters, was −68.81 to −64.87. The existing tuned Qwen3-4B scored 71.57 on those same verses. [Paired comparisons](comparison.json)

The 31B pilot used about 1% of the 25,272 training verses used for Qwen3-4B and a different optimizer. Its result measures the effect of this particular training recipe. An equal-data comparison between the two model sizes remains open.

After training, 208 of 232 answers began with *Sísara*. Before training, none did. In Isaiah 26:16 the original model retained the whispered prayer and its cause. In John 14:24 it retained the negatives, the plural words and singular word, and attribution to the Father. In 1 Corinthians 2:10 it retained both references to the Spirit and the depths of God. The trained checkpoint lost each distinction. [Paired training record](large-sft/run.json) · Before (local `large-sft/before.jsonl`) · After (local `large-sft/after.jsonl`)

Reloading the saved checkpoint reproduced its sampled weight fingerprint across two GPUs. Each of those three passages still broke down when decoded individually without padding. Turning the attention cache off produced identical first 16 generated tokens to turning it on. For John 14:24 the trained model assigned about 24% to the initial token *S* and 19% to the published *El*. Greedy decoding followed *S* into *Sísara*. This narrows the observed failure to the trained model's token choices in these cases. Checkpoint verification (local `large-sft/cli-verification.json`) · Cache and first-token checks (local `large-sft/decoding-check.json`)

The lower validation loss triggered the prespecified confirmation test. With the deployed decoder the saved checkpoint scored 6.66 chrF++ and reproduced zero of 3,043 verses verbatim. At least one verse hit its generation limit in 1,048 of 1,049 passages. This full test used native BF16 weights and source-length-dependent limits. Off-the-shelf Gemma reached its 256-token limit in one passage using Q8 weights. The 232-verse before-and-after test above held precision and decoding fixed. [Complete test scores](test/gemma-31b-sft/scores.json) · Test predictions (local `test/gemma-31b-sft/predictions.jsonl`) · [Batch sizes](large-sft/confirmation-batches.json)

## How the comparison works

All five challengers translate one marked English verse at a time. Each sees the same neighboring English verses and the same two bilingual examples as the existing full-SFT Qwen3-4B model. The retriever searches training English and excludes exact normalized matches. The benchmark verifies every reference, source and retrieved ID against the saved baseline. The candidates use their native chat templates, greedy decoding, disabled thinking and a 256-token generation limit. The existing model uses the repository's greedy full-SFT decoder. It had already trained on 25,272 English–Spanish Recovery Version verses.

The screening sample contains 40 randomly selected Old Testament passages and 40 New Testament passages from validation, totaling 229 verses. Ten further validation verses probe distinctions in voice and meaning. They are excluded from the screening scores. The prespecified rule selects the highest chrF++ in each size tier and breaks ties by verbatim verse count. Each winner then translates the same 3,043 verses in 119 previously held-out test chapters. Those test chapters were also used in the earlier project experiments. The training history of the public models may include online scripture.

The 2B and 35B Index models are translation specialists from one family. The 35B model uses about 3B parameters per token. Gemma 4 has 31B dense parameters. The compact group also includes a 4B general model and a 7B translation specialist. The five checkpoints use Q8_0 weights, one RTX 6000 Ada GPU each, and llama.cpp build 12973. Size, architecture, pretraining and instruction tuning vary across models. [Model revisions, checksums and selection rule](models.json) · [Index 2B model card](https://huggingface.co/IndexTeam/Index-Translate-2B) · [Index 35B preview model card](https://huggingface.co/IndexTeam/Index-Translate-35B-A3B-preview) · [Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B) · [Hy-MT2-7B model card](https://huggingface.co/tencent/Hy-MT2-7B) · [Gemma 4 31B model card](https://huggingface.co/google/gemma-4-31B-it)

## Reproduction on sketch5

Run from the project root. The pinned GGUF files and CUDA runtime are in `runs/model-scale-01`. Use a free GPU and a fresh output directory. This example reproduces the 7B screening run. Use `--split test` to evaluate every test verse.

```sh
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/benchmark_model_sizes.py \
  --server runs/model-scale-01/runtime/launch-server \
  --weights runs/model-scale-01/weights/hy-7b/HY-MT2-7B-Q8_0.gguf \
  --split validation --output results/replay-hy-7b
```

The native environments on sketch5 both use PyTorch 2.4.0 and Accelerate 1.12.0. The 2B experiment uses Transformers 5.3.0 in `runs/model-scale-01/train-compat`. The 31B experiment uses Transformers 5.5.4 in `runs/model-scale-01/gemma-env`. The native revisions are recorded in the [model manifest](models.json).

The compact SFT pilot samples contiguous verses from 81 training chapters and 12 validation chapters. It uses 2,048 training verses and 256 validation verses, one full-parameter epoch, a fixed seed of 34035 for sampling, and the original marked-verse SFT training recipe. The training objective covers 71,209 Spanish tokens including end-of-text tokens. The native before-and-after comparison uses BF16 weights, the same raw marked prompts, the same training examples at inference and the same decoder. This controls for the chat-template and decoder differences in the Q8 screening arm.

```sh
python scripts/prepare_sft_pilot.py --output runs/replay-pilot
runs/model-scale-01/train-compat/bin/python -m torch.distributed.run --standalone --nproc-per-node=1 scripts/train_full_sft.py \
  --model /path/to/Index-Translate-2B --data runs/replay-pilot --epochs 1 \
  --format marked --tokens-per-gpu 1280 --output runs/replay-compact-sft
```

The dense Gemma pilot samples 256 verses from that training subset and 64 from its validation subset. It uses 64 batches of four with a fixed Adafactor learning rate of 0.00002. Each example uses the native chat template, the marked verse with its English context, and two other training examples. The supervised loss covers the Spanish answer and its turn terminator. The paired generation test uses 40 Old Testament and 40 New Testament passages selected before fine-tuning, totaling 232 verses. Both generation runs use BF16 precision, the same native decoder, prompt format and generation limit.

The 31B text backbone spans two GPUs. The optimizer updates a parameter when its complete gradient is available during backpropagation and then frees that gradient. The tied vocabulary matrix uses a CPU copy for its optimizer update. A verification on a small network reproduced ordinary Adafactor updates exactly. A second check on a small Gemma model reproduced its built-in supervised loss. [PyTorch optimizer-in-backward technique](https://docs.pytorch.org/tutorials/intermediate/optimizer_step_in_backward_tutorial.html)

To reproduce the 31B run, retrieve the native multimodal release at the pinned revision. Training reads its text backbone and saves a standalone text checkpoint. Allow approximately 125 GB on disk if keeping the source and the fine-tuned weights together.

```sh
hf download google/gemma-4-31B-it --revision 842da3794eaa0b77d5f08bae87a17459d91ff475 \
  --local-dir runs/replay-gemma-source
CUDA_VISIBLE_DEVICES=0,1 runs/model-scale-01/gemma-env/bin/python scripts/train_large_sft_pilot.py \
  --model runs/replay-gemma-source --pilot runs/replay-pilot \
  --output runs/replay-gemma-sft --results results/replay-models/large-sft
```

The saved pilot checkpoint is `runs/model-scale-01/gemma-31b-sft` on sketch5. To inspect its output directly, use the same CLI that serves the selected Qwen checkpoint, with the Gemma environment and two GPUs.

```sh
CUDA_VISIBLE_DEVICES=0,1 runs/model-scale-01/gemma-env/bin/python -m project.cli \
  --mode bible --lang es --retrieval --checkpoint runs/model-scale-01/gemma-31b-sft \
  --text "He who has ears to hear, let him hear."
```
