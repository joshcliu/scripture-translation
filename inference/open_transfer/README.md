# Does general pretraining help scripture translation?

**Paused in December 2026.** The comparison before supervised fine-tuning (SFT) is complete. The matched comparison after SFT was still unverified when the project paused. Check the existing run outputs before scheduling more training.

## Verified results before SFT

Both systems translated the same 128 English verses from 32 chapters with the same two bilingual examples, greedy decoding and no editor. The [frozen panel](panel/panel.json) covers eight biblical sections. The source is the [World English Bible](https://ebible.org/engwebp/copyright.htm) and the reference is [Reina-Valera 1909](https://ebible.org/spaRV1909/copyright.htm). The results describe this historical Spanish edition and do not measure Recovery Version voice.

| Qwen3-4B starting point | Balanced chrF++ | Corpus chrF++ | Meaning errors in 32 readings | Source changes preserved out of 16 |
| --- | ---: | ---: | ---: | ---: |
| Base | 47.19 | 47.85 | 19 | 12 |
| After [5M Europarl tokens](../pretraining_pilot/README.md) | 43.06 | 43.63 | 16 | 14 |

General pretraining reduced balanced chrF++ by 4.12 points (paired chapter 95% interval −5.84 to −2.43). It won six chapters and lost 26 on wording overlap. A single blinded AI reading found five meaning errors resolved and two introduced. The interval for the change in errors per 100 verses spans −25 to +6.25. Among the 11 pairs judged faithful on both sides, the reader preferred the base model’s voice seven times. These small samples leave the effects on meaning and voice uncertain. [Scores](before/scores.json) · [Reading](before/ratings.jsonl) · [Source contrasts](contrast-review.json) · [Protocol](protocol.json)

## Verify without a GPU

From the repository root with the benchmark dependencies installed, check the saved input and prediction hashes, recalculate the scores and compare them with the archive.

```sh
python -m unittest discover -s tests -p 'test_open_transfer.py' -v
```

To rebuild the [training and validation splits](corpus.json), use the [pinned BibleNLP revision](https://github.com/BibleNLP/ebible/tree/2bde52b4c2cfd7056cf4ed07c48969647df79744). Put `metadata/vref.txt`, `corpus/eng-engwebp.txt` and `corpus/spa-spaRV1909.txt` into a local source directory as `vref.txt`, `web.txt` and `rv1909.txt`, respectively. The builder verifies the source files and uses the frozen chapter exclusions. Choose a new output directory.

```sh
python scripts/prepare_open_transfer.py results/open-sources results/open-rebuild
```

The expected splits contain 20,480 training and 1,934 validation verses. Compare both SHA-256 values with `corpus.json` before using the output.

## Where to resume

1. The [base SFT run](base-training.json) finished 294 updates. Validation loss fell from 1.4925 to 0.8542, and step 294 was selected. The [checkpoint hashes](base-checkpoint.json) identify the saved files. Weights are external to this archive.
2. On Sketch5, check the existing project directory `results/open-transfer-01/` for `queue.log`, `general-train.log`, `base-sft.jsonl`, `general-sft.jsonl` and their matching `.run.json` files. Verify the Europarl-initialized run’s final `run.json`, validation curve and selected checkpoint. Missing local files alone do not establish that training failed.
3. With complete results, copy the verified run record as `general-training.json` and the paired predictions and sidecars into this directory. Check the data hashes, batch order, prompt hashes and selected checkpoints against the frozen protocol. Review the 16 source contrasts for both tuned models in `contrast-review.json`.
4. From the project root, use `python scripts/score_open_transfer.py after` to prepare the second blind ballot. Complete `after/ratings.jsonl` from its template before opening the key. Then use `python scripts/score_open_transfer.py score` for the matched comparison. Keep the saved pre-SFT reading unchanged.
