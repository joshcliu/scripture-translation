# Full-parameter Qwen training with Hebrew or Greek and English

## What changed in the translations

Training with the original text improved Qwen’s Spanish wording on the fresh chapters. Gemma narrowed the advantage. After revision the two pipelines had the same number of consequential errors in the blind reading and a small difference in voice preferences.

| Pipeline on the same 381 verses | Word edits per 100 published words ↓ | chrF++ ↑ | Exact verses | Automatic meaning flags ↓ |
| --- | ---: | ---: | ---: | ---: |
| English-only Qwen draft | 35.98 | 70.79 | 15 | 118 |
| Original + English Qwen draft | 34.50 | 72.12 | 16 | 112 |
| English-only Qwen draft, revised by Gemma | 34.25 | 72.78 | 10 | 56 |
| Original + English Qwen draft, revised by Gemma | 33.88 | 73.29 | 10 | 60 |

Adding the original saved 1.48 word edits per 100 in the draft (95% paired chapter-bootstrap interval 0.51–2.59 fewer). After Gemma the saving was 0.38 (0.02–0.78 fewer). The direction was the same in both testaments. The two pipelines produced identical drafts in 107 of 381 verses and identical final Spanish in 193. Both editors saw the aligned original. All 1,524 system outputs finished within their generation budgets. The reference-aware judge flagged four more verses in the revised original-trained condition. The paired difference was 1.05 percentage points, with a 95% interval from −1.02 to +3.11. Its earlier calibration missed some real errors, so these counts describe flags rather than verified mistakes. [All automatic results and paired intervals](scores.json)

| Gemma-revised Spanish | Hebrew chapters (191 verses) | Greek chapters (190 verses) |
| --- | ---: | ---: |
| English-only draft, word edits per 100 | 32.52 | 36.05 |
| Original + English draft, word edits per 100 | 32.39 | 35.43 |
| English-only draft, chrF++ | 74.76 | 70.71 |
| Original + English draft, chrF++ | 75.10 | 71.40 |

### Meaning and feel in the blind reading

| Reading outcome | 24 Hebrew verses | 24 Greek verses | All 48 |
| --- | ---: | ---: | ---: |
| Consequential error in English-only pipeline | 2 | 2 | 4 |
| Consequential error in original-trained pipeline | 1 | 3 | 4 |
| Original-trained voice preferred when both faithful | 7 | 4 | 11 |
| English-only voice preferred when both faithful | 4 | 5 | 9 |
| Equally faithful and tied for voice | 11 | 12 | 23 |
| Ineligible for voice because at least one reading changed meaning | 2 | 3 | 5 |

Three errors were shared and each pipeline made one unique error. The observed difference in consequential errors was zero percentage points (95% paired chapter-bootstrap interval −6.25 to +6.25). Of the 43 pairs eligible for voice comparison, 21 were identical and two different renderings tied. The net preference for the original-trained system was two verses. Relative to all 48 verses, the 95% interval for that net preference spanned −12.50 to +20.83 percentage points. This sample does not establish a winner on meaning or voice. Anonymized passages (local `blind-ballot.json`) · Assessments recorded before unmasking (local `blind-assessment.json`) · Decoded outcomes (local `reading-scores.json`)

* **Psalm 55:2** had a difference in meaning. The revised original-trained pipeline used *me inquieto*, preserving the speaker’s restlessness as he laments. The revised English-only pipeline used *me desvanezco*, suggesting he fades or faints. Each initial draft had also struggled with this verb.
* **Philippians 1:10** went the other way. The revised English-only draft expressed testing and approving. The revised original-trained draft kept *probando* and lost approval as the purpose of the testing. The edition explicitly expresses both.
* **Matthew 16:22** had two faithful versions of Peter’s protest. The reading preferred the English-only pipeline’s *te sucederá* to the original-trained pipeline’s *pasará esto a Ti*. In **Proverbs 4:11**, the original-trained pipeline’s parallel *de la sabiduría* and *de la rectitud* received the voice preference.
* **Proverbs 4:13** exposed an editorial regression. Both Qwen drafts addressed one listener in the opening command. Gemma introduced the plural *Asid* in both, followed by singular commands. The other shared issues were the direction of the brothers’ advance visit in 2 Corinthians 9:5 and the loss of the explicit act of prayer in Philippians 1:9. The latter still permits a prayer reading in context, making it a judgment about lost specificity. Removing that shared judgment would leave the difference between systems unchanged. English-only drafts (local `draft-english.json`) · Original-trained drafts (local `draft-original.json`) · All Gemma revisions (local `revisions.json`)

For drafting that should track the published Spanish closely, the original-trained checkpoint is the stronger choice in this comparison. For edited scripture, both pipelines still need review of consequential distinctions. These findings come from one training seed, 16 chapters of moderate length and one blinded AI reader. Independent bilingual reviewers could reasonably differ on cadence and on the marginal omissions.

## Checkpoints on sketch5

Both runs updated all 4,022,468,096 base-model parameters for 1,475 optimizer steps on two RTX 6000 Ada GPUs apiece. Each saw exactly 967,655 Spanish target tokens including end-of-text. Total input tokens were 3.57 million for English and 7.31 million with the original. Both runs selected the final checkpoint. [English training record](english-run.json) · [Original-language training record](original-run.json) · [Batch and token audit](batch-audit.json)

| Inputs | Validation loss before training | Half epoch | Full epoch | Checkpoint under the sketch5 project root |
| --- | ---: | ---: | ---: | --- |
| English | 0.9462 | 0.5515 | 0.4984 | `runs/aligned-02-english/step-1475` |
| English and Hebrew or Greek | 0.9028 | 0.5352 | 0.4795 | `runs/aligned-02-original/step-1475` |

## Design

Two models start from the same pinned Qwen3-4B-Base. Each uses one epoch of full-parameter supervised fine-tuning on the same 24,496 Spanish Recovery Version targets. For each English verse Qwen sees the preceding and following English verses when available. One model also receives the corresponding Hebrew or Greek verse. Only the target Spanish tokens and the end-of-text token contribute to training loss. The English control uses batches computed from the longer original-language inputs, giving both models the same order of verses, optimizer updates and learning-rate schedule. Each checkpoint is selected by Spanish validation token loss on 2,745 other verses. [Predeclared protocol](protocol.json) · [Exact splits and sources](manifest.json)

All 381 test verses belong to 16 complete chapters, with 191 Hebrew and 190 Greek verses. The older Spanish checkpoint had trained on these chapters. We therefore rebuilt the English-only control from pretrained weights. Both new checkpoints exclude these chapters, and their training and validation splits also exclude identical normalized English text and identical original text from the holdout. We sampled two chapters each from the Pentateuch, history, poetry and wisdom, prophets, Gospels, Acts, Pauline letters, and the remaining New Testament books. Eligible chapters had 12–35 consecutively numbered verses with complete source coverage. The base models' pretraining exposure to public scripture is unknown.

During generation both drafters receive the same two examples of published English and Spanish from the new training split. We checked all 762 example slots. None supplies the target's published Spanish verbatim. Each Gemma editor call uses the same Gemma 4 31B IT Q8_0 weights, original verse, neighboring English context, examples, prompt, greedy decoding and seed. The only difference between editorial conditions is the Qwen draft. Identical full prompts are generated once. The published target Spanish is used in scoring and close reading. Held-out passages and retrieved examples (local `panel.json`)

The close reading covers a prespecified contiguous three-verse passage in each chapter. The reader sees the original, English and published Spanish, with the candidate order shuffled by passage. Each consequential error needs a specific explanation. Voice preferences are recorded only when both candidates preserve the meaning, with ties allowed. This is a single AI reading. The reference-aware judge's flags are secondary because its prior calibration caught nine of twelve archived meaning errors. Intervals resample complete chapters within each testament. [Earlier evaluator calibration](../source_revision/calibration-scores.json)

## Original texts and alignment

The Hebrew source is the Westminster Leningrad Codex in the Open Scriptures Hebrew Bible. We use the written words, remove morpheme boundaries and exclude annotations and alternative readings. We resolve English references to native Hebrew IDs through the English-to-BHS mapping and independently compare the result with the Hebrew source's verse map. We exclude partial or inconsistent mappings, mixed or Aramaic passages, and unshifted first verses of Psalms that can include unnumbered superscriptions. Native Hebrew IDs are unique across retained Recovery verses. Nehemiah 7:68 was excluded because its same-numbered Hebrew verse maps to English 7:69. The Greek source is BibleNLP's pinned Tischendorf export. We exclude missing and marked-up Greek input and three chapters with differing final-verse divisions. These witnesses sometimes differ from the editorial text chosen for the Recovery Version. The mapping checks validate numbering and do not resolve manuscript variants. [English versification file](https://github.com/BibleNLP/ebible/blob/2bde52b4c2cfd7056cf4ed07c48969647df79744/metadata/eng.vrs) · [OSHB native verse map](https://github.com/openscriptures/morphhb/blob/db6c5c9b46b8f39346f10915ddb1a70dcd429901/wlc/VerseMap.xml) · [Greek text](https://github.com/BibleNLP/ebible/blob/2bde52b4c2cfd7056cf4ed07c48969647df79744/corpus/grc-grc_tisch.txt)

Original work of the Open Scriptures Hebrew Bible available at [Open Scriptures Hebrew Bible](https://github.com/openscriptures/morphhb). Hebrew text extraction and formatting are described above. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Pinned source and license](https://github.com/openscriptures/morphhb/blob/db6c5c9b46b8f39346f10915ddb1a70dcd429901/LICENSE.md)

## Reproduction on sketch5

Run from the project root in its existing GPU environment. The frozen data are in `results/aligned-sft-data`. To rebuild them, check out the pinned OSHB revision, download the BibleNLP files `metadata/vref.txt`, `metadata/eng.vrs` and `corpus/grc-grc_tisch.txt` at the revision in the manifest, and put them in a directory named by `--source-files` as `scripture-lsm-vref.txt`, `scripture-lsm-eng.vrs` and `scripture-lsm-greek.txt`. The builder verifies content hashes.

```sh
.venv/bin/python scripts/prepare_aligned_sft.py --wlc /path/to/morphhb/wlc \
  --source-files /path/to/pinned-inputs --output results/aligned-sft-data
export HF_HOME="$PWD/hf-cache"
export HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=0,1 .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=2 \
  scripts/train_full_sft.py --data results/aligned-sft-data --epochs 1 --format marked-original --output runs/aligned-replay-original
CUDA_VISIBLE_DEVICES=2,3 .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=2 \
  scripts/train_full_sft.py --data results/aligned-sft-data --epochs 1 --format marked --match-original-batches --output runs/aligned-replay-english
```

For the comparison, use a fresh output directory. Using one shard below is sufficient. The recorded run distributes the same prompts across four GPUs using `--shards 4` and shard IDs 0–3.

```sh
out=results/aligned-replay
runner=scripts/compare_aligned_sft.py
.venv/bin/python "$runner" prepare --out "$out"
for arm in english original; do
  .venv/bin/python "$runner" draft --out "$out" --arm "$arm" --run "runs/aligned-replay-$arm"
done
for stage in revise judge; do
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$runner" "$stage" --out "$out" --shards 1 --shard 0
  .venv/bin/python "$runner" "$stage" --out "$out" --shards 1
done
.venv/bin/python "$runner" ballot --out "$out"
.venv/bin/python "$runner" score --out "$out"
```

Read `blind-ballot.json` before opening its key. Save per-verse errors and a voice preference in `blind-assessment.json`, then run `.venv/bin/python scripts/compare_aligned_sft.py reading --out "$out"`. The regular translation CLI accepts `--hebrew` or `--greek` with one source verse per English line for the new checkpoint. Pass `--retrieval --retrieval-data results/aligned-sft-data` to reproduce the study's retrieval index.
