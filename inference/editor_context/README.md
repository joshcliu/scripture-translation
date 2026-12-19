# Gemma’s use of examples, footnotes and Life-study messages

Twelve training examples improved the Spanish editor's reference match over two on 381 verses. In a separate 24-verse comparison, providing an English Life-study excerpt clarified one ambiguous instruction. A Recovery Version footnote helped on a specific Spanish wording choice. Adding commentary to every draft produced little improvement in the blind assessment of voice.

## Results on the 16 chapters

| Examples | Corpus chrF++ ↑ | Word edits per 100 published words ↓ | Exact verses | Verses with a meaning error in the 48-verse reading |
|---|---:|---:|---:|---:|
| 2 | 73.19 | 33.99 | 11/381 | 3/48 |
| 12 | 73.74 | 33.25 | 17/381 | 3/48 |

The increase of 0.55 chrF++ has a 95% paired chapter-bootstrap interval of +0.14 to +0.96. The edit-rate difference is −0.74 per 100 words, interval −1.34 to −0.18. Each resample draws eight chapters per testament. Both testaments improved on chrF++, with a larger change for Hebrew-source verses (+0.86) than Greek-source verses (+0.23). The two-example rerun differed from the earlier two-example run on 23 verses. Both rows here use the same server context and batching configuration. [Scores](scores.json) · Full outputs (local `examples-outputs.json`)

A single AI reader assessed 48 verses with condition labels hidden. The same three verses had a consequential issue under both conditions. Among the other 45, twelve examples gave the preferred voice on 14, two examples on six, and 25 tied. For instance, in Matthew 16:22 the twelve-example rendering used a natural Spanish construction for Peter's protest, *te sucederá esto*. In Proverbs 4:13 both retained a plural command followed by singular commands to the same learner. Anonymous ballot (local `ballot.json`) · Judgments (local `blind-reading.json`) · [Paired reading totals](reading-scores.json)

## Results on the 24 matched commentary verses

All rows below used twelve examples. A voice win or loss compares that row with the same draft revised without commentary. Voice ties include identical translations. A pair enters the voice tally when both renderings preserve meaning.

| Additional evidence | chrF++ | Changed verses | Meaning errors | Voice wins / losses / ties |
|---|---:|---:|---:|---:|
| None | 75.62 | 0 | 2 | — |
| English footnote excerpt | 75.02 | 6 | 2 | 1 / 3 / 18 |
| English Life-study excerpt | 75.31 | 4 | 1 | 1 / 1 / 20 |
| Both English excerpts | 75.34 | 4 | 1 | 1 / 2 / 19 |
| Footnote summary | 75.38 | 3 | 2 | 1 / 0 / 21 |
| Life-study summary | 75.74 | 5 | 1 | 1 / 2 / 19 |
| Both summaries | 75.61 | 6 | 2 | 1 / 1 / 20 |
| Unrelated summaries from another book | 75.75 | 7 | 2 | 1 / 0 / 21 |

In **Joshua 1:8**, only the Life-study excerpt and the two excerpts together replaced *para que guardes de hacer* with *para que seas cuidadoso de hacer*. The former leaves room to read the charge as guarding against doing something. The latter clearly calls for carrying out the law. In **Matthew 16:19**, every editor condition preserved the prior action in heaven. Most nevertheless used plural verbs addressing several people after Jesus addresses Peter individually. Only the Life-study summary gave singular verbs in both clauses. That change survived the blind reading, although the summary itself spoke about the timing, so we cannot attribute the grammatical repair to a specific explanation in the commentary. English excerpt outputs (local `extracts-outputs.json`) · Summary outputs (local `evidence-outputs.json`)

## Recognizing an interpretation and applying it to Spanish

Each diagnostic used both answer orders. A verse earned credit only if Gemma chose the intended reading both times. The English questions used the short summaries. The Spanish wording choices used the original English excerpts. Neither diagnostic supplied the Qwen draft or bilingual training examples.

| Evidence | English interpretation, out of 24 | Spanish wording choice, out of 12 |
|---|---:|---:|
| None | 23 | 10 |
| Footnote | 23 | 11 |
| Life-study | 23 | 10 |
| Both | 24 | 11 |
| Unrelated | 23 | 9 |

In **Philippians 1:19**, unaided Gemma consistently picked release from custody when offered that reading against Paul's salvation. With the footnote it selected salvation in both orders. All the open-ended translations of that verse already preserved salvation. In **Joshua 1:17**, even the combined sources did not reliably distinguish the people's blessing of Joshua from a condition on their obedience. The English task was already near its ceiling. These are small, author-keyed tests of using supplied evidence. Demonstrating durable learning would require training and evaluating on separate passages without the relevant material in the prompt. Spanish choices (local `spanish-options.json`) · Wording decisions (local `spanish-outputs.json`) · Interpretation decisions (local `probes-outputs.json`)

For the next comparison, twelve examples are a reasonable editorial baseline. The most promising use of more LSM writing is to retrieve the passage that resolves a named ambiguity, ask for a choice between two plausible Spanish renderings, and check what else that edit changed in the verse. The sequence of actions in Matthew 16:19 and the number of people addressed there have to be checked separately. An evaluation set of natural, disputed alternatives reviewed by bilingual readers would provide more discrimination than the current English questions.

## What went into the editor

The draft for every condition came from the same full-SFT Qwen3-4B checkpoint trained on English and aligned Hebrew or Greek. Gemma 4 31B IT Q8 received the draft, the original verse, adjacent English verses, and either two or twelve published English–Spanish examples retrieved by English BM25. The first two examples were identical in both conditions. All 4,572 example slots in the twelve-example condition came from training chapters. None repeated its target's normalized Spanish. Both conditions were rerun with the same 4,096-token allowance, greedy decoding, seed and runtime on sketch5. The published Spanish target was available only for the leakage audit and assessment. [Previous training comparison](../aligned_sft/README.md) · Retrieved verse IDs (local `retrieval.json`) · [Model hashes](../model_sizes/models.json)

The full panel contains 381 verses from 16 complete chapters held out of fine-tuning and retrieval. These chapters were evaluated in the preceding experiment. For the commentary comparison we selected 24 verses with identifiable, passage-specific material in Joshua 1, Judges 7, Matthew 1 and 16, Philippians 1 and 2 Corinthians 9. The same twelve examples went into every commentary condition. This sample deliberately concentrates on interpretive decisions. It does not estimate the prevalence of such decisions across Scripture. Public Bible text may have been present in the base models’ pretraining. [Frozen experimental design](protocol.json) · [Aligned chapter manifest](../aligned_sft/manifest.json)

The short notes and Life-study paragraphs are from the English writings displayed on BibleRead. Each verse has an exact note location, a message URL, a paragraph locator and hashes of the two excerpts used. We tested each source alone and both together, both in the original English wording and as concise, manually written English summaries. A control used summaries from another book. Original extracts were limited to 90 words each. The prompts instructed Gemma to keep explanations out of the finished verse. The choice questions and their answers were never shown during translation. LSM's introduction says its Old Testament editorial team drew on the Life-study messages when compiling footnotes, so the two sources can express the same reading. Evidence and source locators (local `evidence.json`) · [LSM’s introduction](https://text.recoveryversion.bible/Introduction.htm) · [LSM’s Life-study of Philippians](https://www.lsm.org/life-study-philippians/) · [Dhao many-example study](https://aclanthology.org/2026.loresmt-1.7/)

## How to reproduce the comparison

From the project root, run the commands below in the environment used for the earlier aligned-SFT experiment. The source reader verifies hashes before preparing the literal-excerpt conditions. The five stages are independent after prompt preparation. Each job below uses one GPU. Use separate, currently free devices for concurrent shards. A completed run can be scored from the saved outputs without the model or network. The recorded blinded judgments are in the study directory.

```sh
python scripts/read_editor_sources.py
for stage in examples evidence extracts probes spanish; do
  python scripts/compare_editor_context.py prepare "$stage"
  for gpu in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$gpu python scripts/compare_editor_context.py run "$stage" --shard "$gpu" &
  done
  wait
  python scripts/compare_editor_context.py merge "$stage"
done
python scripts/score_editor_context.py ballot
python scripts/score_editor_context.py reading
python scripts/score_editor_context.py score
```
