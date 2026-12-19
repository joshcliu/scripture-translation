# Spanish wording decisions on eight held-out chapters

We tested three questions. Can a model recognize when two Spanish expressions are equally faithful? Does asking Gemma to settle a specific wording question, with access to LSM’s account of the passage, improve the whole verse? Does practicing those choices during full-parameter training improve Qwen’s own translations?

## What worked

Ordinary Gemma revision corrected eight of the ten Qwen drafts judged to contain a consequential error in the 48-verse blind reading. Asking Gemma to choose between two proposed expressions corrected one more. Giving it the linked LSM explanation improved its wording-choice score, but produced no further correction on those 48 verses. On the four verses where the explanation newly enabled a correct choice in both orders, the final edited Spanish was identical with and without the explanation. Anonymous judgments (local `blind-reading.json`) · [Paired results](reading-scores.json) · All Spanish outputs (local `gemma-edit.json`)

| Draft or editing method | Choices correct in both orders, of 96 | Meaning errors, of 48 | chrF++, 96 verses | Word edits per 100 reference words |
|---|---:|---:|---:|---:|
| Full-SFT Qwen draft | — | 10 | 72.75 | 33.72 |
| Ordinary Gemma revision | — | 2 | 74.91 | 31.13 |
| Gemma chooses, then revises | 89 | 1 | 75.61 | 29.56 |
| Same, with LSM explanation | 92 | 1 | 75.68 | 29.43 |

The English explanation gained four decisions and lost one. The 95% paired chapter-bootstrap interval on the difference spans −1.0 to +7.3 percentage points. Gemma recognized both faithful expressions in 27/32 cases unaided and 28/32 with the explanation. It identified the sole faithful expression in 62/64 and 64/64, respectively. In Romans 6:13, the explanation helped it consistently accept both *armas de justicia* and *instrumentos de justicia*. In Ephesians 2:21, adding the explanation made it less consistent about accepting two equivalent expressions for the temple’s growth. [Complete choice scores](scores.json) · Gemma decisions (local `gemma-choice.json`)

On voice, the blind reading preferred ordinary Gemma revision to the draft 19 times, preferred the draft six times and tied 13 times among the 38 pairs in which both versions preserved meaning. Against ordinary revision, the reader preferred the version with phrase alternatives 15 times, preferred ordinary revision six times and tied 25 times. Then adding the explanation won once, lost seven times and tied 39 times against the same editor without it. Across all 96 cases, the explanation changed the final verse 17 times. [Paired reading results](reading-scores.json)

A useful success was **Hebrews 4:12**. The draft distinguished soul and spirit, then rendered joints and marrow as variants of bone. Ordinary Gemma revision restored *coyunturas y tuétano*. In **Leviticus 2:14**, the ordinary editor addressed several people. The editor considering proposed phrases restored the singular address to the person presenting the offering. Both supplied phrases concerned the roasted grain. The change appeared elsewhere in the verse. In **Hebrews 4:8**, every editor correctly identified Joshua, yet left the subject of the later speech implicit. A natural Spanish reading makes Joshua the speaker, where the published edition explicitly identifies the Spirit. That was the one remaining consequential ambiguity in the best editor outputs. Anonymous ballot (local `blind-ballot.json`) · Condition key (local `blind-key.json`)

## What Qwen learned during full SFT

| Continuation | Test-time explanation | Choices correct in both orders, of 96 | Both-faithful cases correct, of 32 | Meaning errors, of 48 | chrF++, 96 verses |
|---|---|---:|---:|---:|---:|
| Ordinary translation | No | 38 | 15 | 11 | 72.16 |
| Practice choices | No | 70 | 28 | 10 | 71.95 |
| Practice choices with LSM material | No | 76 | 28 | 9 | 71.72 |
| Ordinary translation | Yes | 47 | 6 | 10 | 72.12 |
| Practice choices | Yes | 74 | 28 | 9 | 72.32 |
| Practice choices with LSM material | Yes | 76 | 29 | 9 | 72.57 |

With no test-time note, teaching the choice format and answers gained 32 correct decisions over ordinary continuation. Adding the explanatory material during training gained another six over the format-matched control (seven gains, one loss, paired interval +1.0 to +12.5 percentage points). The two decision-practice arms had the same single-order score of 83/96. Training with the material reduced order disagreements from 20 to 13. This is evidence of more consistent recognition on the pilot. A single training seed and 24 distinct training decisions limit the inference about durable understanding. In free translation the same comparison corrected two whole-verse errors and introduced one (net one fewer out of 48, interval −8.3 to +4.2 percentage points for the change in error rate). The two models tied at nine errors when both received a note at inference. [All scores](scores.json) · [Reading totals](reading-scores.json)

All three continuations lowered their chrF++ relative to the 72.75 backbone draft with the same note-free inference. Ordinary validation loss also deteriorated from 0.481 at the common checkpoint to 0.670–0.674 after the continuations. For the next translation run, we would retain the common full-SFT draft model, use Gemma to review it, and reserve consultation for passages with a specific unresolved reading. A follow-up training comparison could teach corrections to **whole drafts**, including clauses outside the proposed phrase, and use previously unseen disagreements from bilingual readers as the test. [Four checkpoint manifests](runs.json)

The separate automatic judge flagged 26/96 drafts, 12/96 ordinary edits, and 17/96 edits in each choice-assisted condition. Among 227 distinct anonymous renderings on the reading subset, it flagged 23/39 that the reader marked consequential and also flagged 36/188 the reader accepted. The automated count and the reader disagree on whether asking Gemma for choices improves whole verses. Both sets of results are included so another reader can adjudicate. Automatic flags (local `flags.json`) · [Blinded reading results](reading-scores.json)

## What the models saw

We held out Genesis 2 and 22, Leviticus 2, Ruth 1, John 3, Romans 6, Ephesians 2 and Hebrews 4. These chapters occurred in the training data for the previous checkpoint. We therefore started again from Qwen3-4B-Base. Its ordinary full SFT used 24,312 aligned verses. The development split contained 2,745 verses. All 184 verses of the eight chapters, and normalized copies of their English, Spanish or original-language text, were excluded from ordinary fine-tuning and retrieval. Public scripture could have appeared during base-model pretraining. [Split and data hashes](split.json)

The challenge contains twelve author-written decisions per chapter. In 64 cases only one wording preserves the Recovery Version’s reading. In 32, either wording is defensible even if one sounds closer to the published Spanish. For example, John 3:7 tests whether the command addresses one person or several. John 3:3 accepts both being born anew and being born from above. Each case has a short English paraphrase tied to a footnote (82) or Life-study message (14). Some notes explain the passage from a nearby verse. A link accompanies each case. In 29 of 96 cases, at least one offered phrase occurs word-for-word in the published Spanish after punctuation and case normalization. No alternative contains a complete reference verse. The chosen alternatives and summaries provide editorial assistance. The experiment does not measure the system’s ability to discover the ambiguity or locate supporting material unaided. Cases (local `cases.tsv`) · Source links and model inputs (local `panel.json`)

We gave Gemma 4 31B the same Qwen draft, English and Hebrew or Greek sources, and twelve training-only English–Spanish examples. Ordinary revision served as the baseline. In two additional conditions Gemma first chose between the two phrases or accepted both, then used its own decision to revise the full verse. Only the final condition received the English explanation at both stages. We tested both orders when scoring recognition and used the frozen primary order for editing. The full published Spanish verse was reserved for evaluation.

Three full-parameter Qwen continuations started with the same backbone. Each saw 768 scripture replay examples, 48 translation examples and 144 presentations drawn from 24 distinct practice verses in other chapters. Ordinary continuation translated them all. A second model also predicted the decision label on the 144 presentations. A third received the same prompts and target labels as the second, with LSM material added to 120 of its 960 inputs. All three ran for two epochs with the same learning rate, batch order and verse targets. All three continued from step 966 for 155 matched updates. The two decision arms each saw 39,003 supervised tokens per epoch, compared with 38,427 in ordinary continuation. Counting prompts as well, the three arms saw 323,890, 328,400 and 331,315 tokens per epoch, respectively. Each model subsequently translated the test verses freely with and without an English explanation. Neither proposed Spanish phrase appeared in these free-translation prompts. A separate next-token test measured recognition. Practice cases (local `training-options.tsv`) · [Curriculum hash](curriculum-manifest.json) · [Frozen protocol](protocol.json)

## Reading and scoring

Correct recognition requires credit in both option orders. We report the single-order score, the equivalent-phrasing subset, and disagreement after swapping the options. For full-verse evaluation, 48 verses were selected before generation, six per chapter, with four single-answer and two both-faithful cases in each. The ballot contains the aligned original, neighboring English, the English verse, the proposed phrases and the published Spanish alongside anonymized unique candidates. One AI reader compared the English and the Spanish, recording consequential errors in the tested phrase and elsewhere, then ranking faithful versions by Recovery Version diction and cadence with ties. Authors of the cases and reader were not independent. A separate Qwen3.5-4B judge flags potential whole-verse errors across all 96. Corpus chrF++ and word edits measure resemblance to the published text. Chapter-bootstrap intervals resample four chapters within each testament. The sample was selected for wording decisions and does not estimate the error rate across the Bible. [Frozen reading IDs](reading-ids.json)

## Reproduction on sketch5

Prepare the original-language aligned data described in the [matched SFT study](../aligned_sft/README.md), then run from the project root. The runner expects the Hugging Face base in the local cache and the same inference runtime and GGUF files as the [editorial context study](../editor_context/README.md).

```sh
python scripts/prepare_wording_decisions.py
python scripts/wording_decisions.py prepare
python scripts/score_wording_decisions.py sample
torchrun --standalone --nproc-per-node=4 scripts/train_full_sft.py \
    --data results/wording-decisions/data --epochs 1 --format marked-original \
    --tokens-per-gpu 2400 --output runs/wording-01-common
bash scripts/run_wording_decisions.sh
python scripts/score_wording_decisions.py reading
```

The last command requires completed judgments in `blind-reading.json`. A new reader can fill in the anonymous ballot before opening the condition key.
