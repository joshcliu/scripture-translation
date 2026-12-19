# Original-language evidence and editorial review

## What happened on sketch5

We tested the evaluator first, then generated new Spanish translations on 48 verses from 24 validation chapters using the existing full-parameter Qwen3-4B scripture checkpoint and Gemma 4 31B IT. The published Spanish was hidden during generation. One assistant read 16 of the verses with system identities hidden, using the English, original and published Spanish. These are pilot results. None of the readings has been adjudicated by a bilingual human, and scripture in a model’s pretraining could overlap with this material.

### Can the evaluator distinguish a wrong meaning from a different wording?

| Detector | Archived model errors caught / 12 | Faithful model renderings flagged / 12 | Constructed errors caught / 12 | Harmless constructed changes flagged / 12 |
| --- | ---: | ---: | ---: | ---: |
| Reference-aware Qwen3.5-4B judge | 9 | 2 | 12 | 1 |
| chrF++ cutoff | 6 | 1 | 3 | 6 |
| Word edit rate cutoff | 3 | 2 | 3 | 3 |

The judge missed Ruth 2:8 changing gleaning to reaping, Numbers 11:23 changing singular address to plural, and Exodus 27:2 changing which object is overlaid with bronze. These failures matter even when most words match. It also flagged two faithful renderings. It fell below the predeclared minimum of 10/12 errors detected in each group. Use its flags to queue examples for inspection. Use word edits and chrF++ to measure closeness to the published Spanish. A faithful synonym can lower either wording score. Cases and provenance (local `calibration.json`) · [Calibration scores](calibration-scores.json)

### Does revision help?

“Original” adds Hebrew or Greek to the English. “Three sources” adds the historical Spanish translation to those inputs. Every condition also receives the same two training-only translation examples. Lower word edits are better. A voice preference is a blinded choice among the faithful candidates for that verse, with ties allowed.

| Translation system | Word edits per 100 reference words, 48 verses | chrF++, 48 verses | Verses with a meaning error, 16 read | Preferred voice, 16 read |
| --- | ---: | ---: | ---: | ---: |
| Qwen draft, English | 34.40 | 71.06 | 2 | 3 |
| Qwen draft, English + original | 38.13 | 67.41 | 5 | 3 |
| Gemma revises English-only draft, English | 31.56 | 74.46 | 0 | 7 |
| Gemma revises original-informed draft, English + original | 31.47 | 74.36 | 0 | 5 |
| Gemma revises original-informed draft, three sources | 29.78 | 75.76 | 1 | 7 |
| Gemma translates directly, English + original | 34.49 | 71.94 | 0 | 4 |
| Gemma translates directly, three sources | 35.47 | 71.77 | 0 | 2 |
| Gemma proposes one localized edit or refers, three sources | 36.53 | 68.88 | 3 | 4 |

Adding the original to the English-trained Qwen draft increased word edits in both testaments. Edits rose from 25.30 to 29.81 per 100 words for Hebrew passages and from 43.98 to 46.90 for Greek passages. The pooled increase was 3.73, with a paired 95% chapter-bootstrap interval of −0.47 to 7.81. In Hebrews 9:17 the model coined *diatéquica* where the verse calls for *testamento*. A new input format at inference time is a different test from fine-tuning a model on aligned original-language inputs.

Gemma’s unrestricted English-plus-original revision fixed all five errors found in the original-informed drafts on the 16 readings. Across all 48 verses, it removed 6.67 word edits per 100 relative to those drafts (95% interval 1.75–12.22 fewer). Direct Gemma translation with those sources also had zero observed errors in the 16. When both Gemma conditions had three sources, giving it the Qwen draft saved 5.69 edits per 100 compared with translating directly (95% interval 3.45–7.96 fewer). Adding Reina-Valera to the revision improved wording by an estimated 1.69 edits per 100, with an interval spanning zero. In John 2:9 that revision called the banquet steward the host, even though the historical comparison supplied *maestresala*. [Scores by testament and paired intervals](scores.json) · [Blinded reading results](reading-scores.json) · Verse-level reading notes (local `blind-assessment.json`)

The single-edit workflow kept 34 drafts, edited 10 and referred 4 for human review. We counted referred verses with their original draft so a referral could not improve scores by hiding a difficult verse. It corrected the completed sending in 1 Thessalonians 3:2 and the expression for God’s word in 2 Corinthians 2:17. It left three of the five consequential draft errors on the reading panel. A valid source quotation makes a change auditable, but the model can still misunderstand what the quotation supports. Editorial decisions, quoted evidence and reasons (local `decision-cards.json`)

### Where did the original-language text help?

After the first reading, we specified three additional controls. We reused each Qwen draft verbatim and varied only the original text available to Gemma. We also added direct English-only Gemma translation. The 16-verse follow-up ballot had 15 new distinct renderings to read. The remaining candidates inherited the previous rating for exactly the same text at the same verse. [Follow-up protocol](cross-protocol.json) · Supplemental ballot (local `cross-ballot.json`)

| Original given to Qwen drafter | Original given to Gemma editor | Word edits per 100, 48 verses | chrF++, 48 verses | Verses with a meaning error, 16 read |
| --- | --- | ---: | ---: | ---: |
| No | No | 31.56 | 74.46 | 0 |
| No | Yes | 31.56 | 74.88 | 0 |
| Yes | No | 31.73 | 74.08 | 0 |
| Yes | Yes | 31.47 | 74.36 | 0 |

With the English-only draft fixed, the editor’s access to Hebrew or Greek changed the word edit rate by 0.00 per 100 (95% paired interval −1.50 to +1.52). With the original-informed draft fixed, the change was −0.27 (−1.75 to +1.15). Gemma repaired all five identified draft errors even with English evidence alone. Direct English-only Gemma had 34.22 word edits per 100, 72.07 chrF++, and one meaning error in the 16. In 2 Corinthians 2:17 that direct translation lost the clause identifying God as the source of the speakers’ message. The pilot supports using a second model to revise. It leaves the average added benefit of showing that editor raw originals unresolved. [Paired results by testament](cross-scores.json) · [Decoded reading](cross-reading-scores.json)

For the next comparison, carry the English-trained Qwen draft followed by unrestricted Gemma revision as the baseline. Train an original-aware challenger on verified alignments with explicit witness labels and evaluate it on new chapters and on passages where the rendering turns on the original. Score draft errors fixed, new errors introduced, and appropriate referrals. The same 48 validation verses informed this design, so a fresh passage set and independent bilingual readers are important before selecting a production model.

## What LSM’s account implies for a translator

LSM describes its New Testament teams translating from Greek while weighing the English Recovery Version’s editorial decisions and consulting major translations in the target language. It describes a similar process for the Old Testament. It allows alternatives suited to the target language, provides help with source-language questions and departures from its English wording, and reviews hundreds of critical passages with the team. It describes a distinct workflow for footnotes. This experiment concerns verse text. [Publisher’s account](https://newsletters.lsm.org/having-this-ministry/issues/Sep2021-005/recovery-version-translation-work.html) · [Recovery Version introduction](https://text.recoveryversion.bible/Introduction.htm)

| Editorial practice | Model design we tested | Where human judgment enters |
| --- | --- | --- |
| Start with the original and consult the English edition | Give the drafter the aligned source verse and neighboring English context. Give the editor the original text as evidence for person, number, scope and the action described. | A reader resolves source variants or disagreements with the edition’s interpretation. |
| Consult established renderings in the target language | Give the editor Reina-Valera 1909 alongside two English–Spanish examples from other verses in the Recovery Version training split. Compare the same editor with and without Reina-Valera. | The comparison edition can use a different textual reading or different theology and diction. It supplies an alternative to examine. |
| Permit legitimate Spanish expression | Calibrate against faithful actual paraphrases and use a blinded reading to assess meaning and cadence. | A bilingual editor decides whether a departure changes the meaning or improves the Spanish. |
| Review departures and critical passages | In a separate experimental arm Gemma can keep the draft, propose a single localized correction, or refer the verse. Each proposed edit must point to a unique draft span and quote the supplied original or English verbatim. The record retains the rationale and the proposed replacement. | Exact span checks establish traceability. A reader determines whether the evidence actually supports the edit and authorizes publication. |

The inference architecture suggested by this account has a drafter, an evidence-aware editor and a review record. A source variant, multiple consequential defects, or a proposed departure from the English goes to a reader. A configurable list of critical passages can supplement that routing. LSM’s actual list and internal decisions were unavailable for this study. A training set for a future editor would include source evidence, the initial draft, the accepted or rejected change, and the bilingual reviewer’s reason. The published English–Spanish pairs supply translation targets but cannot tell us which editorial changes the team considered.

The introduction also explains what the translators valued in close cases. They consulted the chapter, the book and parallel passages when weighing readings, aimed for concise, intelligible language, and sought to preserve Hebrew poetic structure. They describe theological interpretation as part of translation. For a model, the edition’s published choices and explanations can serve as evidence of that interpretation. Neighboring verses and two examples only approximate that context. A next training set should retain line breaks where verified, link parallel uses of consequential terms, and record the particular edition choice at issue. Revelation 8:13 in our panel illustrates the need. The historical Spanish has an angel flying overhead while the Greek input and both Recovery texts have an eagle. Our structured editor retained the eagle and recorded no textual disagreement. A reviewer would want to see that difference even when the final wording is sound. [Edition’s introduction](https://texto.versionrecobro.org/Introduction.htm) · Aligned passages (local `panel.json`) · Editorial decisions (local `decision-cards.json`)

For full-parameter training, we would use two different targets. Train the drafter to produce the published Spanish given verified source alignment, English context and retrieved examples, and compare it with the existing English-only checkpoint. Train the editor on bilingual reviewers’ accept, revise and refer decisions, including faithful alternatives that should be left alone. Keep the source quotation and reviewer’s reason with each change. Final bilingual verse pairs alone supervise the first task. Model-produced edits in this pilot are candidates for reviewers to annotate for the second task.

For model selection, measure consequential errors per verse on blinded passages first. Among faithful alternatives, separately ask which better preserves repetition, parallelism and cadence. In Psalm 14:4, for example, all the candidates retained the basic meaning, but the preferred reading kept the repeated verb and the uninterrupted question. In Psalm 29:2 the reader accepted a tie over capitalization at a poetic break. Keep both outcomes alongside the published-wording scores. Anonymized ballot (local `blind-ballot.json`) · Reading notes (local `blind-assessment.json`)

There is a precedent outside scripture for training this second model. A 2024 NAACL study tested error-guided post-editing on three language pairs. Giving a model fine-grained feedback in its prompt had mixed benefits, while supervised training helped it use that feedback. For evaluation, Freitag and colleagues had professional translators annotate specific errors with access to document context. Both methods can be adapted to scripture by adding edition-specific decisions and a separate reading for cadence. [Post-editing with error annotations](https://aclanthology.org/2024.findings-naacl.265/) · [Experts, Errors, and Context](https://aclanthology.org/2021.tacl-1.87/)

## Inputs and controls

The calibration set contains 12 archived mistakes and 12 faithful renderings of the **same** verses, generated by previous models. For each verse we also made a consequential and a harmless edit to the published wording. The 48 candidates and their provenance are recorded individually. A reference-aware Qwen3.5-4B judge sees one anonymous candidate, the English, the aligned original and the published Spanish. It returns a binary judgment of consequential meaning change. The labels were assigned by the assistant before inference. Word edit rate preserves case and accents and omits punctuation. For binary word edit and chrF++ flags, each cutoff is fitted with both candidates from the scored verse held out, within the same type of control. Calibration cases (local `calibration.json`) · [Protocol](protocol.json)

The translation panel is sampled from 24 other validation chapters. It contains 24 Hebrew and 24 Greek verses in consecutive pairs. The cases and the 16 verses for close reading were fixed before generation. Every condition has the same neighboring English context and the same two training-only examples. The published Spanish answer for the target verse is used only for evaluation. The editor receives one marked verse at a time. Panel and retrieved example IDs (local `panel.json`)

The Hebrew input is the Westminster Leningrad Codex, the Greek input is the Tischendorf text in BibleNLP, and the historical Spanish comparison is Reina-Valera 1909. These are accessible witnesses. The publisher describes using BHS and generally Nestle–Aland for its own editions. The preparation code pins the upstream revision and verifies all four file hashes. Two Hebrew verses in Nahum required a numbering correction. English 2:11–12 aligns to Hebrew 2:12–13. The panel records both IDs. These two verified mappings apply to this panel. [BibleNLP snapshot](https://github.com/BibleNLP/ebible/tree/2bde52b4c2cfd7056cf4ed07c48969647df79744) · [Versification map](https://github.com/BibleNLP/ebible/blob/2bde52b4c2cfd7056cf4ed07c48969647df79744/metadata/eng.vrs) · [Publisher’s textual bases](https://texto.versionrecobro.org/Introduction.htm)

## Reproduce on sketch5

The frozen panel and controls carry all the text needed for inference. The commands run from the project root in the existing `.venv`, with one free RTX 6000 Ada per generator. Use a fresh results directory for a replay. The Qwen scripture checkpoint and the pinned Gemma and Qwen3.5 GGUF files are the ones in the [model-size study](../model_sizes/README.md).

```sh
out=results/source-revision-replay
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/run_source_revision.py calibrate --output "$out"
.venv/bin/python scripts/score_source_revision.py calibrate --results "$out"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/run_source_revision.py draft --output "$out"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/run_source_revision.py editor --output "$out" --slots 10
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/run_source_revision.py evaluate --output "$out" --slots 10
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/source_editor.py propose --output "$out"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/source_editor.py evaluate --output "$out"
.venv/bin/python scripts/score_source_revision.py generation --results "$out"
```

The last step produces an anonymized ballot and a separate identity key. Record consequential errors and preferred faithful renderings in `blind-assessment.json` before opening the key, then run `.venv/bin/python scripts/score_source_revision.py reading --results "$out"`. Each distinct rendering appears once per verse. Identical outputs share a rating. The word-edit and judge-flag intervals use 3,000 paired resamples of entire chapters, stratified by testament.

To replay the crossed controls with the same saved drafts, run the following after the primary reading. The first command produces a second blinded ballot containing only renderings that have not already been read for that verse. Record its semantic errors by anonymous label in `cross-assessment.json`, with an empty object for a verse with no new errors. The last command combines both readings.

```sh
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/cross_source_review.py generate --output "$out"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/cross_source_review.py score --output "$out"
.venv/bin/python scripts/cross_source_review.py reading --output "$out"
```
