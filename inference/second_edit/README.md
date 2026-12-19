# Does a second edit improve the Spanish Recovery Version translation?

**The ordinary second edit changed four of 100 verses. The source-checked workflow kept the starting wording on all 100.** The primary blinded reading found eight verses with consequential errors in the starting Spanish. Both workflows carried those eight forward. All 200 ordinary editing and source-check requests completed normally. Prompt- and weight-bound cache replays reproduced both sets of predictions byte for byte. Ordinary outputs (local `ordinary.jsonl`) · Source checks and final outputs (local `checked.jsonl`)

| Workflow | Changed verses | Meaning errors, close reading | Errors fixed / introduced | Panel corpus chrF++ |
| --- | ---: | ---: | ---: | ---: |
| First Gemma revision of original-informed Qwen | — | 8 / 100 | — | 71.46 |
| Ordinary second edit | 4 | 8 / 100 | 0 / 0 | 71.49 |
| Source-checked second edit | 0 | 8 / 100 | 0 / 0 | 71.46 |

On the 92 verses both workflows rendered faithfully, the close reading preferred the ordinary edit twice, preferred the source-checked output once and tied 89. Ordinary improved the cadence of Psalm 144:13 with *millares* and of Job 36:25 with *mira*. In 1 Chronicles 27:10 the original *había veinticuatro mil* reads more naturally for the division's strength than the ordinary edit's *fueron veinticuatro mil*. The fourth change was punctuation in Numbers 32:38 and tied. The ordinary pass's net voice preference was +1.1 percentage points of mutually faithful pairs (95% chapter-paired interval −2.54 to +4.08). With zero observed changes in meaning grades, the empirical bootstrap has no discordant cases to resample. The sample leaves open the effect on other passages. Close-reading reasons (local `ratings-codex.jsonl`) · [Scores and sampling intervals](scores.json)

Two shared misses illustrate the limits of reviewing a model's own completed translation.

* **Matthew 21:32.** The Spanish edition uses *para creerle*. All three outputs say *después de creerle*, suggesting the listeners already believed John. In context Jesus reproaches them for failing to change their minds and believe him.
* **Romans 12:21.** The original singular imperatives and the edition's *no seas ... vence* became plural *no seáis ... venzad*. The collective wording loses the individual address carried over from the preceding verse.

### Independent assessment

The primary close reading used Codex, with labels hidden until all rationales were saved. The independent Qwen3.5-4B reader assessed the same ballot and reported 45 erroneous starting verses, 44 after the ordinary edit and 45 after source checking. It credited the ordinary edit with two fixes and one regression. The primary reader considered all four changed verses faithful in both versions. Qwen called a punctuation-only change in Numbers 32:38 a meaning fix. In 1 Samuel 20:20 it reported a missing number although the Spanish explicitly says *tres flechas*. On the starting text the readers agreed on four error judgments and 51 faithful judgments. These disagreements matter for interpreting the absolute error count. Both readings are AI assessments. The independent reader's first attempt hit a response limit. The successful rerun allowed 1,024 tokens and constrained its reason to 140 characters, which clipped some explanations. Independent grades and explanations (local `ratings-qwen.jsonl`)

### Can the source checker recognize a known error?

After seeing 100 keep decisions, we ran the same checker and quote-validation rule on the benchmark's 48 existing controls from 12 other passages. The checker requested a valid repair on **11 of 12 deliberately introduced errors** and **0 of 12 naturally occurring translation errors**. It kept all 24 faithful controls. Every repair request had valid quotes. The checker could request edits on these controls, and it missed every authentic error in this small sample. The controls tested detection only. Archived control decisions and quoted evidence (local `checker-controls.json`)

For this translator, the single Gemma revision remains the supported default. A replacement checker should first demonstrate that it catches naturally occurring errors while accepting faithful alternatives. The 100 reviewed verses now provide development examples for that work.

## Reading the panel

Use the anonymous reading packet (local `reading-panel.md`) and ratings template (local `ratings-template.jsonl`) for an independent review. The machine-readable ballot (local `ballot.jsonl`) contains the same 100 marked English verses, available Hebrew or Greek, published Spanish and anonymous candidates. Each English passage window extends up to two verses in each direction within the chapter. Each candidate translates only the marked verse. Identical translations share a label, and labels are randomized anew for each verse. Finish and save ratings before opening the decoding key or scores.

Give a candidate zero for a consequential change in meaning. Identify the source phrase and the Spanish that changes it, or identify precisely what was omitted. Among faithful candidates, assign rank 1 to the best Recovery Version voice, then 2 and 3 if needed. Use equal ranks for ties. Consider cadence, emphasis, syntax, repetition, parallelism and register. A minor grammatical or spelling defect can affect voice while preserving meaning.

## Experiment

The shared starting text is the first Gemma revision of the original-informed full-SFT Qwen. We sampled 12 or 13 verses per biblical section by a fixed hash ordering from development. Eligibility excluded the benchmark quick set, known prior reading and audit IDs, and historical challenge chapters. The frozen panel includes 100 of 2,734 eligible verses across 58 chapters. It has 48 Hebrew alignments, 51 Greek alignments and one English-only fallback. These are newly sampled target verses from previously evaluated development chapters. Frozen sample, exclusions, input hashes and protocol (local `panel.json`) · [Starting system](../dev_editor/README.md)

Both editing workflows used the same Gemma 4 31B IT Q8 weights, decoding seed, neighboring English, available original, starting Spanish and twelve training-only examples for the editing prompt. The ordinary pass repeats the first editor's instruction. The checked workflow first asks Gemma to identify one material error using only the English context, available original and starting Spanish. A proposed repair needs an exact quote in the marked source and a matching span in the draft. For an omission the check can anchor on adjacent words. A keep decision or unanchored finding copies the starting text. An anchored finding goes to a second Gemma call for a minimal repair. The editor can retain a draft it finds faithful. The published target was available for assessment only.

## Reproduction

Run the scripts from the project root with the benchmark dependencies installed. The sampling manifest binds the development inputs, the first-pass predictions, model weights and protected retrieval pool. Generation on sketch5 uses the pinned llama.cpp runtime and cached weights in `runs/model-scale-01`. Both edit commands resume from prompt- and weight-bound caches under `results/second-edit-01`.

```sh
.venv/bin/python scripts/second_edit.py freeze
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/second_edit.py ordinary
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/second_edit.py checked
```

In a fresh run, `scripts/second_edit.py ballot` creates the anonymized ballot and key once both outputs exist. To use the archived ballot, run `scripts/second_edit.py packet` to render it. The second reader uses `scripts/second_edit_reading.py machine-read` on sketch5 with Qwen3.5-4B. To recompute the paired comparisons from the archived ratings on CPU, run `scripts/second_edit_reading.py score`. The scoring script verifies each anonymous text against its archived system output and binds the grades to the ballot checksum.

Run `scripts/second_edit.py controls` on a GPU to replay the additional known-error check. Control labels and published references are read for scoring and excluded from all checking prompts.
