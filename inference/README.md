# Translation and validation

See the [open transfer study](open_transfer/README.md) for the last verified comparison and the [development report](dev_editor/README.md) for the earlier Qwen and Gemma results. Historical checkpoints, private validation samples and raw submissions are local artifacts.

Use `./translate --mode bible --lang es --checkpoint PATH --text "…"` for the standalone full-SFT model. Pass one English verse per line. Full-checkpoint inference preserves generated punctuation, stanza separators and line breaks. The [project guide](../README.md) gives the training and evaluation commands.

The original adapter command uses `models/adapters/bible_adapter` or `models/adapters/ministry_adapter` according to mode. The CLI prints the selected backend to stderr. To smoke-test the historical trained Bible adapter, run:

```sh
python3 scripts/validate_mvp.py --require-trained bible
```

## Whole-Bible validation sample

`bible_es_validation_sample.jsonl` (local) pairs the cached Qwen base model and the historical NT adapter on four Old Testament and four New Testament validation verses. Selection alternates testaments and orders verses within each by the SHA-256 of the canonical ID. Both runs use the same inference settings. The whole-Bible validation file SHA-256 is `7e79d3b881b04606c3ba964c09420ede9eb2e9137deb7f3c4c5affb19914d8c8`.

```sh
python3 scripts/compare_bible_adapter.py --corpus bible_es \
  --limit 8 --output inference/bible_es_validation_sample.jsonl
```

## Historical New Testament comparison

`nt_es_validation_sample.jsonl` (local) contains eight English verses, the published Spanish reference, and two generated translations for each verse. The run uses the local `Qwen/Qwen3-4B-Instruct-2507` checkpoint with the existing Bible adapter enabled and disabled. Both conditions use the same translation prompt and greedy decoding. Samples are selected by sorting the validation IDs by SHA-256. They can be used for side-by-side review of omissions, additions, terminology, grammar, and style.

The validation file SHA-256 is `480fb73c950dc1e73412bb370b46a58c2e1e5265926593c56afa0ceeca12ccf2`. Regenerate from the repository root in an environment with the model and adapter installed:

```sh
python3 scripts/compare_bible_adapter.py --corpus nt_es \
  --limit 8 --output inference/nt_es_validation_sample.jsonl
```
