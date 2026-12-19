"""Score matched Qwen generations and prepare identity-blinded public-domain readings."""

import argparse
from pathlib import Path
import re
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_translation_benchmark import (
    ROOT,
    chapter,
    digest,
    dump,
    load_json,
    order,
)
from scripts.generate_open_transfer import HASHES
from scripts.translation_benchmark import (
    check_ids,
    indexed,
    lines,
    make_review,
    paired,
    read_scores,
    scores,
)

REPORT = ROOT / "inference/open_transfer"
PANEL = REPORT / "panel"
SYSTEMS = ("base", "general", "base-sft", "general-sft")
COMPARISONS = {
    "before": ("base", "general"),
    "after": ("base-sft", "general-sft"),
    "sft_from_base": ("base", "base-sft"),
    "sft_from_general": ("general", "general-sft"),
}


def load_panel():
    spec = load_json(PANEL / "panel.json")
    protocol = load_json(REPORT / "protocol.json")
    for path, key in (
        (PANEL / "panel.json", "panel_sha256"),
        (PANEL / "synthetic-key.jsonl", "synthetic_key_sha256"),
        (REPORT / "corpus.json", "corpus_sha256"),
    ):
        if digest(path) != protocol[key]:
            raise ValueError(f"Changed experiment artifact: {path}")
    for name, sha in {**spec["hashes"], **HASHES}.items():
        if digest(PANEL / name) != sha:
            raise ValueError(f"Panel checksum mismatch: {name}")
    inputs = indexed(lines(PANEL / "inputs.jsonl"))
    references = indexed(lines(PANEL / "references.jsonl"))
    check_ids(inputs, references)
    reading = []
    for c in spec["chapters"]:
        candidates = [v for v in inputs if chapter(v) == c]
        reading.append(min(candidates, key=lambda v: order("web-rv1909-reading-01", v)))
    if reading != protocol["reading_ids"]:
        raise ValueError("Changed reading selection")
    return SimpleNamespace(
        full=inputs,
        ids=list(inputs),
        refs={v: r["spanish"] for v, r in references.items()},
        info={"review_ids": reading},
        split="open-transfer-01",
    )


def summarize(panel, outputs):
    from sacrebleu.metrics import CHRF
    from scripts.score_source_revision import edits

    summary = scores(panel, outputs)
    # The earlier edition-specific glossary and line breaks have no equivalent here.
    del summary["edition_terms"], summary["poetry_breaks"]
    pairs = [edits(outputs[v], panel.refs[v]) for v in panel.ids]
    summary["edits_per_100_words"] = (
        100 * sum(n for n, _ in pairs) / sum(n for _, n in pairs)
    )
    clean = [r["id"] for r in lines(PANEL / "references.jsonl") if not r["review_note"]]
    summary["unflagged_corpus_chrf"] = (
        CHRF(word_order=2)
        .corpus_score([outputs[v] for v in clean], [[panel.refs[v] for v in clean]])
        .score
    )
    summary["wording"] = {}
    for term in ("Jehová", "vosotros", "ustedes", "á"):
        pattern = re.compile(r"\b" + term + r"\b", re.IGNORECASE)
        expected = {v for v in panel.ids if pattern.search(panel.refs[v])}
        found = {v for v in panel.ids if pattern.search(outputs[v])}
        summary["wording"][term] = {
            "reference_verses": len(expected),
            "matching_verses": len(found & expected),
            "output_verses": len(found),
        }
    return summary


def load_predictions(panel, system):
    path = REPORT / (system + ".jsonl")
    meta = load_json(path.with_suffix(".run.json"))
    if (
        digest(path) != meta["predictions_sha256"]
        or meta["input_files"] != HASHES
        or meta["sft"] != system.endswith("-sft")
        or meta["general"] != system.startswith("general")
    ):
        raise ValueError(f"Wrong or incomplete run for {system}")
    rows = indexed(lines(path))
    synthetic = indexed(lines(PANEL / "synthetic-inputs.jsonl"))
    check_ids(set(panel.ids) | set(synthetic), rows)
    return rows, meta


def contrast_scores(panel, rows, assessments):
    key = indexed(lines(PANEL / "synthetic-key.jsonl"))
    controls = indexed(lines(PANEL / "synthetic-inputs.jsonl"))
    check_ids(key, controls)
    check_ids(key, assessments)
    failures = []
    for vid, edit in key.items():
        source = panel.full[edit["source_id"]]["english"]
        if (
            source.count(edit["original"]) != 1
            or source.replace(edit["original"], edit["synthetic"])
            != controls[vid]["english"]
        ):
            raise ValueError(f"Unmatched source contrast at {vid}")
        rating = assessments[vid]
        if type(rating["preserved"]) is not bool or not rating["reason"].strip():
            raise ValueError(f"Missing contrast assessment at {vid}")
        if not rating["preserved"]:
            failures.append(edit["source_id"])
        elif rows[vid]["translation"] == rows[edit["source_id"]]["translation"]:
            raise ValueError(f"Identical translations marked as different at {vid}")
    return {
        "pairs": len(key),
        "preserved": len(key) - len(failures),
        "missed": failures,
    }


def make_ballot(panel, stage):
    a, b = COMPARISONS[stage]

    def arm(system):
        rows, meta = load_predictions(panel, system)
        return {k: r["translation"] for k, r in rows.items()}, meta

    folder = REPORT / stage
    make_review(
        panel, arm(a), arm(b), folder, 6121701 if stage == "before" else 6121702
    )
    key = load_json(folder / "key.json")
    key["version"] = "open-scripture-transfer-01"
    dump(folder / "key.json", key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("before", "after", "score"))
    args = parser.parse_args()
    panel = load_panel()
    if args.task != "score":
        make_ballot(panel, args.task)
        return
    corpus = load_json(REPORT / "corpus.json")
    runs = [load_json(REPORT / f"{k}-training.json") for k in ("base", "general")]
    for k in (
        "train_sha256",
        "validation_sha256",
        "batch_order_sha256",
        "steps",
        "epochs",
        "seed",
        "tokens_per_gpu",
        "world_size",
        "lr",
        "trainable_parameters",
        "format",
        "supervised_tokens_per_epoch",
    ):
        if runs[0][k] != runs[1][k]:
            raise ValueError(f"Unmatched training recipe: {k}")
    for split in ("train", "validation"):
        if runs[0][split + "_sha256"] != corpus["splits"][split]["sha256"]:
            raise ValueError(f"Wrong {split} split")
    for run in runs:
        if not run["complete"] or run["checkpoints"][-1]["step"] != run["steps"]:
            raise ValueError("Incomplete training")
        best = min(run["checkpoints"], key=lambda r: r["validation_nll"])
        if run["best_checkpoint"] != f"step-{best['step']}":
            raise ValueError("Checkpoint selection disagrees with validation loss")
    summaries = {}
    prompts = set()
    controls = load_json(REPORT / "contrast-review.json")
    for system in SYSTEMS:
        rows, meta = load_predictions(panel, system)
        prompts.add(meta["prompts_sha256"])
        if meta["train_sha256"] != runs[0]["train_sha256"]:
            raise ValueError(f"Unexpected prompting pool: {system}")
        if meta["sft"]:
            chosen = runs[int(meta["general"])]["best_checkpoint"]
            if Path(meta["checkpoint"]).name != chosen:
                raise ValueError(f"Wrong checkpoint for {system}")
        values = {v: rows[v]["translation"] for v in panel.ids}
        summaries[system] = summarize(panel, values)
        if controls[system]["predictions_sha256"] != meta["predictions_sha256"]:
            raise ValueError(f"Stale contrast ratings for {system}")
        summaries[system]["contrasts"] = contrast_scores(
            panel, rows, controls[system]["assessments"]
        )
        summaries[system]["token_limit"] = sum(
            rows[v]["stop"] == "token_limit" for v in panel.ids
        )
    if len(prompts) != 1:
        raise ValueError("Prompts changed between systems")
    opus = indexed(lines(PANEL / "opus.jsonl"))
    if (
        digest(PANEL / "opus.jsonl")
        != load_json(PANEL / "opus.run.json")["predictions_sha256"]
    ):
        raise ValueError("OPUS predictions changed")
    check_ids(panel.ids, opus)
    summaries["opus"] = summarize(panel, {k: v["translation"] for k, v in opus.items()})
    comparisons = {
        key: paired(summaries[a], summaries[b]) for key, (a, b) in COMPARISONS.items()
    }
    for stage in ("before", "after"):
        folder = REPORT / stage
        if (folder / "ratings.jsonl").exists():
            key = load_json(folder / "key.json")
            for arm, system in zip(
                ("baseline", "candidate"), COMPARISONS[stage], strict=True
            ):
                if key[arm]["predictions_sha256"] != digest(
                    REPORT / (system + ".jsonl")
                ):
                    raise ValueError(f"Stale reading of {system}")
            comparisons[stage]["reading"] = read_scores(
                folder, folder / "ratings.jsonl"
            )
    dump(REPORT / "scores.json", {"systems": summaries, "comparisons": comparisons})


if __name__ == "__main__":
    main()
