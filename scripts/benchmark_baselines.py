"""Replay the frozen broad baselines, diagnostics, and earlier Google challenge in one command."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_translation_benchmark import (
    BENCH,
    ROOT,
    VERSION,
    digest,
    dump,
    load_json,
    write_rows,
)
from scripts.translation_benchmark import (
    Panel,
    check_ids,
    indexed,
    lines,
    paired,
    read_scores,
    scores,
)
from scripts.benchmark_diagnostics import cases, score

SYSTEMS = {
    "qwen-4b": "inference/robustness/selected-test/predictions.jsonl",
    "gemma-31b": "inference/model_sizes/test/gemma-31b/predictions.jsonl",
    "index-2b-sft": "inference/model_sizes/test/index-2b-sft/predictions.jsonl",
    "hy-mt2-7b": "inference/model_sizes/test/hy-7b/predictions.jsonl",
    "opus-mt": "benchmarks/spanish_v1/opus-predictions.jsonl",
}


def diagnostic_results():
    inf = ROOT / "inference"
    data = cases("meaning")
    observed = load_json(inf / "source_revision/calibration-verdicts.json")["outputs"]
    result = {
        "meaning_qwen_judge": score(
            "meaning", data, {k: observed[code] for k, (code, _, _) in data.items()}
        )
    }
    choices = load_json(inf / "wording_decisions/gemma-choice.json")
    for mode in ("bare", "evidence"):
        data = cases("wording", mode == "evidence")
        taken = {
            k: json.loads(choices[f"{mode}/{code}"]["text"])
            for k, (code, _, _) in data.items()
        }
        result["wording_gemma_" + mode] = score("wording", data, taken)
    return result


def challenge(candidate=None, export=None):
    from sacrebleu.metrics import CHRF
    from scripts.compare_mt_baselines import load_panel

    rows, arms = load_panel(swap=True)
    folder = ROOT / "inference/mt_baselines"
    for k, h in load_json(folder / "manifest.json")["generation_sha256"].items():
        if digest(folder / (k + ".json")) != h:
            raise ValueError(f"Archived baseline changed: {k}")
    if export:
        write_rows(export, ({"id": r["id"], "english": r["english"]} for r in rows))
        return
    refs = [r["reference"] for r in rows]
    metric = CHRF(word_order=2)
    result = {
        "verses": len(rows),
        "chapters": len({r["id"].rsplit("_", 1)[0] for r in rows}),
        "corpus_chrf": {
            s: metric.corpus_score([arms[s][r["id"]] for r in rows], [refs]).score
            for s in ("opus", "google", "gemma", "qwen_editor", "google_editor")
        },
    }
    if candidate:
        submitted = indexed(lines(candidate))
        check_ids([r["id"] for r in rows], submitted)
        outputs = [submitted[r["id"]]["translation"] for r in rows]
        result["candidate_sha256"] = digest(candidate)
        result["candidate_corpus_chrf"] = metric.corpus_score(outputs, [refs]).score
        result["candidate_minus_google"] = (
            result["candidate_corpus_chrf"] - result["corpus_chrf"]["google"]
        )
    return result


def sketch5_quick():
    panel = Panel("quick")
    stats, files, records = {}, {}, []
    for arm in ("english", "original"):
        path = BENCH / f"quick.{arm}-sft.jsonl"
        out, files[arm] = panel.predictions(path)
        stats[arm] = scores(panel, out)
        records.append(indexed(lines(path)))
    same_memory = all(
        records[0][v]["retrieved_ids"] == records[1][v]["retrieved_ids"]
        for v in panel.ids
    )
    if (
        not same_memory
        or files["english"]["run"]["project_checkpoints"]
        != files["original"]["run"]["project_checkpoints"]
    ):
        raise ValueError(
            "Quick SFT arms require identical training splits and matched retrieved IDs"
        )
    return {
        "verses": len(panel.ids),
        "same_retrieved_examples": same_memory,
        "files": files,
        "balanced_chrf": {k: v["balanced_chrf"] for k, v in stats.items()},
        "original_minus_english": paired(stats["english"], stats["original"]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    opts = p.add_mutually_exclusive_group()
    opts.add_argument(
        "--google-inputs",
        type=Path,
        help="Export the identical English inputs for the 96-verse Google comparison",
    )
    opts.add_argument(
        "--google-candidate",
        type=Path,
        help="Compare new single-verse translations to the archived Google outputs",
    )
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.google_inputs:
        challenge(export=args.google_inputs)
        return
    if args.google_candidate:
        result = challenge(candidate=args.google_candidate)
        if args.output:
            dump(args.output, result)
        else:
            print(json.dumps(result, indent=2))
        return
    result = {
        "version": VERSION,
        "manifest_sha256": digest(BENCH / "manifest.json"),
        "systems": {},
        "diagnostics": diagnostic_results(),
        "historical_challenge": challenge(),
        "matched_sketch5_quick": sketch5_quick(),
    }
    for split in ("quick", "dev"):
        panel = Panel(split)
        details = {}
        for name, relative in SYSTEMS.items():
            out, meta = panel.predictions(ROOT / relative)
            stats = scores(panel, out)
            details[name] = stats
            result["systems"].setdefault(
                name,
                {
                    "predictions": relative,
                    "sha256": meta["sha256"],
                    "archive_stops": meta["archive_stop_reasons_before_subsetting"],
                },
            )[split] = {
                k: v for k, v in stats.items() if k not in ("books", "chapter_chrf")
            }
        result.setdefault("versus_qwen", {})[split] = {
            name: paired(details["qwen-4b"], s)
            for name, s in details.items()
            if name != "qwen-4b"
        }
    folder = BENCH / "dev-reading"
    result["blind_development_reading"] = read_scores(folder, folder / "ratings.jsonl")
    result["automated_meaning"] = {}
    for run in ("quick", "reading"):
        cached = load_json(BENCH / f"meaning-{run}" / "scores.json")
        result["automated_meaning"][run] = {
            k: cached[k]
            for k in ("verses", "flagged", "controls", "agreement_with_blind_reader")
            if k in cached
        }
        result["automated_meaning"][run]["scores_sha256"] = digest(
            BENCH / f"meaning-{run}" / "scores.json"
        )
    dump(args.output or BENCH / "baselines.json", result)
    for name, res in result["systems"].items():
        print(
            f"{name:14} {res['quick']['balanced_chrf']:.2f}  {res['dev']['balanced_chrf']:.2f}  {res['dev']['corpus_chrf']:.2f}"
        )


if __name__ == "__main__":
    main()
