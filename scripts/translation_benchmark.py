"""Export benchmark inputs, score translations, compare paired runs and prepare blind readings."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
import json
import random
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.passage_sft import read_split
from scripts.evaluate_full_sft import term_checks
from scripts.build_translation_benchmark import (
    BENCH,
    DATA,
    HeldText,
    ROOT,
    SECTIONS,
    VERSION,
    chapter,
    digest,
    dump,
    load_json,
    order,
    rows_digest,
    section,
    write_rows,
)


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def indexed(rows):
    by_id = {}
    for r in rows:
        vid = r["id"]
        if vid in by_id:
            raise ValueError(f"Duplicate ID: {vid}")
        by_id[vid] = r
    return by_id


def check_ids(expected, actual):
    left, right = set(expected), set(actual)
    if left != right:
        raise ValueError(
            f"Expected {len(left)} IDs, got {len(right)}. "
            f"Missing: {sorted(left - right)[:4]}. Extra: {sorted(right - left)[:4]}."
        )


class Panel:
    def __init__(self, split, *, references=True):
        self.manifest = load_json(BENCH / "manifest.json")
        self.split = split
        full = "dev" if split == "quick" else split
        self.info = self.manifest["splits"][full]
        path = BENCH / self.info["inputs"]
        if digest(path) != self.info["input_sha256"]:
            raise ValueError("Input checksum mismatch")
        self.full = indexed(lines(path))
        self.ids = self.manifest["quick_ids"] if split == "quick" else list(self.full)
        self.refs = {}
        if references:
            corpus_split = "test" if full == "dev" else "train"
            if (
                digest(DATA / (corpus_split + ".jsonl"))
                != self.manifest["input_hashes"][corpus_split]
            ):
                raise ValueError("Published corpus changed")
            pool = indexed(read_split(DATA, corpus_split))
            self.refs = {v: pool[v]["output"] for v in self.full}
            if (
                rows_digest([{"id": v, "reference": t} for v, t in self.refs.items()])
                != self.info["reference_sha256"]
            ):
                raise ValueError("Spanish reference checksum mismatch")

    def predictions(self, path):
        records = lines(path)
        stop = Counter()
        file_sha = digest(path)
        if records and "ids" in records[0]:
            converted = []
            for r in records:
                stop[r["stop"]] += 1
                for v, en, es, out in zip(
                    r["ids"],
                    r["source"],
                    r["reference"],
                    r["translation"].splitlines(),
                    strict=True,
                ):
                    if en != self.full[v]["english"] or es != self.refs[v]:
                        raise ValueError(f"Archived source or reference differs at {v}")
                    converted.append({"id": v, "translation": out})
            records = converted
        else:
            stop.update(r["stop"] for r in records if "stop" in r)
        by_id = indexed(records)
        if self.split != "quick" or set(by_id) != set(self.full):
            check_ids(self.ids, by_id)
        outputs = {}
        for vid in self.ids:
            t = by_id[vid]["translation"]
            if not isinstance(t, str):
                raise ValueError(f"Expected a translation string at {vid}")
            outputs[vid] = unicodedata.normalize("NFC", t.strip())
        sidecar = path.with_suffix(".run.json")
        run = load_json(sidecar) if sidecar.exists() else {}
        if "predictions_sha256" in run and run["predictions_sha256"] != file_sha:
            raise ValueError("Run record corresponds to different predictions")
        if self.split == "confirmation":
            check_eligibility(run, self.manifest)
            if run.get("predictions_sha256") != file_sha:
                raise ValueError(
                    "Bind the confirmation run record to the predictions checksum"
                )
        return outputs, {
            "file": path.name,
            "sha256": file_sha,
            "run": run,
            "archive_stop_reasons_before_subsetting": dict(stop),
        }


def check_eligibility(run, manifest):
    pools = manifest["training_pools"].values()
    allowed = {(p["train"]["sha256"], p["validation"]["sha256"]) for p in pools}
    if (
        run.get("version") != VERSION
        or not run.get("name")
        or not isinstance(run.get("base_models"), list)
        or not run["base_models"]
        or run.get("reserved_data_excluded") is not True
        or run.get("target_access") not in ("none", "protected-training-only")
        or not isinstance(run.get("project_checkpoints"), list)
        or not isinstance(run.get("retrieval_sha256"), list)
    ):
        raise ValueError(
            "Confirmation needs a .run.json exposure declaration (see benchmark README)"
        )
    for m in run["project_checkpoints"]:
        if (m["train_sha256"], m["validation_sha256"]) not in allowed:
            raise ValueError("Checkpoint trained or selected outside the frozen pools")
    if set(run["retrieval_sha256"]) - {a for a, b in allowed}:
        raise ValueError("Unrecognized retrieval pool")
    if run["target_access"] == "none" and run["retrieval_sha256"]:
        raise ValueError("Bilingual retrieval must be declared as target access")


def scores(panel, outputs):
    import sacrebleu
    from sacrebleu.metrics import CHRF

    if sacrebleu.__version__ != "2.5.1":
        raise ValueError("Benchmark v1 requires sacrebleu==2.5.1")
    metric = CHRF(word_order=2)
    by_chapter = defaultdict(list)
    for v in panel.ids:
        by_chapter[chapter(v)].append(v)

    def chrf(ids):
        return metric.corpus_score(
            [outputs[v] for v in ids],
            [[unicodedata.normalize("NFC", panel.refs[v]) for v in ids]],
        ).score

    cs = {c: chrf(vs) for c, vs in by_chapter.items()}
    groups = {}
    for g in SECTIONS:
        subset = [c for c in cs if section(c) == g]
        groups[g] = {
            "chapters": len(subset),
            "verses": sum(len(by_chapter[c]) for c in subset),
            "mean_chapter_chrf": mean(cs[c] for c in subset),
        }
    book_scores = {}
    for book in sorted({c.split("_")[0] for c in cs}):
        q = [val for c, val in cs.items() if c.split("_")[0] == book]
        book_scores[book] = {"chapters": len(q), "mean_chapter_chrf": mean(q)}
    term_rows = [
        {
            "source": [panel.full[v]["english"]],
            "reference": [panel.refs[v]],
            "translation": outputs[v],
        }
        for v in panel.ids
    ]
    poetry = [v for v in panel.ids if " / " in panel.refs[v]]
    return {
        "balanced_chrf": mean(x["mean_chapter_chrf"] for x in groups.values()),
        "corpus_chrf": chrf(panel.ids),
        "signature": str(metric.get_signature()),
        "verses": len(panel.ids),
        "chapters": len(cs),
        "verbatim": sum(
            outputs[v] == unicodedata.normalize("NFC", panel.refs[v]) for v in panel.ids
        ),
        "empty": sum(not t for t in outputs.values()),
        "edition_terms": {
            name: {
                "target": x["target"],
                "eligible_verses": x["passages"],
                "matches": x["matches"],
            }
            for name, x in term_checks(term_rows).items()
        },
        "poetry_breaks": {
            "eligible_verses": len(poetry),
            "matching_counts": sum(
                outputs[v].count(" / ") == panel.refs[v].count(" / ") for v in poetry
            ),
        },
        "sections": groups,
        "books": book_scores,
        "chapter_chrf": cs,
    }


def paired(before, after):
    import numpy as np

    a, b = before["chapter_chrf"], after["chapter_chrf"]
    check_ids(a, b)
    delta = {c: b[c] - a[c] for c in a}
    rng = np.random.default_rng(61210)
    draws = np.zeros(4000)
    for g in SECTIONS:
        ds = np.array([delta[c] for c in sorted(delta) if section(c) == g])
        draws += ds[rng.integers(len(ds), size=(len(draws), len(ds)))].mean(
            axis=1
        ) / len(SECTIONS)
    return {
        "balanced_delta": after["balanced_chrf"] - before["balanced_chrf"],
        "paired_chapter_95_interval": list(
            map(float, np.percentile(draws, [2.5, 97.5]))
        ),
        "chapters_won": sum(d > 0 for d in delta.values()),
        "chapters_tied": sum(d == 0 for d in delta.values()),
        "chapters_lost": sum(d < 0 for d in delta.values()),
        "by_section": {
            g: after["sections"][g]["mean_chapter_chrf"]
            - before["sections"][g]["mean_chapter_chrf"]
            for g in SECTIONS
        },
        "largest_drops": dict(sorted(delta.items(), key=lambda x: (x[1], x[0]))[:5]),
    }


def make_review(panel, a, b, output, seed):
    if panel.split == "quick":
        raise ValueError("Use dev or confirmation for the fixed reading")
    if output.exists():
        raise ValueError(f"Choose a new reading directory: {output}")
    ids = panel.info["review_ids"]
    rng = random.Random(seed)
    ballot, by_id = [], {}
    for vid in sorted(ids, key=lambda v: order("review-order", v)):
        names = ["baseline", "candidate"]
        rng.shuffle(names)
        texts = {"baseline": a[0][vid], "candidate": b[0][vid]}
        ballot.append(
            {
                **panel.full[vid],
                "reference": panel.refs[vid],
                "A": texts[names[0]],
                "B": texts[names[1]],
            }
        )
        by_id[vid] = names
    write_rows(output / "ballot.jsonl", ballot)
    fingerprint = digest(output / "ballot.jsonl")
    write_rows(
        output / "ratings-template.jsonl",
        (
            {
                "id": r["id"],
                "ballot_sha256": fingerprint,
                "A_error": None,
                "B_error": None,
                "voice": None,
                "reason": "",
            }
            for r in ballot
        ),
    )
    dump(
        output / "key.json",
        {
            "version": VERSION,
            "split": panel.split,
            "baseline": a[1],
            "candidate": b[1],
            "ballot_sha256": fingerprint,
            "order": by_id,
        },
    )


def read_scores(folder, path):
    import numpy as np

    key = load_json(folder / "key.json")
    if digest(folder / "ballot.jsonl") != key["ballot_sha256"]:
        raise ValueError("Reading ballot changed")
    ballots = indexed(lines(folder / "ballot.jsonl"))
    rows = indexed(lines(path))
    check_ids(key["order"], rows)
    differences = defaultdict(list)
    counts = Counter(
        {
            k: 0
            for k in (
                "baseline_errors",
                "candidate_errors",
                "corrected",
                "introduced",
                "both_faithful",
                "baseline_voice_wins",
                "candidate_voice_wins",
                "voice_ties",
            )
        }
    )
    for v, names in key["order"].items():
        r = rows[v]
        if r.get("ballot_sha256") != key["ballot_sha256"]:
            raise ValueError(f"Ratings correspond to another ballot at {v}")
        a, b, voice = r["A_error"], r["B_error"], r["voice"]
        if type(a) is not bool or type(b) is not bool or not r["reason"].strip():
            raise ValueError(f"Missing meaning grades or reason at {v}")
        if ballots[v]["A"] == ballots[v]["B"] and (
            a != b or (not a and voice != "tie")
        ):
            raise ValueError(f"Inconsistent ratings on identical translations at {v}")
        errors = dict(zip(names, [a, b], strict=True))
        differences[section(v)].append(
            int(errors["candidate"]) - int(errors["baseline"])
        )
        for n, err in errors.items():
            counts[n + "_errors"] += err
        counts["corrected"] += errors["baseline"] and not errors["candidate"]
        counts["introduced"] += errors["candidate"] and not errors["baseline"]
        if not (a or b):
            if voice not in ("A", "B", "tie"):
                raise ValueError(f"Grade voice on faithful candidates at {v}")
            counts["both_faithful"] += 1
            counts[
                "voice_ties"
                if voice == "tie"
                else names["AB".index(voice)] + "_voice_wins"
            ] += 1
        elif voice is not None:
            raise ValueError(
                f"Set voice to null when a rendering changes meaning at {v}"
            )
    rng = np.random.default_rng(61210)
    draws = np.zeros(4000)
    for group in differences.values():
        ds = np.array(group)
        draws += ds[rng.integers(len(ds), size=(len(draws), len(ds)))].sum(axis=1)
    return {
        "version": key["version"],
        "split": key["split"],
        "ballot_sha256": key["ballot_sha256"],
        "ratings_sha256": digest(path),
        "n": len(rows),
        **counts,
        "baseline_errors_per_100": 100 * counts["baseline_errors"] / len(rows),
        "candidate_errors_per_100": 100 * counts["candidate_errors"] / len(rows),
        "candidate_minus_baseline_errors_per_100_95_interval": list(
            map(float, np.percentile(100 * draws / len(rows), [2.5, 97.5]))
        ),
    }


def export_inputs(panel, track, path):
    fields = ["id", "english"]
    if track in ("context", "original"):
        fields += ["before", "after"]
    if track == "original":
        fields += ["language", "original", "original_id"]
    write_rows(
        path,
        (
            {k: panel.full[v][k] for k in fields if k in panel.full[v]}
            for v in panel.ids
        ),
    )


def audit_training(folder):
    manifest = load_json(BENCH / "manifest.json")
    candidates = {
        name
        for name, splits in manifest["training_pools"].items()
        if all(
            digest(folder / (s + ".jsonl")) == splits[s]["sha256"]
            for s in ("train", "validation")
        )
    }
    if not candidates:
        raise ValueError("Training files differ from the frozen release")
    forbidden = set(
        manifest["reserved_chapters"] + manifest["historical_challenge_chapters"]
    )
    protected = []
    for split in ("dev", "confirmation"):
        panel = Panel(split)
        forbidden.update(chapter(v) for v in panel.ids)
        protected.extend(
            {
                **panel.full[v],
                "input": panel.full[v]["english"],
                "output": panel.refs[v],
            }
            for v in panel.ids
        )
    guard = HeldText(protected)
    report = {}
    for s in ("train", "validation"):
        rows = read_split(folder, s)
        duplicates = [
            r["id"] for r in rows if chapter(r["id"]) in forbidden or guard.matches(r)
        ]
        if duplicates:
            raise ValueError(f"Protected overlap in {s}: {duplicates[:5]}")
        report[s] = {"verses": len(rows), "protected_overlaps": 0}
    return {"version": VERSION, "matching_pools": sorted(candidates), **report}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="cmd", required=True)
    for name in ("inputs", "score", "compare", "review"):
        s = cmd.add_parser(name)
        s.add_argument(
            "--split", choices=("quick", "dev", "confirmation"), default="dev"
        )
        if name == "inputs":
            s.add_argument(
                "--track", choices=("english", "context", "original"), default="english"
            )
            s.add_argument("--output", required=True, type=Path)
        elif name == "score":
            s.add_argument("predictions", type=Path)
            s.add_argument("--output", type=Path)
        else:
            s.add_argument("baseline", type=Path)
            s.add_argument("candidate", type=Path)
            s.add_argument("--output", type=Path, required=name == "review")
            if name == "review":
                s.add_argument("--seed", type=int)
    s = cmd.add_parser(
        "experiment",
        help="Score a candidate, compare it to the incumbent and prepare its blind reading",
    )
    s.add_argument("candidate", type=Path)
    s.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "inference/robustness/selected-test/predictions.jsonl",
    )
    s.add_argument(
        "--name", required=True, help="Model and decoding or editing configuration"
    )
    s.add_argument(
        "--track",
        required=True,
        choices=("english", "context", "original", "editorial", "target-assisted"),
    )
    s.add_argument("--split", choices=("quick", "dev"), default="quick")
    s.add_argument("--output", type=Path, required=True)
    s = cmd.add_parser("read-score")
    s.add_argument("folder", type=Path)
    s.add_argument("ratings", type=Path)
    s.add_argument("--output", type=Path)
    s = cmd.add_parser("audit-training")
    s.add_argument("folder", type=Path)
    s.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.cmd == "audit-training":
        result = audit_training(args.folder)
    elif args.cmd == "read-score":
        result = read_scores(args.folder, args.ratings)
    else:
        panel = Panel(args.split, references=args.cmd != "inputs")
        if args.cmd == "inputs":
            export_inputs(panel, args.track, args.output)
            return
        if args.cmd == "review":
            make_review(
                panel,
                panel.predictions(args.baseline),
                panel.predictions(args.candidate),
                args.output,
                args.seed,
            )
            return
        if args.cmd == "experiment":
            if args.output.exists():
                raise ValueError(f"Choose a new experiment directory: {args.output}")
            incumbent, candidate = (
                panel.predictions(args.baseline),
                panel.predictions(args.candidate),
            )
            stats = scores(panel, candidate[0])
            comparison = paired(scores(panel, incumbent[0]), stats)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=args.output.parent) as tmp:
                run = Path(tmp) / "run"
                dump(
                    run / "score.json",
                    {
                        "version": VERSION,
                        "manifest_sha256": digest(BENCH / "manifest.json"),
                        "name": args.name,
                        "track": args.track,
                        "split": args.split,
                        "predictions": candidate[1],
                        **stats,
                    },
                )
                dump(
                    run / "comparison.json",
                    {"baseline": incumbent[1], "candidate": candidate[1], **comparison},
                )
                write_rows(
                    run / "translations.jsonl",
                    ({"id": v, "translation": candidate[0][v]} for v in panel.ids),
                )
                if args.split == "dev":
                    make_review(panel, incumbent, candidate, run / "reading", None)
                run.rename(args.output)
            print(
                f"{args.name}: {stats['balanced_chrf']:.2f} balanced chrF++, "
                f"{comparison['balanced_delta']:+.2f} vs incumbent ({args.output})"
            )
            return
        result = {
            "version": VERSION,
            "split": args.split,
            "source_sha256": panel.info["input_sha256"],
        }
        if args.cmd == "score":
            outputs, metadata = panel.predictions(args.predictions)
            result.update(predictions=metadata, **scores(panel, outputs))
        else:
            a, b = panel.predictions(args.baseline), panel.predictions(args.candidate)
            result.update(
                baseline=a[1],
                candidate=b[1],
                **paired(scores(panel, a[0]), scores(panel, b[0])),
            )
    if args.output:
        dump(args.output, result)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
