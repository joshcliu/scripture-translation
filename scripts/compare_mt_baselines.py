"""Compare general English–Spanish translators with archived scripture-tuned outputs."""

import argparse
from hashlib import sha256
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.wording_decisions import STUDY, read, write_json
from scripts.run_source_revision import chat_batch, translation_prompt

BASE = Path("inference/mt_baselines")
WORK = Path("results/mt-baselines")
OPUS = "Helsinki-NLP/opus-mt-en-es"
REVISION = "5bc4493d463cf000c1f0b50f8d56886a392ed4ab"
READ_ARMS = ("google", "opus", "gemma", "editor")


def generate_gemma():
    WORK.mkdir(parents=True, exist_ok=True)
    tasks = {
        r["id"]: "Translate the following English Bible verse into Spanish. "
        "Return only the Spanish translation.\n\nEnglish: "
        + r["english"]
        + "\n\nSpanish:"
        for r in read(STUDY / "panel.json")
    }
    results = chat_batch(
        tasks, WORK / "gemma-general.json", "gemma-31b", 5, context_per_slot=4096
    )
    write_json(BASE / "gemma.json", {v: r["text"] for v, r in results.items()})


def swap_drafts():
    rows = read(STUDY / "panel.json")
    google = read(BASE / "google.json")
    qwen = read(STUDY / "qwen-common.json")
    tasks = {}
    for r in rows:
        v = r["id"]
        for name, draft in (
            ("google_editor", google[v]),
            ("qwen_editor", qwen["bare/" + v]["text"]),
        ):
            tasks[name + "/" + v] = translation_prompt(r, True, False, draft)
    WORK.mkdir(parents=True, exist_ok=True)
    outputs = chat_batch(
        tasks, WORK / "swap-cache.json", "gemma-31b", 5, context_per_slot=4096
    )
    write_json(BASE / "swap.json", {k: r["text"] for k, r in outputs.items()})


def generate_opus(path):
    import torch
    from transformers import MarianMTModel, MarianTokenizer

    kwargs = {"revision": REVISION} if path is None else {"local_files_only": True}
    src = str(path) if path else OPUS
    tok = MarianTokenizer.from_pretrained(src, **kwargs)
    model = MarianMTModel.from_pretrained(src, **kwargs).eval()
    torch.set_num_threads(4)
    rows = read(STUDY / "panel.json")
    outputs = {}
    with torch.inference_mode():
        for i in range(0, len(rows), 8):
            batch = rows[i : i + 8]
            x = tok([r["english"] for r in batch], padding=True, return_tensors="pt")
            y = model.generate(**x, num_beams=4, do_sample=False, max_new_tokens=256)
            texts = tok.batch_decode(
                y, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            for r, ids, t in zip(batch, y, texts, strict=True):
                if not t.strip() or ids.tolist()[1:].index(tok.eos_token_id) >= 255:
                    raise ValueError(f"Empty or truncated translation: {r['id']}")
                outputs[r["id"]] = t.strip()
    write_json(BASE / "opus.json", outputs)


def load_panel(*, swap=False):
    manifest = read(BASE / "manifest.json")
    for path, key in (
        (STUDY / "panel.json", "source_panel_sha256"),
        (BASE / "references.json", "published_spanish_sha256"),
        (STUDY / "reading-ids.json", "reading_ids_sha256"),
    ):
        if sha256(path.read_bytes()).hexdigest() != manifest[key]:
            raise ValueError(f"Frozen input changed: {path}")
    refs = read(BASE / "references.json")
    rows = read(STUDY / "panel.json")
    for row in rows:
        row["reference"] = refs[row["id"]]
    ids = {r["id"] for r in rows}
    assert len(ids) == len(rows) == 96 and set(refs) == ids
    systems = {n: read(BASE / (n + ".json")) for n in ("google", "opus", "gemma")}
    raw = read(STUDY / "qwen-common.json")
    editors = read(STUDY / "gemma-edit.json")
    systems["draft"] = {v: raw["bare/" + v]["text"] for v in ids}
    for arm, mode in (
        ("editor", "baseline"),
        ("choose", "bare"),
        ("consult", "evidence"),
    ):
        systems[arm] = {v: editors[mode + "/" + v]["text"] for v in ids}
    if swap:
        edited = read(BASE / "swap.json")
        for n in ("qwen_editor", "google_editor"):
            systems[n] = {v: edited[n + "/" + v] for v in ids}
    for name, outputs in systems.items():
        if set(outputs) != ids or any(not t.strip() for t in outputs.values()):
            raise ValueError(f"Incomplete outputs for {name}")
    return rows, systems


def ballot(swap=False):
    arms = ("google_editor", "qwen_editor") if swap else READ_ARMS
    prefix = "swap-" if swap else ""
    rows, systems = load_panel(swap=swap)
    selected = read(STUDY / "reading-ids.json")
    boxes, keys = {}, {}
    for r in rows:
        v = r["id"]
        if v not in selected:
            continue
        variants = sorted({systems[n][v] for n in arms})
        random.Random(prefix + "mt-blind-131/" + v).shuffle(variants)
        labels = dict(zip("ABCD", variants))
        keys[v] = {
            n: next(k for k, t in labels.items() if t == systems[n][v]) for n in arms
        }
        boxes[v] = {
            k: r[k] for k in ("english", "original", "before", "after", "reference")
        }
        boxes[v]["candidates"] = labels
    write_json(BASE / (prefix + "ballot.json"), boxes)
    write_json(BASE / (prefix + "key.json"), keys)


def scores():
    import numpy as np
    from sacrebleu.metrics import CHRF
    from scripts.score_source_revision import edits

    rows, systems = load_panel(swap=True)
    metric = CHRF(word_order=2)
    totals, samples = {}, {}
    chapters = list(dict.fromkeys(r["id"].rsplit("_", 1)[0] for r in rows))
    idx = np.array([chapters.index(r["id"].rsplit("_", 1)[0]) for r in rows])
    rng = np.random.default_rng(5209)
    groups = []
    for lang in ("hebrew", "greek"):
        group = sorted({i for i, r in zip(idx, rows) if r["language"] == lang})
        groups.append(rng.choice(group, size=(3000, len(group))))
    draws = np.concatenate(groups, axis=1)
    ref = [r["reference"] for r in rows]
    for n, outputs in systems.items():
        texts = [outputs[r["id"]] for r in rows]
        ne, nw = np.asarray([edits(t, r) for t, r in zip(texts, ref)]).sum(axis=0)
        totals[n] = dict(
            n=len(texts),
            chrf=metric.corpus_score(texts, [ref]).score,
            edits_per_100=100 * float(ne) / nw.item(),
            exact=sum(t == r for t, r in zip(texts, ref)),
        )
        stats = np.asarray(metric._extract_corpus_statistics(texts, [ref]))
        by_chapter = np.zeros((len(chapters), stats.shape[1]), dtype=np.int64)
        np.add.at(by_chapter, idx, stats)
        samples[n] = np.array(
            [
                metric._compute_score_from_stats(s.tolist()).score
                for s in by_chapter[draws].sum(axis=1)
            ]
        )
    subsets = {
        "OT": [i for i, r in enumerate(rows) if r["language"] == "hebrew"],
        "NT": [i for i, r in enumerate(rows) if r["language"] == "greek"],
        "excluding_leviticus_2": [
            i for i, r in enumerate(rows) if not r["id"].startswith("leviticus_2_")
        ],
    }
    subsets.update(
        {c: [i for i, v in enumerate(idx) if v == j] for j, c in enumerate(chapters)}
    )
    by_subset = {
        g: {
            n: metric.corpus_score(
                [outputs[rows[i]["id"]] for i in indices], [[ref[i] for i in indices]]
            ).score
            for n, outputs in systems.items()
        }
        for g, indices in subsets.items()
    }
    gaps = {
        n: dict(
            delta=totals["editor"]["chrf"] - totals[n]["chrf"],
            interval=np.percentile(
                samples["editor"] - samples[n], [2.5, 97.5]
            ).tolist(),
        )
        for n in ("google", "opus", "gemma", "draft")
    }
    write_json(
        BASE / "scores.json",
        dict(
            systems=totals,
            by_subset=by_subset,
            paired_swap_chrf=dict(
                qwen_minus_google=totals["qwen_editor"]["chrf"]
                - totals["google_editor"]["chrf"],
                interval=np.percentile(
                    samples["qwen_editor"] - samples["google_editor"], [2.5, 97.5]
                ).tolist(),
                archived_qwen_rerun_changed=sum(
                    systems["qwen_editor"][v] != systems["editor"][v]
                    for v in systems["editor"]
                ),
            ),
            editor_chrf_advantage=gaps,
            signature=str(metric.get_signature()),
        ),
    )


def reading(swap=False):
    from scripts.score_wording_decisions import paired, resample

    arms = ("google_editor", "qwen_editor") if swap else READ_ARMS
    editor = arms[-1]
    prefix = "swap-" if swap else ""
    boxes, keys, ratings = [
        read(BASE / (prefix + s + ".json")) for s in ("ballot", "key", "reading")
    ]
    assert (
        set(boxes) == set(keys) == set(ratings) == set(read(STUDY / "reading-ids.json"))
    )
    err, rank = ({n: {} for n in arms} for _ in range(2))
    for v, r in ratings.items():
        tiers = r["voice_tiers"]
        errors = r["errors"]
        assert sorted("".join(tiers) + "".join(errors)) == sorted(
            boxes[v]["candidates"]
        ) and all(errors.values())
        for n, tag in keys[v].items():
            err[n][v] = tag in errors
            rank[n][v] = next((i for i, t in enumerate(tiers) if tag in t), None)
    details = {}
    for n in arms[:-1]:
        voice = [
            rank[n][v] - rank[editor][v]
            for v in boxes
            if not (err[n][v] or err[editor][v])
        ]
        change = {v: int(err[editor][v]) - int(err[n][v]) for v in boxes}
        details[n] = dict(
            **paired(err[n], err[editor]),
            error_change_pp_interval=resample(change),
            editor_voice_wins=sum(x > 0 for x in voice),
            editor_voice_losses=sum(x < 0 for x in voice),
            voice_ties=voice.count(0),
        )
    write_json(
        BASE / (prefix + "reading-scores.json"),
        dict(
            errors={n: sum(v.values()) for n, v in err.items()},
            paired_against_editor=details,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=(
            "gemma",
            "opus",
            "ballot",
            "score",
            "reading",
            "swap",
            "swap-ballot",
            "swap-reading",
        ),
    )
    p.add_argument(
        "--opus-path", type=Path, help="Verified local copy of the pinned model"
    )
    args = p.parse_args()
    if args.stage == "opus":
        generate_opus(args.opus_path)
    else:
        {
            "gemma": generate_gemma,
            "swap": swap_drafts,
            "swap-ballot": lambda: ballot(True),
            "swap-reading": lambda: reading(True),
            "ballot": ballot,
            "score": scores,
            "reading": reading,
        }[args.stage]()
