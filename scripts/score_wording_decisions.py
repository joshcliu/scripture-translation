"""Assemble anonymous readings and score the wording, editor and full-SFT experiments."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.wording_decisions import (
    DATA,
    OUT,
    STUDY,
    CHAPTERS,
    chapter,
    read,
    read_split,
    write_json,
)
from scripts.run_source_revision import judge_prompt, chat_batch

ARMS = [
    "draft",
    "editor",
    "choose",
    "consult",
    "ordinary",
    "ordinary+note",
    "choices",
    "choices+note",
    "practice",
    "practice+note",
]
PAIRS = [
    ("draft", "editor"),
    ("editor", "choose"),
    ("choose", "consult"),
    ("editor", "consult"),
    ("ordinary", "choices"),
    ("ordinary+note", "choices+note"),
    ("choices", "practice"),
    ("choices+note", "practice+note"),
    ("ordinary", "practice"),
    ("ordinary+note", "practice+note"),
    ("ordinary", "ordinary+note"),
    ("practice", "practice+note"),
]


def reading_ids():
    rows = read(STUDY / "panel.json")
    rand = random.Random(32481)
    chosen = []
    for c in CHAPTERS:
        for equiv, n in [(False, 4), (True, 2)]:
            pool = [
                r["id"]
                for r in rows
                if chapter(r["id"]) == c and (r["primary_key"] == "C") == equiv
            ]
            chosen.extend(rand.sample(pool, n))
    return sorted(
        chosen, key=lambda v: (CHAPTERS.index(chapter(v)), int(v.split("_")[-1]))
    )


def candidates():
    rows = read(STUDY / "panel.json")
    raw = read(STUDY / "qwen-common.json")
    edited = read(STUDY / "gemma-edit.json")
    q = {
        a: read(STUDY / f"qwen-{a}.json") for a in ("ordinary", "choices", "decisions")
    }
    vals = {}
    for r in rows:
        v = r["id"]
        vals[v] = dict(
            draft=raw["bare/" + v],
            editor=edited["baseline/" + v],
            choose=edited["bare/" + v],
            consult=edited["evidence/" + v],
        )
        for a, b in [
            ("ordinary", "ordinary"),
            ("choices", "choices"),
            ("practice", "decisions"),
        ]:
            for mode, suffix in (("bare", ""), ("evidence", "+note")):
                vals[v][a + suffix] = q[b][mode + "/" + v]
    return vals


def ballot():
    vals = candidates()
    refs = {r["id"]: r["output"] for r in read_split(DATA, "test")}
    ids = reading_ids()
    boxes = {}
    key = {}
    for r in read(STUDY / "panel.json"):
        v = r["id"]
        if v not in ids:
            continue
        texts = sorted(set(x["text"] for x in vals[v].values()))
        random.Random("wording-read-380/" + v).shuffle(texts)
        labels = {t: chr(ord("A") + i) for i, t in enumerate(texts)}
        boxes[v] = {
            k: r[k]
            for k in (
                "english",
                "original",
                "language",
                "before",
                "after",
                "options",
                "primary_key",
            )
        }
        boxes[v].update(
            reference=refs[v], candidates={tag: t for t, tag in labels.items()}
        )
        key[v] = {arm: labels[answer["text"]] for arm, answer in vals[v].items()}
    write_json(STUDY / "blind-ballot.json", boxes)
    write_json(STUDY / "blind-key.json", key)


def judge(shard, shards):
    vals = candidates()
    prompts = {}
    keys = {}
    refs = {r["id"]: r["output"] for r in read_split(DATA, "test")}
    for r in read(STUDY / "panel.json"):
        v = r["id"]
        for arm, candidate in vals[v].items():
            p = judge_prompt(dict(r, reference=refs[v]), candidate["text"])
            h = sha256(p.encode()).hexdigest()
            keys[f"{arm}/{v}"] = h
            prompts[h] = p
    answers = {}
    for i in range(shards):
        if shard is not None and i != shard:
            continue
        size = {h: p for h, p in prompts.items() if int(h[:8], 16) % shards == i}
        output = OUT / f"flags-{i}-of-{shards}.json"
        if shard is None and set(read(output)["outputs"]) != set(size):
            raise ValueError("Partial judge shard")
        answers.update(chat_batch(size, output, "qwen-4b", 8, judge=True))
    if shard is None:
        write_json(
            STUDY / "flags.json", {k: answers[h]["error"] for k, h in keys.items()}
        )


def paired(v1, v2):
    return {
        "corrected": sum(v1[k] and not v2[k] for k in v1),
        "introduced": sum(v2[k] and not v1[k] for k in v1),
        "different": sum(v1[k] != v2[k] for k in v1),
        "n": len(v1),
    }


def resample(delta):
    import numpy as np

    by = {c: [d for v, d in delta.items() if chapter(v) == c] for c in CHAPTERS}
    draws = np.random.default_rng(402)
    sums = np.zeros(4000)
    sizes = np.zeros(4000)
    for group in (CHAPTERS[:4], CHAPTERS[4:]):
        x = np.array([[sum(by[c]), len(by[c])] for c in group])
        v = x[draws.integers(0, len(group), size=(4000, len(group)))].sum(axis=1)
        sums += v[:, 0]
        sizes += v[:, 1]
    return [round(float(y), 3) for y in np.percentile(100 * sums / sizes, [2.5, 97.5])]


def choice_scores():
    systems = {
        "gemma": read(STUDY / "gemma-choice.json"),
        "ordinary": read(STUDY / "qwen-ordinary.json"),
        "choices": read(STUDY / "qwen-choices.json"),
        "practice": read(STUDY / "qwen-decisions.json"),
    }
    panel = read(STUDY / "panel.json")
    scores = {}
    detail = {}
    for name, outputs in systems.items():
        for mode in ("bare", "evidence"):
            arm = f"{name}/{mode}"
            a = Counter()
            detail[arm] = {}
            for r in panel:
                v = r["id"]
                gold = r["primary_key"]
                predictions = []
                for rev in (0, 1):
                    k = f"{mode}/{rev}/{v}"
                    pred = (
                        json.loads(outputs[k]["text"])["choice"]
                        if name == "gemma"
                        else outputs["choice/" + k]["choice"]
                    )
                    predictions.append(
                        ({"A": "B", "B": "A", "C": "C"}[pred]) if rev else pred
                    )
                strict = predictions == [gold, gold]
                detail[arm][v] = strict
                a["n"] += 1
                a["primary_correct"] += predictions[0] == gold
                a["strict_correct"] += strict
                a["order_disagreements"] += predictions[0] != predictions[1]
                a[
                    "both_faithful_correct" if gold == "C" else "one_faithful_correct"
                ] += strict
                a["called_both_primary"] += predictions[0] == "C"
            scores[arm] = dict(a)
    diffs = {}
    for left, right in (
        ("gemma/bare", "gemma/evidence"),
        ("ordinary/bare", "choices/bare"),
        ("choices/bare", "practice/bare"),
        ("ordinary/evidence", "choices/evidence"),
        ("choices/evidence", "practice/evidence"),
        ("ordinary/bare", "practice/bare"),
        ("ordinary/evidence", "practice/evidence"),
        ("practice/bare", "practice/evidence"),
    ):
        changes = {v: int(detail[right][v]) - int(h) for v, h in detail[left].items()}
        diffs[left + " -> " + right] = {
            "gained": sum(x == 1 for x in changes.values()),
            "lost": sum(x == -1 for x in changes.values()),
            "delta_pp_interval": resample(changes),
        }
    return scores, diffs, detail


def report():
    from sacrebleu.metrics import CHRF
    from scripts.score_source_revision import edits

    flags = read(STUDY / "flags.json")
    vals = candidates()
    refs = {r["id"]: r["output"] for r in read_split(DATA, "test")}
    metric = CHRF(word_order=2)
    scores = {}
    by_flags = {}
    for a in ARMS:
        ps = [c[a]["text"] for c in vals.values()]
        rs = [refs[v] for v in vals]
        ed = [edits(t, r) for t, r in zip(ps, rs)]
        by_flags[a] = {v: flags[a + "/" + v] for v in vals}
        scores[a] = {
            "n": len(ps),
            "chrf": metric.corpus_score(ps, [rs]).score,
            "word_edits_per_100": 100 * sum(x for x, _ in ed) / sum(y for _, y in ed),
            "automatic_flags": sum(by_flags[a].values()),
            "exact": sum(t == r for t, r in zip(ps, rs)),
            "stop": dict(Counter(c[a]["stop"] for c in vals.values())),
        }
    transitions = {
        a + " -> " + b: {
            **paired(by_flags[a], by_flags[b]),
            "changed_text": sum(c[a]["text"] != c[b]["text"] for c in vals.values()),
        }
        for a, b in PAIRS
    }
    choices, diffs, _ = choice_scores()
    write_json(
        STUDY / "scores.json",
        {
            "verses": scores,
            "automatic_transitions": transitions,
            "choice": choices,
            "paired_choice": diffs,
        },
    )


def score_reading():
    ballots = read(STUDY / "blind-ballot.json")
    keys = read(STUDY / "blind-key.json")
    ratings = read(STUDY / "blind-reading.json")
    assert set(ratings) == set(ballots) == set(reading_ids())
    errs = {a: {} for a in ARMS}
    focus = {a: {} for a in ARMS}
    voice = {a: {} for a in ARMS}
    for v, b in ballots.items():
        item = ratings[v]
        bad = item["errors"]
        groups = item["voice_tiers"]
        assert sorted("".join(groups) + "".join(bad)) == sorted(b["candidates"]), v
        assert all(
            e["reason"] and e["type"] in ("focus", "other", "both")
            for e in bad.values()
        )
        for a, t in keys[v].items():
            errs[a][v] = t in bad
            focus[a][v] = t in bad and bad[t]["type"] in ("focus", "both")
            voice[a][v] = next((i for i, tier in enumerate(groups) if t in tier), -1)
    pairs = {}
    for a, b in PAIRS:
        eligible = [v for v in ballots if not (errs[a][v] or errs[b][v])]
        d = [voice[a][v] - voice[b][v] for v in eligible]
        changes = {v: int(errs[b][v]) - int(errs[a][v]) for v in ballots}
        pairs[a + " -> " + b] = {
            **paired(errs[a], errs[b]),
            "net_errors_per_100": 100 * sum(changes.values()) / len(changes),
            "delta_pp_interval": resample(changes),
            "voice_wins": sum(x > 0 for x in d),
            "voice_losses": sum(x < 0 for x in d),
            "voice_ties": d.count(0),
        }
    _, _, correct = choice_scores()
    joint = {}
    for system, arm in (
        ("gemma/bare", "choose"),
        ("gemma/evidence", "consult"),
        *(
            (f"{system}/{mode}", system + suffix)
            for system in ("ordinary", "choices", "practice")
            for mode, suffix in (("bare", ""), ("evidence", "+note"))
        ),
    ):
        cells = Counter()
        for v in ballots:
            recognized = "correct_choice" if correct[system][v] else "missed_choice"
            cells[
                recognized + ("/focus_error" if focus[arm][v] else "/focus_faithful")
            ] += 1
            cells[
                recognized + ("/verse_error" if errs[arm][v] else "/verse_faithful")
            ] += 1
        joint[arm] = dict(cells)
    flags = read(STUDY / "flags.json")
    distinct = {}
    for v, arms in keys.items():
        for arm, label in arms.items():
            pair = (errs[arm][v], flags[f"{arm}/{v}"])
            if (v, label) in distinct and distinct[v, label] != pair:
                raise ValueError("Identical Spanish received different judgments")
            distinct[v, label] = pair
    agreement = Counter(
        ("flagged_" if flag else "unflagged_") + ("error" if error else "faithful")
        for error, flag in distinct.values()
    )
    write_json(
        STUDY / "reading-scores.json",
        {
            "errors": {a: sum(e.values()) for a, e in errs.items()},
            "choice_and_verse": joint,
            "independent_flags_on_unique_readings": dict(agreement),
            "focal_errors": {a: sum(e.values()) for a, e in focus.items()},
            "pairs": pairs,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["sample", "ballot", "judge", "score", "reading"])
    p.add_argument("--shard", type=int)
    p.add_argument("--shards", type=int, default=4)
    a = p.parse_args()
    if a.stage == "sample":
        write_json(STUDY / "reading-ids.json", reading_ids())
    elif a.stage == "judge":
        judge(a.shard, a.shards)
    elif a.stage == "ballot":
        ballot()
    elif a.stage == "reading":
        score_reading()
    else:
        report()
