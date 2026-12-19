"""Deterministic, reference-backed preference pairs for a Spanish pilot."""

from collections import defaultdict
import hashlib
import json
import re

from .passage_sft import passage_prompt


def reviewed_pairs(path, training):
    index = {r["id"]: r for r in training}
    pairs = []
    seen = set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["preference"] in ("", "tie"):
            continue
        if row["preference"] not in ("A", "B") or row["id"] in seen:
            raise ValueError("Expected one A, B, or tie judgment per training verse")
        source = index.get(row["id"])
        if (
            source is None
            or row["english"] != source["input"]
            or row["published"] != source["output"]
        ):
            raise ValueError("Preference source must match the training split")
        choice = row["preference"]
        chosen, rejected = row[choice], row["B" if choice == "A" else "A"]
        if not chosen.strip() or not rejected.strip() or chosen == rejected:
            raise ValueError("Expected two different, nonempty translations")
        seen.add(row["id"])
        pairs.append(
            dict(
                id=row["id"],
                kind="reviewed",
                prompt=passage_prompt([source["input"]]),
                chosen=chosen,
                rejected=rejected,
            )
        )
    return pairs


def alternatives(row):
    en, es = row["input"], row["output"]
    for english, spanish, changed in (
        ("Spirit of reality", "Espíritu de realidad", "Espíritu de verdad"),
        ("soulish", "anímico", "carnal"),
        ("soul", "alma", "espíritu"),
        ("spirit", "espíritu", "alma"),
        ("bodies", "cuerpos", "vidas"),
    ):
        target = re.compile(r"\b" + spanish + r"\b", re.I)
        if re.search(r"\b" + english + r"\b", en, re.I) and target.search(es):
            yield "terminology", target.sub(changed, es, count=1)
            break
    negative = re.search(r"\bno\s+", es, re.I)
    if negative and re.search(r"\b(not|never|neither|nor)\b", en, re.I):
        yield "negation", es[: negative.start()] + es[negative.end() :]
    lines = es.split(" / ")
    if len(lines) > 1 and len(lines[-1].split()) >= 3:
        yield "omitted_clause", " / ".join(lines[:-1])
        yield "added_clause", es + " / " + lines[-1]
    for english, spanish, wrong in (
        ("Moses", "Moisés", "Aarón"),
        ("Aaron", "Aarón", "Moisés"),
        ("Peter", "Pedro", "Pablo"),
        ("Paul", "Pablo", "Pedro"),
        ("David", "David", "Saúl"),
        ("Saul", "Saúl", "David"),
    ):
        if english in en and spanish in es:
            yield "name", es.replace(spanish, wrong, 1)
            break
    for right, wrong in (
        ("hija mía", "hijo mío"),
        ("hijo mío", "hija mía"),
        ("hermanos", "hermano"),
        ("a vosotros", "a ti"),
        ("a ti", "a vosotros"),
    ):
        pattern = re.compile(r"\b" + right + r"\b", re.I)
        if pattern.search(es):
            yield "address", pattern.sub(wrong, es, count=1)
            break


def make_pairs(rows, per_kind, seed):
    groups = defaultdict(list)
    for row in rows:
        for kind, wrong in alternatives(row):
            priority = hashlib.sha256(f"{seed}:{kind}:{row['id']}".encode()).digest()
            groups[kind].append((priority, row, wrong))
    # A verse can only enter once, even when several perturbations are possible.
    seen, selected = set(), []
    for kind in sorted(groups, key=lambda k: len(groups[k])):
        count = 0
        for _, row, wrong in sorted(groups[kind], key=lambda x: x[0]):
            if row["id"] in seen:
                continue
            selected.append(
                dict(
                    id=row["id"],
                    kind=kind,
                    prompt=passage_prompt([row["input"]]),
                    chosen=row["output"],
                    rejected=wrong,
                )
            )
            seen.add(row["id"])
            count += 1
            if count == per_kind:
                break
    return selected
