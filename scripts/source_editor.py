"""Create an auditable, localized Spanish edit or a referral for a bilingual reader."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.translation_memory import with_examples
from scripts.benchmark_model_sizes import write_json
from scripts.run_source_revision import BASE, chat_batch, judge_prompt

FIELDS = {
    "decision": {"type": "string", "enum": ["keep", "edit", "refer"]},
    "source_quote": {"type": "string"},
    "draft_span": {"type": "string"},
    "replacement": {"type": "string"},
    "reason": {"type": "string"},
}
SCHEMA = {
    "type": "object",
    "properties": FIELDS,
    "required": list(FIELDS),
    "additionalProperties": False,
}
INSTRUCTION = """You are a bilingual scripture editor. Read the original verse first, then the
English Recovery Version for the edition's choices. Consult the historical Spanish for another
reading. Preserve defensible alternatives. Keep the draft if faithful. If one local change is
well supported, give one edit with an exact, short quote from the Hebrew/Greek or English, the
exact draft span, and a replacement. If the textual witnesses conflict in meaning, you would
depart from the English edition, or several significant fixes are needed, refer the verse to a
human reader. Write a brief reason (at most 16 words). For keep or refer, use empty edit fields.
Return JSON only."""


def disposition(row, draft, proposal):
    result = {
        "text": draft,
        "disposition": "refer",
        "validation": "",
        "proposal": proposal,
    }
    if proposal["stop"] == "length":
        result["validation"] = "truncated"
        return result
    try:
        card = json.loads(proposal["text"])
    except ValueError:
        result["validation"] = "invalid JSON"
        return result
    if not isinstance(card, dict) or any(
        not isinstance(card.get(k), str) for k in FIELDS
    ):
        result["validation"] = "invalid fields"
        return result
    result["proposal"] = card
    if not card["reason"].strip():
        result["validation"] = "missing reason"
        return result
    if card["decision"] in ("keep", "refer"):
        result["disposition"] = card["decision"]
        return result
    quote, old, new = card["source_quote"], card["draft_span"], card["replacement"]
    if (
        card["decision"] != "edit"
        or not quote.strip()
        or not any(quote in row[k] for k in ("original", "english"))
    ):
        result["validation"] = "untraceable evidence"
    elif (
        not old.strip()
        or draft.count(old) != 1
        or old == new
        or not draft.replace(old, new).strip()
    ):
        result["validation"] = "invalid replacement"
    else:
        result.update(text=draft.replace(old, new, 1), disposition="edit")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["propose", "evaluate"])
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    panel = json.loads((BASE / "panel.json").read_text())
    drafts = json.loads((args.output / "drafts.json").read_text())
    cards_path = args.output / "decision-cards.json"
    if args.stage == "evaluate":
        cards = json.loads(cards_path.read_text())
        tasks = {r["id"]: judge_prompt(r, cards[r["id"]]["text"]) for r in panel}
        chat_batch(
            tasks, args.output / "decision-verdicts.json", "qwen-4b", 8, judge=True
        )
        return
    tasks = {}
    for r in panel:
        evidence = {
            key: r[key]
            for key in (
                "language",
                "original",
                "english",
                "before",
                "after",
                "comparator",
            )
        }
        evidence["draft"] = drafts["draft-original/" + r["id"]]["text"]
        tasks[r["id"]] = with_examples(
            INSTRUCTION + "\n" + json.dumps(evidence, ensure_ascii=False), r["examples"]
        )
    proposals = chat_batch(
        tasks, args.output / "proposals.json", "gemma-31b", 8, schema=SCHEMA
    )
    write_json(
        cards_path,
        {
            r["id"]: disposition(
                r, drafts["draft-original/" + r["id"]]["text"], proposals[r["id"]]
            )
            for r in panel
        },
    )


if __name__ == "__main__":
    main()
