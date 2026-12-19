"""Run the frozen Spanish evaluator, original-language drafting and editorial ablations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.passage_sft import marked_prompt
from project.translation_memory import with_examples
from scripts.benchmark_model_sizes import http_json, serve, write_json

BASE = Path("inference/source_revision")
RUN = Path("runs/model-scale-01")
SUITES = {
    "draft-en": (False, False, None),
    "draft-original": (True, False, None),
    "revise-en": (False, False, "draft-en"),
    "revise-original": (True, False, "draft-original"),
    "revise-three": (True, True, "draft-original"),
    "direct-original": (True, False, None),
    "direct-three": (True, True, None),
}
VERDICT = """Check whether the Spanish candidate faithfully expresses the entire target verse.
Use the English, original text and published Spanish as evidence. A consequential error changes
an actor, action, referent, number of people, logical relation, negation, or scope, or adds or
omits meaningful content. A compatible synonym, reordering, accent, typography, style difference,
or a grammatical pronoun implicit in Spanish can preserve meaning. Decide whether a concrete
consequential difference exists. Return only JSON with error (true/false)."""
SCHEMA = {
    "type": "object",
    "properties": {"error": {"type": "boolean"}},
    "required": ["error"],
    "additionalProperties": False,
}


def judge_prompt(row, candidate):
    return (
        VERDICT
        + "\n"
        + json.dumps(
            {
                "english": row["english"],
                row["language"]: row["original"],
                "published_spanish": row["reference"],
                "candidate_spanish": candidate,
            },
            ensure_ascii=False,
        )
    )


def translation_prompt(row, original, comparator, draft=None):
    instruction = marked_prompt(row["english"], row["before"], row["after"])
    materials = []
    if original:
        materials.append(
            f"Original {row['language'].title()} of the marked verse: {row['original']}"
        )
    if comparator:
        materials.append(
            "Independent historical Spanish rendering (Reina-Valera 1909), for consultation: "
            + row["comparator"]
        )
    if draft is not None:
        materials.append("Spanish draft for editorial review: " + draft)
        materials.append(
            "Correct consequential errors and improve Recovery Version diction where justified. "
            "Preserve good wording, repetition and verse boundaries. Return only the final verse."
        )
    if materials:
        instruction = (
            instruction.removesuffix("Spanish:") + "\n".join(materials) + "\n\nSpanish:"
        )
    return with_examples(instruction, row["examples"])


def chat_batch(
    tasks,
    path,
    model_name,
    slots,
    judge=False,
    schema=None,
    context_per_slot=2048,
    max_tokens=None,
):
    manifest = json.loads(Path("inference/model_sizes/models.json").read_text())[
        "models"
    ][model_name]
    identity = [tasks, manifest["sha256"], judge]
    if context_per_slot != 2048:
        identity.append(context_per_slot)
    if schema:
        identity.append(schema)
    if max_tokens is not None:
        identity.append({"max_tokens": max_tokens})
    digest = sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()
    saved = (
        json.loads(path.read_text())
        if path.exists()
        else {"digest": digest, "outputs": {}}
    )
    if saved["digest"] != digest:
        raise ValueError(f"Prompt/weights mismatch in {path}")
    outputs = saved["outputs"]
    pending = [k for k in tasks if k not in outputs]
    if not pending:
        return outputs
    random.Random(803).shuffle(pending)
    with serve(
        RUN / "runtime/launch-server",
        RUN / "weights" / model_name / manifest["file"],
        slots,
        path.parent / (path.stem + ".log"),
        context_per_slot=context_per_slot,
    ) as (url, key):

        def infer(k):
            body = dict(
                model="translator",
                messages=[{"role": "user", "content": tasks[k]}],
                temperature=0,
                seed=61206,
                max_tokens=max_tokens or (384 if schema else (192 if judge else 256)),
                chat_template_kwargs={"enable_thinking": False},
            )
            if judge or schema:
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "verdict",
                        "strict": True,
                        "schema": schema or SCHEMA,
                    },
                }
            response = http_json(url + "/v1/chat/completions", key, body)
            choice = response["choices"][0]
            text = choice["message"]["content"].strip()
            if judge:
                verdict = json.loads(text)
                if (
                    type(verdict["error"]) is not bool
                    or choice["finish_reason"] == "length"
                ):
                    raise ValueError(f"Invalid verdict for {k}")
                return k, verdict
            result = {"text": text, "stop": choice["finish_reason"]}
            if context_per_slot != 2048:
                n = response["usage"]["prompt_tokens"]
                if (
                    n + body["max_tokens"] > context_per_slot
                    or not text
                    or result["stop"] != "stop"
                ):
                    raise ValueError(
                        f"Incomplete generation or insufficient context for {k}"
                    )
                result["prompt_tokens"] = n
            return k, result

        with ThreadPoolExecutor(max_workers=slots) as pool:
            for start in range(0, len(pending), slots):
                outputs.update(pool.map(infer, pending[start : start + slots]))
                write_json(path, saved)
                print(path.stem, len(outputs), "/", len(tasks), flush=True)
    return outputs


def native_drafts(panel, output):
    from project.full_model import FullBibleTranslator

    model = FullBibleTranslator("runs/marked-01/step-823")
    results = {}
    for arm in ("draft-en", "draft-original"):
        orig, comp, _ = SUITES[arm]
        for i in range(0, len(panel), 8):
            batch = panel[i : i + 8]
            values = model.generate(
                [[r["english"]] for r in batch],
                prompts=[translation_prompt(r, orig, comp) for r in batch],
            )
            for row, val in zip(batch, values):
                results[f"{arm}/{row['id']}"] = {"text": val.text, "stop": val.stop}
    write_json(output / "drafts.json", results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["calibrate", "draft", "editor", "evaluate"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--slots", type=int, default=8)
    args = p.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    panel = json.loads((BASE / "panel.json").read_text())
    if args.stage == "calibrate":
        cases = json.loads((BASE / "calibration.json").read_text())
        tasks = {
            r["id"] + "/" + r["condition"]: judge_prompt(r, r["text"]) for r in cases
        }
        chat_batch(
            tasks,
            output / "calibration-verdicts.json",
            "qwen-4b",
            args.slots,
            judge=True,
        )
        return
    if args.stage == "draft":
        native_drafts(panel, output)
        return
    drafts = json.loads((output / "drafts.json").read_text())
    if args.stage == "editor":
        tasks = {}
        for arm, (orig, comp, parent) in SUITES.items():
            if arm.startswith("draft-"):
                continue
            for row in panel:
                k = row["id"]
                draft = drafts[f"{parent}/{k}"]["text"] if parent else None
                tasks[f"{arm}/{k}"] = translation_prompt(row, orig, comp, draft)
        chat_batch(tasks, output / "editor.json", "gemma-31b", args.slots)
        return
    edited = json.loads((output / "editor.json").read_text())["outputs"]
    outputs = {**drafts, **edited}
    prompts, lookup = {}, {}
    for row in panel:
        for arm in SUITES:
            k = f"{arm}/{row['id']}"
            prompt = judge_prompt(row, outputs[k]["text"])
            digest = sha256(prompt.encode()).hexdigest()
            prompts[digest] = prompt
            lookup[k] = digest
    result = chat_batch(
        prompts, output / "judge-cache.json", "qwen-4b", args.slots, judge=True
    )
    write_json(output / "verdicts.json", {k: result[v] for k, v in lookup.items()})


if __name__ == "__main__":
    main()
