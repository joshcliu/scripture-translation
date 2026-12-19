"""Greedy passage translation with a standalone full-SFT checkpoint."""

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

from .passage_sft import (
    BASE_MODEL,
    BASE_REVISION,
    marked_prompt,
    parallel_prompt,
    passage_prompt,
    translation_chat_prompt,
)


@dataclass
class Translation:
    text: str
    tokens: int
    stop: str


class VerseLineStop:
    """Stop each row at EOS, its final verse newline, or its source-derived budget."""

    def __init__(self, tokenizer, lines, limits, eos_ids=None):
        self.tokenizer = tokenizer
        self.eos_ids = set(eos_ids or [tokenizer.eos_token_id])
        self.lines = list(lines)
        self.limits = limits
        self.pending = [False] * len(lines)
        self.lengths = [0] * len(lines)
        self.reasons = [""] * len(lines)
        self.fragment = lru_cache(maxsize=8192)(
            lambda i: tokenizer.decode([i], clean_up_tokenization_spaces=False)
        )

    def advance(self, last_tokens):
        for i, token in enumerate(last_tokens):
            if self.reasons[i]:
                continue
            self.lengths[i] += 1
            if token in self.eos_ids:
                self.reasons[i] = "eos"
                continue
            fragments = self.fragment(token).split("\n")
            for fragment in fragments[:-1]:
                if self.pending[i] or fragment.strip():
                    self.lines[i] -= 1
                self.pending[i] = False
            self.pending[i] |= bool(fragments[-1].strip())
            if self.lines[i] <= 0:
                self.reasons[i] = "verse_lines"
            elif self.lengths[i] >= self.limits[i]:
                self.reasons[i] = "token_limit"
        return [bool(reason) for reason in self.reasons]

    def __call__(self, input_ids, scores, **kwargs):
        return input_ids.new_tensor(self.advance(input_ids[:, -1].tolist())).bool()


class FullBibleTranslator:
    def __init__(self, checkpoint):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        metadata = Path(checkpoint) / "translation_format.json"
        settings = json.loads(metadata.read_text()) if metadata.is_file() else {}
        self.prompt_format = settings.get("format", "passage")
        self.chat_template = settings.get("chat_template", False)
        if torch.cuda.is_available():
            self.device = "cuda"
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        elif torch.backends.mps.is_available():
            self.device, dtype = "mps", torch.float16
        else:
            self.device, dtype = "cpu", torch.float32
        revision = BASE_REVISION if checkpoint == BASE_MODEL else None
        self.tokenizer = AutoTokenizer.from_pretrained(
            checkpoint, revision=revision, padding_side="left"
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        sharded = settings.get("multi_gpu", False) and torch.cuda.device_count() > 1
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            revision=revision,
            torch_dtype=dtype,
            attn_implementation="sdpa",
            device_map="balanced" if sharded else None,
        ).eval()
        if sharded:
            self.device = self.model.get_input_embeddings().weight.device
        else:
            self.model.to(self.device)

    def generate(
        self, passages: list[list[str]], language="Spanish", *, prompts=None
    ) -> list[Translation]:
        if not passages:
            return []
        if any(not p or any(not v.strip() for v in p) for p in passages):
            raise ValueError("Expected at least one nonempty English verse per passage")
        if prompts is None and self.prompt_format == "marked-original":
            raise ValueError(
                "An original-language checkpoint requires a marked prompt with its aligned Hebrew or Greek"
            )
        if prompts is None and self.prompt_format in ("marked", "parallel"):
            targets, marked = [], []
            for passage in passages:
                for index, verse in enumerate(passage):
                    before = passage[index - 1] if index else ""
                    after = passage[index + 1] if index + 1 < len(passage) else ""
                    targets.append([verse])
                    if self.prompt_format == "parallel":
                        marked.append(parallel_prompt(verse, language))
                    else:
                        marked.append(marked_prompt(verse, before, after, language))
            outputs = iter(self.generate(targets, language, prompts=marked))
            results = []
            for passage in passages:
                group = [next(outputs) for _ in passage]
                stop = (
                    "token_limit"
                    if any(r.stop == "token_limit" for r in group)
                    else group[-1].stop
                )
                results.append(
                    Translation(
                        "\n".join(r.text for r in group),
                        sum(r.tokens for r in group),
                        stop,
                    )
                )
            return results
        if prompts is None:
            prompts = [passage_prompt(p, language) for p in passages]
        if len(prompts) != len(passages):
            raise ValueError("Expected one prompt per translation unit")
        tokenizer = self.tokenizer
        if self.chat_template:
            prompts = [translation_chat_prompt(tokenizer, p) for p in prompts]
        inputs = tokenizer(
            prompts,
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(self.device)
        width = inputs.input_ids.shape[1]
        space = self.model.config.max_position_embeddings - width
        if space < 1:
            raise ValueError("Passage exceeds the model context window")
        source = tokenizer(["\n".join(p) for p in passages], add_special_tokens=False)
        limits = [min(space, max(64, 3 * len(s) + 24)) for s in source.input_ids]
        eos = self.model.generation_config.eos_token_id if self.chat_template else None
        eos = eos if isinstance(eos, list) else [eos or tokenizer.eos_token_id]
        stop = VerseLineStop(tokenizer, [len(p) for p in passages], limits, eos)
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max(limits),
                do_sample=False,
                stopping_criteria=[stop],
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos,
            )
        generated = output[:, width:].tolist()
        return [
            Translation(
                tokenizer.decode(
                    ids[:n],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                ).strip(),
                n,
                reason,
            )
            for ids, n, reason in zip(generated, stop.lengths, stop.reasons)
        ]
