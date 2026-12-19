from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import warnings

from .data_pipeline import build_instruction, render_prompt
from .full_model import FullBibleTranslator
from .model_loader import load_model
from .passage_sft import LANGUAGES, marked_prompt, parallel_prompt, passage_prompt
from .translation_memory import (
    DATA,
    TrainingMemory,
    glossary_prompt,
    matching_terms,
    with_examples,
    word_pattern,
)
from .terminology import apply_terminology


def build_prompt(text: str, mode: str, target_lang: str) -> str:
    return render_prompt(build_instruction(mode, target_lang), text)


@lru_cache(maxsize=1)
def _full_translator(checkpoint: str) -> FullBibleTranslator:
    return FullBibleTranslator(checkpoint)


@lru_cache(maxsize=1)
def _training_memory(directory=None):
    return TrainingMemory(Path(directory) if directory else DATA)


def _generate_with_context(
    translator, passage, language, marked, before, after, examples, terms, original=None
):
    def generate(target):
        if translator.prompt_format == "parallel":
            prompt = parallel_prompt(target[0], language)
        elif marked:
            prompt = marked_prompt(
                target[0], before, after, language, original=original
            )
        else:
            prompt = passage_prompt(target, language)
        prompt = glossary_prompt(with_examples(prompt, examples), terms)
        return translator.generate([passage], language, prompts=[prompt])[0]

    first = generate(passage)
    if not marked or not terms:
        return first
    names = {
        en: es
        for en, es in terms.items()
        if en.isalpha() and es.isalpha() and en.istitle() and es.istitle()
    }
    missing = {
        en: es for en, es in names.items() if not word_pattern(es).search(first.text)
    }
    if not missing:
        return first
    # Retry the single marked source with the supplied spelling. Surrounding verses
    # and the examples remain in their original wording.
    source = passage[0]
    for en, es in missing.items():
        source = word_pattern(en).sub(lambda _: es, source)
    retry = generate([source])
    if (
        retry.stop != "token_limit"
        and len(retry.text.splitlines()) == 1
        and all(word_pattern(es).search(retry.text) for es in names.values())
    ):
        return retry
    warnings.warn("Check the supplied name spelling in the translation.", stacklevel=3)
    return first


def translate(
    text: str,
    mode: str,
    target_lang: str,
    checkpoint: str | None = None,
    retrieval: bool = False,
    glossary: str | None = None,
    original: tuple[str, str] | None = None,
    retrieval_data: str | None = None,
) -> str:
    if original is not None and not (
        checkpoint and mode == "bible" and target_lang.lower() == "es"
    ):
        raise ValueError(
            "Aligned Hebrew or Greek requires a full Spanish Bible checkpoint"
        )
    if retrieval_data and not retrieval:
        raise ValueError("A retrieval data directory requires retrieval")
    if (retrieval or glossary) and (
        not checkpoint or target_lang.lower() != "es" or mode != "bible"
    ):
        raise ValueError(
            "Retrieval and glossary hints require a full Spanish Bible checkpoint"
        )
    if checkpoint:
        if mode != "bible" or target_lang.lower() not in LANGUAGES:
            raise ValueError("The Bible checkpoint accepts es, zh-Hant, or ja")
        verses = [line.strip() for line in text.splitlines() if line.strip()]
        if not verses:
            raise ValueError("Expected at least one English verse")
        translator = _full_translator(checkpoint)
        if (original is not None) != (translator.prompt_format == "marked-original"):
            raise ValueError(
                "Supply aligned Hebrew or Greek when using a marked-original checkpoint"
            )
        originals = []
        if original is not None:
            source_language, source = original
            originals = [
                (source_language, line.strip()) for line in source.strip().splitlines()
            ]
            if len(originals) != len(verses) or any(not line for _, line in originals):
                raise ValueError("Supply one aligned original verse per English verse")
        translations = []
        marked = translator.prompt_format in ("marked", "marked-original")
        step = 1 if marked or translator.prompt_format == "parallel" else 3
        language = LANGUAGES[target_lang.lower()]
        for start in range(0, len(verses), step):
            passage = verses[start : start + step]
            if marked or retrieval or glossary:
                before = verses[start - 1] if start else ""
                after = verses[start + 1] if start + 1 < len(verses) else ""
                examples = (
                    _training_memory(retrieval_data).examples(passage)
                    if retrieval
                    else []
                )
                result = _generate_with_context(
                    translator,
                    passage,
                    language,
                    marked,
                    before,
                    after,
                    examples,
                    matching_terms(passage, glossary),
                    originals[start] if originals else None,
                )
            else:
                result = translator.generate([passage], language)[0]
            if result.stop == "token_limit":
                warnings.warn("Translation reached the generation limit", stacklevel=2)
            count = sum(bool(line.strip()) for line in result.text.splitlines())
            if count != len(passage):
                warnings.warn(
                    f"Input verses {start + 1}–{start + len(passage)} produced {count} "
                    f"translation lines. Check verse alignment.",
                    stacklevel=2,
                )
            translations.append(result.text)
        return "\n".join(translations)
    model = load_model(mode)
    prompt = build_prompt(text=text, mode=mode, target_lang=target_lang)
    generated = model.translate(
        prompt=prompt, source_text=text, target_lang=target_lang
    )
    return apply_terminology(generated, mode=mode)
