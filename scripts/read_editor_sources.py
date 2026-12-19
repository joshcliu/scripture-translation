"""Read the selected public English notes and Life-study paragraphs, verifying text hashes."""

from functools import lru_cache
from hashlib import sha256
import html
import json
from pathlib import Path
import re
from urllib.parse import urldefrag
from urllib.request import Request, urlopen


def plain(fragment):
    return " ".join(html.unescape(re.sub("<[^>]*>", "", fragment)).split())


@lru_cache(maxsize=32)
def page(url):
    request = Request(url, headers={"User-Agent": "ScriptureTranslationResearch/1.0"})
    with urlopen(request, timeout=30) as response:
        return response.read().decode()


def excerpt(text):
    # Keep the first 90 words at most; end at the last sentence boundary when available.
    words = text.split()
    if len(words) <= 90:
        return text
    start = " ".join(words[:90])
    ends = list(re.finditer(r'[.!?][”"]?(?=\s|$)', start))
    return start[: ends[-1].end()] if ends else start + " …"


def read_excerpts(cards):
    result = {}
    for vid, card in cards.items():
        url, anchor = urldefrag(card["note_url"])
        item = re.search(
            r'<li class="jNote" data-anchor="' + re.escape(anchor) + '">(.*?)</li>',
            page(url),
            re.S,
        )
        body = (
            re.search(r'<div class="text">(.*?)</div>', item[1], re.S) if item else None
        )
        if body is None:
            raise ValueError(f"Missing note for {vid}")
        paragraphs = re.findall(r"<p\b[^>]*>(.*?)</p>", page(card["study_url"]), re.S)
        note, study = (
            excerpt(plain(body[1])),
            excerpt(plain(paragraphs[card["study_paragraph"]])),
        )
        for name, text in (("note", note), ("study", study)):
            if sha256(text.encode()).hexdigest() != card[name + "_excerpt_sha256"]:
                raise ValueError(f"Source text changed for {vid}/{name}")
        result[vid] = {"note": note, "study": study}
    return result


if __name__ == "__main__":
    cards = json.loads(Path("inference/editor_context/evidence.json").read_text())
    output = Path("results/editor-context/excerpts.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(read_excerpts(cards), ensure_ascii=False, indent=2))
