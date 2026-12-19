"""Pack Europarl Spanish and bilingual sentences for the matched 5M-token pilot."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
import random
import re
import sys
import tarfile
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.passage_sft import BASE_MODEL, BASE_REVISION
from scripts.build_translation_benchmark import digest, dump

URL = "https://www.statmt.org/europarl/v7/es-en.tgz"
ARCHIVE_SHA = "a545b5be4dc7593aab4db7b07dc9be2a381c31aca5a9a77cf18ff77c4370c473"
NAME = "europarl-v7.es-en."
SEED = 121101
BUDGETS = {"train": 5_000_000, "validation": 50_000}


def read_pairs(archive):
    # Separate streaming readers avoid repeated seeks through the compressed archive.
    with tarfile.open(archive, "r|gz") as eng, tarfile.open(archive, "r|gz") as spa:

        def member(stream, lang):
            for info in stream:
                if info.name == NAME + lang and info.isfile():
                    return stream.extractfile(info)
            raise ValueError(f"Missing {lang} in archive")

        en, es = member(eng, "en"), member(spa, "es")
        for a, b in zip_longest(en, es):
            if a is None or b is None:
                raise ValueError("Europarl language files have different line counts")
            yield tuple(
                unicodedata.normalize("NFC", x.decode("utf-8").strip()) for x in (a, b)
            )


def signature(s):
    return sha256(" ".join(re.findall(r"\w+", s.casefold())).encode()).digest()


def prepare(archive, output):
    from array import array
    import numpy as np
    from transformers import AutoTokenizer

    if digest(archive) != ARCHIVE_SHA:
        raise ValueError("Europarl v7 checksum mismatch")
    if output.exists():
        raise ValueError(f"Choose a fresh corpus directory: {output}")
    tok = AutoTokenizer.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, local_files_only=True
    )
    rng = random.Random(SEED)
    # Deterministic reservoir over the release, so early parliamentary sessions do not dominate.
    pool = []
    count = 0
    for en, es in read_pairs(archive):
        if any(len(s) < 16 or len(s) > 3000 or s.startswith("<") for s in (en, es)):
            continue
        if en.casefold() == es.casefold():
            continue
        count += 1
        if len(pool) < 220_000:
            pool.append((en, es))
        else:
            idx = rng.randrange(count)
            if idx < len(pool):
                pool[idx] = (en, es)
    rng.shuffle(pool)
    seen = {"en": set(), "es": set()}
    buckets = {(s, mode): array("I") for s in BUDGETS for mode in ("spanish", "paired")}
    records = Counter()
    counts = {k: Counter() for k in buckets}
    # Each mode gets half the predicted tokens, EOS included. Pairs are contiguous EN, then ES.
    for start in range(0, len(pool), 512):
        eligible = []
        for en, es in pool[start : start + 512]:
            h_en, h_es = signature(en), signature(es)
            if h_en in seen["en"] or h_es in seen["es"]:
                continue
            seen["en"].add(h_en)
            seen["es"].add(h_es)
            split = (
                "validation" if int.from_bytes(h_en[:4], "big") % 64 == 0 else "train"
            )
            mode = "paired" if h_es[0] % 2 else "spanish"
            key = (split, mode)
            if len(buckets[key]) < BUDGETS[split] // 2:
                eligible.append((key, en, es))
        if not eligible:
            if all(
                len(tokens) == BUDGETS[split] // 2
                for (split, _), tokens in buckets.items()
            ):
                break
            continue
        english = tok([a for _, a, _ in eligible], add_special_tokens=False)[
            "input_ids"
        ]
        spanish = tok([b for _, _, b in eligible], add_special_tokens=False)[
            "input_ids"
        ]
        for (key, _, _), en_ids, es_ids in zip(eligible, english, spanish):
            buf = buckets[key]
            limit = BUDGETS[key[0]] // 2
            if len(buf) >= limit:
                continue
            records[key] += 1
            # EOS delimits sentences and protects alignment at boundaries.
            parts = [("es", es_ids), ("separator", [tok.eos_token_id])]
            if key[1] == "paired":
                parts = [("en", en_ids), ("separator", [tok.eos_token_id])] + parts
            for lang, seq in parts:
                used = seq[: limit - len(buf)]
                counts[key][lang] += len(used)
                buf.extend(used)
    for (s, _), buf in buckets.items():
        if len(buf) != BUDGETS[s] // 2:
            raise ValueError(f"Insufficient unique documents for {s}")
    output.mkdir(parents=True)
    manifest = {
        "corpus": "Europarl v7",
        "source": URL,
        "sha256": ARCHIVE_SHA,
        "base_model": BASE_MODEL,
        "revision": BASE_REVISION,
        "seed": SEED,
        "layout": "Each block stores one causal prefix followed by 1000 supervised tokens. Adjacent blocks in each mode share one prefix token. Blocks are shuffled by the trainer.",
        "eligible_source_pairs": count,
        "block_targets": 1000,
        "splits": {},
    }
    for split, n in BUDGETS.items():
        blocks = []
        for mode in ("spanish", "paired"):
            stream = np.asarray(buckets[split, mode], dtype=np.int32)
            target = stream.reshape(-1, 1000)
            prefix = np.concatenate(
                (np.array([tok.eos_token_id], dtype=np.int32), target[:-1, -1])
            )
            blocks.append(np.column_stack((prefix, target)))
        path = output / f"{split}.npy"
        np.save(path, np.concatenate(blocks))
        manifest["splits"][split] = {
            "targets": n,
            "blocks": n // 1000,
            "sha256": digest(path),
            "mix": {
                mode: {
                    "records": records[split, mode],
                    "tokens": dict(counts[split, mode]),
                }
                for mode in ("spanish", "paired")
            },
        }
    dump(output / "manifest.json", manifest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    prepare(args.archive, args.output)
