"""Converts the cleaned Tiriki JSONL into PolyGloss's interleaved training format.

Adapted from the PolyGloss repo (https://github.com/lecs-lab/polygloss),
src/dataset/prepare_dataset.py and src/dataset/*.prompt. 
Prompt template and interleaving logic follows the code provided in PolyGloss's ByT5 interleaved model format.

Prepares the dataset, matching PolyGloss's ByT5 input format for the interleaved model
- input: data/interim/{train,eval,test}.jsonl
- output: data/processed/{train,eval,test}.jsonl

Follows the `interleaved` task format from PolyGloss:
- every line with a transcription -> interleaved example, following t2sg_interleaved
- transcriptions for train + eval set: glosses ("t2g") and
    segmentation -> glosses ("s2g") examples, using the multitask prompts
- test uses only the interleaved example
"""

import argparse
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from string import Template

import regex as re

lang = "Tiriki"
metalang = "English"
splits = ["train", "eval", "test"]

# Prompt templates from polygloss/src/dataset/*.prompt.
# Takes into account the white space and blank lines necessary for formatting
templates = {
    "t2sg_interleaved": Template(
        "Predict the glosses and morphological segmentation (in parentheses) "
        "for the following text in $lang.\n\n"
        "Text in $lang: $transcription\n"
        "Translation in $metalang: $translation\n\n"
        "Output: "
    ),
    "t2g": Template(
        "Predict the glosses for the following text in $lang.\n\n"
        "Text in $lang: $transcription\n"
        "Translation in $metalang: $translation\n\n"
        "Glosses: "
    ),
    "s2g": Template(
        "Predict the glosses for the following text in $lang.\n\n"
        "Text in $lang: $segmentation\n"
        "Translation in $metalang: $translation\n\n"
        "Glosses: "
    ),
}

# Morpheme boundaries, as in polygloss/data/model.py
morph_boundaries = ["-", "="]
boundary_pattern = "|".join(morph_boundaries)

punct = r"(?:(?![-='’])\p{P})"
word_char = r"[\p{L}\p{N}\p{M}'’]"


class DataError(ValueError):
    pass


# Prepares the prompt, similar to _prepare_prompt_fields w/in polygloss/src/dataset/prepare_dataset.py
def normalize(text: str | None) -> str:
    """NFC normalization and collapsed whitespaces. Ensures unicode chars are normalized.
    """
    if text is None:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(rf"(?<={word_char})({punct}+)(?=\s|$)", r" \1", text)
    text = re.sub(rf"(?:^|(?<=\s))({punct}+)(?={word_char})", r"\1 ", text)
    return " ".join(text.split())


def words(text: str) -> list[str]:
    """Split into words, dropping punctuation-only tokens (same as glossing.igt.gloss_string_to_word_glosses)."""
    return [w for w in text.split()
            if not re.fullmatch(r"\p{P}+", w) or any(k in w for k in ("??", "'", "-"))]


# Functions to interleave segments, same as create_interleaved_segments and
# split_interleaved_segments in PolyGloss repo
def create_interleaved(id_: str, segmentation: str, glosses: str) -> str:
    """Given a plain-text segmentation and gloss string, creates an interleaved string.
        For example, given:
            Segments: "the cat-s run"
            Glosses: "DET cat-PL run.SG"
        We would return
            "DET(the) cat(cat)-PL(s) run.SG(run)"
    """
    seg_words, gloss_words = words(segmentation), words(glosses)
    if len(seg_words) != len(gloss_words):
        raise DataError(f"{id_}: word count mismatch ({len(seg_words)} segmented words vs "
                        f"{len(gloss_words)} gloss words)\n  S: {segmentation}\n  G: {glosses}")
    out = []
    for s_word, g_word in zip(seg_words, gloss_words):
        segments = re.split(boundary_pattern, s_word)
        gloss_parts = re.split(boundary_pattern, g_word)
        if len(segments) != len(gloss_parts):
            raise DataError(f"{id_}: morpheme count mismatch in '{s_word}' / '{g_word}'")
        dividers = re.findall(boundary_pattern, g_word) + [""]
        out.append("".join(f"{g}({s}){d}" for g, s, d in zip(gloss_parts, segments, dividers)))
    return " ".join(out)


def split_interleaved(interleaved: str) -> tuple[str, str]:
    """Inverse of create_interleaved. Returns (segmentation, glosses).
    For model predictions: unparseable pieces become a gloss with an
    empty segment, same as PolyGloss evaluation code."""
    seg_words, gloss_words = [], []
    for word in interleaved.split():
        dividers = re.findall(boundary_pattern, word) + [""]
        seg = gloss = ""
        for piece, d in zip(re.split(boundary_pattern, word), dividers):
            m = re.match(r"(.*)\((.*)\)", piece)
            g, s = (m[1], m[2]) if m else (piece, "")
            gloss += g + d
            seg += s + d
        seg_words.append(seg)
        gloss_words.append(gloss)
    return " ".join(seg_words), " ".join(gloss_words)


def make_examples(row: dict, split: str, interleaved_only: bool) -> list[dict]:
    id_ = str(row["id"])
    translation = normalize(row.get("translation"))
    f = {
        "transcription": normalize(row.get("transcription")),
        "segmentation": normalize(row.get("segmentation")),
        "glosses": normalize(row.get("gloss")),
        "translation": translation if translation and translation != "Unknown" else "None",
        "lang": lang,
        "metalang": metalang,
    }
    # Checks, parentheses could be misread as interleaved brackets.
    for key in ("transcription", "segmentation", "glosses"):
        if not f[key]:
            raise DataError(f"{id_}: empty {key}")
        if key != "transcription" and ("(" in f[key] or ")" in f[key]):
            raise DataError(f"{id_}: '(' or ')' in {key}: {f[key]}")

    tasks = [("t2sg_interleaved", create_interleaved(id_, f["segmentation"], f["glosses"]))]
    if split != "test" and not interleaved_only:
        tasks += [("t2g", f["glosses"]), ("s2g", f["glosses"])]
    return [{"input": templates[t].substitute(f), "label": label, "task": t, "id": id_}
            for t, label in tasks]


def main() -> int:
    p = argparse.ArgumentParser(description="Convert Tiriki JSONL splits into PolyGloss's interleaved format.")
    p.add_argument("--in-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--interleaved-only", action="store_true")
    args = p.parse_args()

    all_errors, lengths = [], {}
    for split in splits:
        with open(args.in_dir / f"{split}.jsonl", encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]

        examples, errors = [], []
        for row in rows:
            try:
                examples += make_examples(row, split, args.interleaved_only)
            except DataError as e:
                errors.append(str(e))

        counts = Counter(e["task"] for e in examples)
        n_tbd = sum("TBD" in e["label"].upper() for e in examples if e["task"] == "t2sg_interleaved")
        print(f"{split}: {len(rows)} lines -> {len(examples)} examples {dict(counts)}; "
              f"{len(errors)} errors; {n_tbd} lines with TBD")

        if errors:  # don't write a split that has bad lines
            all_errors += errors
            continue
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with open(args.out_dir / f"{split}.jsonl", "w", encoding="utf-8") as fh:
            for e in examples:
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")
        # Byte lengths, for choosing max_length (ByT5 counts bytes, +1 for </s>).
        lengths[split] = (max(len(e["input"].encode()) for e in examples) + 1,
                          max(len(e["label"].encode()) for e in examples) + 1)

    if all_errors:
        print(f"\n{len(all_errors)} lines failed; nothing written for those splits.", file=sys.stderr)
        print("\n".join(all_errors), file=sys.stderr)
        return 1

    for split, (max_in, max_out) in lengths.items():
        print(f"{split}: longest input {max_in} bytes, longest label {max_out} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())