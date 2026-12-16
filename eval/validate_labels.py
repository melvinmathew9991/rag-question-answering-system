"""Check the labelled question set before it is used.

For every answerable question, the key phrase must appear on at least one labelled page of each
expected PDF (or anywhere in an expected DOCX). Text is read with private-use font characters
decoded, so labels describe what the page really says, not what one extractor happens to see.

Run from the project root:  python eval/validate_labels.py
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pymupdf
from docx import Document

QUESTIONS = Path("eval/questions.jsonl")
DATA = Path("data")
TYPES = {"answerable", "near_miss", "unrelated", "wrong_class"}
TUNING = {  # questions the v1 notebook used to choose its settings: never reused for evaluation
    "What does inertia mean?",
    "Why is it harder to start a heavy box sliding than to keep it sliding?",
    "How is an elastic collision different from an inelastic one?",
    "What are Kepler's laws of planetary motion?",
    "What does Bernoulli's principle say?",
    "Why are small liquid drops round?",
    "How does a transformer change voltage?",
    "What does Ohm's law state?",
    "How does a nuclear reactor produce energy?",
    "How do I cook vegetable biryani?",
    "Which country has the largest population?",
    "How do I sort a list in Python?",
}


def normalise(text: str) -> str:
    """Decode private-use font characters (U+F020-F07E) and collapse whitespace, lower case."""
    text = "".join(chr(ord(c) - 0xF000) if 0xF020 <= ord(c) <= 0xF07E else c for c in text)
    return re.sub(r"\s+", " ", text).lower()


def load_texts() -> dict[str, dict[int | None, str]]:
    """Map each data file to {page number: text}; a DOCX has one entry under None."""
    texts = {}
    for path in DATA.iterdir():
        if path.suffix == ".pdf":
            with pymupdf.open(path) as pdf:
                texts[path.name] = {n: normalise(page.get_text()) for n, page in enumerate(pdf, start=1)}
        elif path.suffix == ".docx":
            texts[path.name] = {None: normalise("\n".join(p.text for p in Document(str(path)).paragraphs))}
    return texts


def check(rows: list[dict], texts: dict) -> list[str]:
    problems = []
    ids = Counter(r["id"] for r in rows)
    problems += [f"duplicate id {i}" for i, n in ids.items() if n > 1]
    # The same wording may appear under another class (wrong_class questions do this on purpose).
    questions = Counter((r["question"].strip().lower(), r["class_id"], r["subject"]) for r in rows)
    problems += [f"duplicate question: {q} (class {c}, {s})" for (q, c, s), n in questions.items() if n > 1]
    for r in rows:
        where = f"{r['id']} ({r['question'][:50]})"
        if r["type"] not in TYPES:
            problems.append(f"{where}: unknown type {r['type']}")
        if r["split"] not in {"dev", "test"}:
            problems.append(f"{where}: unknown split {r['split']}")
        if r["question"] in TUNING:
            problems.append(f"{where}: reuses a v1 tuning question")
        if r["type"] != "answerable":
            if r["expected"]:
                problems.append(f"{where}: only answerable questions may have expected pages")
            continue
        if not r["expected"] or not r["key_phrase"]:
            problems.append(f"{where}: answerable question needs expected pages and a key phrase")
            continue
        for exp in r["expected"]:
            # A second source may word the answer differently, so it can carry its own key phrase.
            phrase = normalise(exp.get("key_phrase", r["key_phrase"]))
            doc_pages = texts.get(exp["document"])
            if doc_pages is None:
                problems.append(f"{where}: unknown document {exp['document']}")
                continue
            pages = exp["pages"] if exp["pages"] is not None else [None]
            missing = [p for p in pages if p not in doc_pages]
            if missing:
                problems.append(f"{where}: {exp['document']} has no page(s) {missing}")
                continue
            if not any(phrase in doc_pages[p] for p in pages):
                problems.append(f"{where}: '{phrase}' not found on {exp['document']} pages {exp['pages']}")
    return problems


def main() -> int:
    rows = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    problems = check(rows, load_texts())
    counts = Counter((r["type"], r["split"]) for r in rows)
    print(f"{len(rows)} questions: " + ", ".join(f"{t}/{s} {n}" for (t, s), n in sorted(counts.items())))
    if problems:
        print(f"{len(problems)} problem(s):")
        for p in problems:
            print(" -", p)
        return 1
    print("All labels valid: every key phrase is on a labelled page.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
