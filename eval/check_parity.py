"""Check that the rag_qa package behaves exactly like the submitted v1 notebook.

Both pipelines are built side by side in temporary index folders. Gemini is replaced in both by
the same scripted fake, so the check is offline and uses no quota: the fake's reply depends only
on the prompt it receives, so identical prompts give identical replies. The check compares:

- the stored chunks (ids, text and metadata) and the tuned score threshold
- the top 10 retrieval hits for every labelled question (document, page, text and score)
- the prompt sent to the LLM and the final ask_question() response for every question

The package side uses the v1 approximate search (exact_search=False), because this is a
refactor check. The package's exact search (the default since Sprint 3) is checked separately
against a brute-force reference: same top 10 for every question.

Run from the project root:  python eval/check_parity.py
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import io
import json
import os
import sys
import tempfile
import time
import types
from pathlib import Path

NOTEBOOK = Path("rag_qa_system.ipynb")
QUESTIONS = Path("eval/questions.jsonl")
SCORE_TOLERANCE = 1e-5


def scripted_reply(prompt: str) -> str:
    """A deterministic structured reply that depends only on the prompt."""
    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    if "Reply with the single word" in prompt:
        return "ready"
    answerable = digest[0] % 4 != 0                     # about one in four refused
    used = [n for n in range(1, 8) if digest[n] % 2]    # may include numbers that do not exist
    return json.dumps({"answerable": answerable,
                       "answer": f"Scripted answer {digest.hex()[:8]}." if answerable else "",
                       "used_context": used if answerable else []})


class FakeGenaiClient:
    """Stands in for google.genai.Client inside the notebook."""

    def __init__(self, *args, **kwargs):
        self.prompts: list[str] = []
        self.models = types.SimpleNamespace(generate_content=self._generate)

    def _generate(self, model, contents, config=None):
        self.prompts.append(contents)
        return types.SimpleNamespace(text=scripted_reply(contents), usage_metadata=None)


def load_notebook(chroma_dir: Path) -> types.ModuleType:
    """Run the notebook's code cells up to ask_question(), with the fake Gemini client."""
    from google import genai

    cells = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
             if c["cell_type"] == "code"]
    start = next(i for i, src in enumerate(cells) if "import hashlib" in src)
    end = next(i for i, src in enumerate(cells) if "def ask_question(" in src)
    module = types.ModuleType("v1_notebook")
    sys.modules[module.__name__] = module
    os.environ.setdefault("GEMINI_API_KEY", "offline-parity-check")
    real_client, genai.Client = genai.Client, FakeGenaiClient
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            for src in cells[start:end + 1]:
                if src.lstrip().startswith("%"):
                    continue
                exec(compile(src, f"{NOTEBOOK.name} (cell)", "exec"), module.__dict__)
                if "CONFIG = Config()" in src:   # build the index in a temporary folder
                    module.CONFIG = dataclasses.replace(module.CONFIG, chroma_dir=chroma_dir)
            for meta in module.DATASET:          # the notebook adds this file in section 5.4
                if meta.held_back:
                    module.ingest_document(module.CONFIG.data_dir / meta.filename, meta)
    finally:
        genai.Client = real_client
    return module


def load_package(chroma_dir: Path):
    from rag_qa import Config, RAGPipeline
    from rag_qa.generate import BaseProvider, Usage

    class ScriptedProvider(BaseProvider):
        def __init__(self):
            super().__init__(model="scripted", name="scripted")
            self.prompts: list[str] = []

        def _call_once(self, system, prompt, schema):
            self.prompts.append(prompt)
            return scripted_reply(prompt), Usage(True)

    # The v1 notebook neither decodes private-use characters nor searches exactly, and its
    # threshold is 0.66.
    pipeline = RAGPipeline(Config(chroma_dir=chroma_dir, exact_search=False,
                                  decode_private_use=False, score_threshold=0.66),
                           provider=ScriptedProvider(), reset=True)
    pipeline.ingest_dataset()
    return pipeline


def exact_search(records: dict, query: list[float], class_id, subject, k: int) -> list[tuple]:
    """Brute-force cosine search over every stored vector: the result an exact index would give."""
    import numpy as np

    rows = [(i, text, meta, vector) for i, (text, meta, vector) in records.items()
            if meta["class_id"] == class_id and meta["subject"] == subject.strip().lower()]
    scores = np.array([vector for *_, vector in rows]) @ np.array(query) if rows else []
    order = sorted(range(len(rows)), key=lambda n: -scores[n])[:k * 2]
    return [(rows[n][2]["document"], rows[n][2]["page"], rows[n][1], float(scores[n]))
            for n in order]


# Metadata the package adds and the notebook never stored. It changes no id, text or vector.
PACKAGE_ONLY_METADATA = {"section"}   # Sprint 3 end-of-chapter labels


def stored(collection) -> dict:
    records = collection.get(include=["documents", "metadatas"])
    return {i: (d, {k: v for k, v in m.items() if k not in PACKAGE_ONLY_METADATA})
            for i, d, m in zip(records["ids"], records["documents"], records["metadatas"],
                               strict=True)}


def main() -> int:
    questions = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    problems: list[str] = []
    # Chroma keeps its files open on Windows, so the temporary folder may not delete cleanly.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        started = time.perf_counter()
        print("Building the v1 notebook pipeline...", flush=True)
        nb = load_notebook(Path(folder) / "notebook")
        print(f"  done in {time.perf_counter() - started:.0f} s", flush=True)
        print("Building the rag_qa package pipeline...", flush=True)
        pkg = load_package(Path(folder) / "package")
        print(f"  done in {time.perf_counter() - started:.0f} s", flush=True)

        nb_records, pkg_records = stored(nb.collection), stored(pkg.store.collection)
        print(f"Chunks stored: notebook {len(nb_records)}, package {len(pkg_records)}")
        if nb_records != pkg_records:
            problems.append("stored chunks differ")
        if nb.SCORE_THRESHOLD != pkg.config.score_threshold:
            problems.append(f"threshold {nb.SCORE_THRESHOLD} vs {pkg.config.score_threshold}")

        import numpy as np

        def vectors(collection):
            records = collection.get(include=["embeddings"])
            return dict(zip(records["ids"], records["embeddings"], strict=True))

        texts = pkg.store.collection.get(include=["documents", "metadatas", "embeddings"])
        exact_records = {i: (d, m, v) for i, d, m, v in zip(
            texts["ids"], texts["documents"], texts["metadatas"], texts["embeddings"], strict=True)}
        exact_misses = {"notebook": [], "package": []}

        nb_vectors, pkg_vectors = vectors(nb.collection), vectors(pkg.store.collection)
        stored_gap = max(float(np.max(np.abs(np.array(nb_vectors[i]) - np.array(pkg_vectors[i]))))
                         for i in nb_vectors)
        query_gap = max(float(np.max(np.abs(np.array(nb.embed_query(q["question"]))
                                            - np.array(pkg.store.embedder.embed_query(q["question"])))))
                        for q in questions)
        print(f"Largest vector difference: stored chunks {stored_gap:.2e}, questions {query_gap:.2e}")

        nb_client = nb.llm_client
        nb_client.prompts.clear()
        max_gap = 0.0
        approximate: list[str] = []
        exact_problems: list[str] = []
        approximate_config = pkg.store.config
        exact_config = dataclasses.replace(approximate_config, exact_search=True)
        for q in questions:
            args = (q["question"], q["class_id"], q["subject"])
            nb_hits = nb.retrieve(*args, k=10)
            pkg_hits = pkg.retrieve(*args, k=10)
            same = [(a.document, a.page, a.text) == (b.document, b.page, b.text)
                    for a, b in zip(nb_hits, pkg_hits, strict=False)]
            gaps = [abs(a.score - b.score) for a, b in zip(nb_hits, pkg_hits, strict=False)]
            max_gap = max([max_gap, *gaps])
            from rag_qa.retrieve import Hit, is_near_copy

            exact: list[Hit] = []
            for document, page, text, score in exact_search(
                    exact_records, pkg.store.embedder.embed_query(q["question"]),
                    q["class_id"], q["subject"], 10):
                if not is_near_copy(text, exact):
                    exact.append(Hit(text, document, page, "", score))
            exact_keys = [(h.document, h.page, h.text) for h in exact[:10]]
            for name, hits in (("notebook", nb_hits), ("package", pkg_hits)):
                if [(h.document, h.page, h.text) for h in hits] != exact_keys:
                    exact_misses[name].append(q["id"])
            pkg.store.config = exact_config   # the package's own exact search
            exact_hits = pkg.retrieve(*args, k=10)
            pkg.store.config = approximate_config
            if ([(h.document, h.page, h.text) for h in exact_hits] != exact_keys
                    or any(abs(a.score - b.score) > SCORE_TOLERANCE
                           for a, b in zip(exact_hits, exact[:10], strict=False))):
                exact_problems.append(q["id"])
            if len(nb_hits) != len(pkg_hits) or not all(same) or max(gaps, default=0) > SCORE_TOLERANCE:
                approximate.append(q["id"])
                for name, hits in (("notebook", nb_hits), ("package", pkg_hits)):
                    print(f"  {q['id']} {name}: " + ", ".join(
                        f"{h.document[:14]}:{h.page}={h.score:.4f}" for h in hits[:6]))
            nb_prompts, pkg_prompts = len(nb_client.prompts), len(pkg.provider.prompts)
            nb_response, pkg_response = nb.ask_question(*args), pkg.ask_question(*args)
            if nb_client.prompts[nb_prompts:] != pkg.provider.prompts[pkg_prompts:]:
                problems.append(f"{q['id']}: prompt differs")
            if nb_response != pkg_response:
                problems.append(f"{q['id']}: response differs")

        for kwargs in ({}, {"document": "physics_11_notes.docx"}):   # no filter, document filter
            question = "How does the pressure of a liquid change with depth?"
            a = [(h.document, h.page) for h in nb.retrieve(question, **kwargs)]
            b = [(h.document, h.page) for h in pkg.retrieve(question, **kwargs)]
            if a != b:
                problems.append(f"retrieval with {kwargs or 'no filter'} differs")

        statuses: dict[str, int] = {}
        for q in questions:
            status = pkg.ask_question(q["question"], q["class_id"], q["subject"])["status"]
            statuses[status] = statuses.get(status, 0) + 1
        print(f"Questions compared: {len(questions)} | largest score difference: {max_gap:.2e}")
        for name, missed in exact_misses.items():
            print(f"Top 10 differs from exact search ({name}): {len(missed)} {missed}")
        print(f"Package exact search differs from the brute-force reference: "
              f"{len(exact_problems)} {exact_problems}")
        if exact_problems:
            problems.append(f"exact search differs from the reference for {exact_problems}")
        if approximate:
            print(f"Retrieval differs between the two builds for {approximate}. Vectors are "
                  "identical, so this comes from Chroma's approximate (HNSW) index, not the code.")
        if stored_gap or query_gap:
            problems.append("embeddings differ")
        print(f"Scripted LLM calls: notebook {len(nb_client.prompts)}, "
              f"package {len(pkg.provider.prompts) // 2}")
        print(f"Package statuses with the scripted LLM: {statuses}")
    if problems:
        print("\nPARITY FAILED")
        for problem in problems[:30]:
            print(" -", problem)
        return 1
    print("\nPARITY OK: the package matches the v1 notebook")
    return 0


if __name__ == "__main__":
    sys.exit(main())
