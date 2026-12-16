"""Checks on the committed files: the submitted notebook, secrets and the labelled questions.

These replace the earlier check_and_zip.py script (kept at tag v1.0-submission).
"""
import json
import re
import subprocess
import sys

import pytest

from .conftest import ROOT

NOTEBOOK = ROOT / "RAG_QA_System_Melvin_Mathew.ipynb"
KEY_PATTERNS = [
    r"AIza[0-9A-Za-z_\-]{30,}",        # older Google API key format
    r"AQ\.[0-9A-Za-z_\-\.]{30,}",      # newer Google AI Studio key format
]
USER_PATH = r"[A-Za-z]:\\+Users\\+|/home/[^/\s\"]+/|/Users/[^/\s\"]+/"


@pytest.fixture(scope="module")
def notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def code_cells(notebook):
    return [c for c in notebook["cells"]
            if c["cell_type"] == "code" and "%pip" not in "".join(c["source"])]


def test_notebook_ran_top_to_bottom(notebook):
    counts = [c["execution_count"] for c in code_cells(notebook)]
    assert None not in counts, "some cells have not been run"
    assert counts == sorted(counts), "cells were run out of order: use Restart and Run All"


def test_notebook_has_no_errors(notebook):
    outputs = [o for c in code_cells(notebook) for o in c["outputs"]]
    assert not [o for o in outputs if o["output_type"] == "error"]
    assert not [o for o in outputs if o.get("name") == "stderr"]


def test_notebook_final_tests_all_pass(notebook):
    text = "\n".join("".join(o.get("text", [])) for c in code_cells(notebook) for o in c["outputs"])
    assert "Every response has the required structure" in text
    assert not [line for line in text.splitlines() if line.startswith("CHECK")]


def tracked_text_files():
    try:
        names = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True,
                               check=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git is not available")
    binary = {".pdf", ".docx", ".png", ".jpg", ".zip"}
    return [ROOT / n for n in names if (ROOT / n).suffix.lower() not in binary and (ROOT / n).is_file()]


def test_no_api_keys_in_committed_files():
    found = [str(p.relative_to(ROOT)) for p in tracked_text_files()
             if any(re.search(k, p.read_text(encoding="utf-8", errors="ignore")) for k in KEY_PATTERNS)]
    assert not found, f"API key pattern found in: {found}"


def test_no_local_user_paths_in_committed_files():
    this_file = ROOT / "tests" / "test_repository.py"
    found = [str(p.relative_to(ROOT)) for p in tracked_text_files()
             if p != this_file and re.search(USER_PATH, p.read_text(encoding="utf-8", errors="ignore"))]
    assert not found, f"local user path found in: {found}"


def test_env_file_is_ignored():
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    result = subprocess.run(["git", "check-ignore", "-q", ".env"], cwd=ROOT)
    assert result.returncode == 0


def test_question_labels_are_valid():
    result = subprocess.run([sys.executable, "eval/validate_labels.py"], cwd=ROOT,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
