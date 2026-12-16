"""Clean and check the finished notebook, then build the ZIP to submit. Run after Restart and Run All, and Save."""
import json
import re
import zipfile
from pathlib import Path

NOTEBOOK = Path("RAG_QA_System_Melvin_Mathew.ipynb")
DATA = ["physics_11_ch04_laws_of_motion.pdf", "physics_11_ch05_work_energy_power.pdf",
        "physics_11_ch07_gravitation.pdf", "physics_11_ch09_fluids.pdf", "physics_11_ch10_thermal.pdf",
        "science_08_pressure.pdf", "physics_11_notes.docx"]
ZIP_NAME = "RAG_Assignment_Melvin_Mathew.zip"
EXTRA_FILES = [Path("requirements.txt"), Path("README.md"), Path(".env.example")]
KEY_PATTERNS = [
    r"AIza[0-9A-Za-z_\-]{30,}",        # older Google API key format
    r"AQ\.[0-9A-Za-z_\-\.]{30,}",      # newer Google AI Studio key format
]


def read_key() -> str:
    env = Path(".env")
    match = re.search(r"GEMINI_API_KEY\s*=\s*['\"]?([^'\"\s]+)", env.read_text(encoding="utf-8")) if env.exists() else None
    return match.group(1) if match else ""


def strip_run_metadata() -> int:
    """Remove per-cell run timestamps (added by nbconvert) so a re-run does not change every cell in git."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    stripped = 0
    for cell in notebook["cells"]:
        if cell.get("metadata", {}).pop("execution", None) is not None:
            stripped += 1
    if stripped:
        text = json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"
        NOTEBOOK.write_text(text, encoding="utf-8", newline="\n")
    return stripped


def find_problems() -> list[str]:
    raw = NOTEBOOK.read_text(encoding="utf-8")
    cells = [c for c in json.loads(raw)["cells"] if c["cell_type"] == "code" and "%pip" not in "".join(c["source"])]
    outputs = [o for c in cells for o in c["outputs"]]
    text = "\n".join("".join(o.get("text", [])) for o in outputs)
    counts = [c["execution_count"] for c in cells]
    problems = []
    if None in counts:
        problems.append("Some cells have not been run")
    elif counts != sorted(counts):
        problems.append("Cells were run out of order. Use Restart and Run All")
    if any(o["output_type"] == "error" for o in outputs):
        problems.append("A cell ended with an error")
    key = read_key()
    if (key and key in raw) or any(re.search(pattern, raw) for pattern in KEY_PATTERNS):
        problems.append("Your API key is inside the notebook")
    if re.search(r"[A-Za-z]:\\+Users\\+|/home/[^/\s\"]+/|/Users/[^/\s\"]+/", raw):
        problems.append("A local file path (with your user name) is inside the notebook outputs")
    if "Every response has the required structure" not in text:
        problems.append("The test summary in Section 5.5 is missing")
    problems += [f"Test to look at: {line[5:].strip()}" for line in text.splitlines() if line.startswith("CHECK")]
    problems += [f"Missing data/{name}" for name in DATA if not (Path("data") / name).exists()]
    problems += [f"Missing {path}" for path in EXTRA_FILES if not path.exists()]
    return problems


def main() -> None:
    stripped = strip_run_metadata()
    if stripped:
        print(f"Removed run timestamps from {stripped} cells")
    problems = find_problems()
    if problems:
        print("ZIP not created. Fix these first:")
        for problem in problems:
            print(" -", problem)
        return
    with zipfile.ZipFile(ZIP_NAME, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in [NOTEBOOK, *EXTRA_FILES, *(Path("data") / n for n in DATA)]:
            archive.write(path)
    print(f"All checks passed. Created {ZIP_NAME} ({Path(ZIP_NAME).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
