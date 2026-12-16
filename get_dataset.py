"""Download the six NCERT chapters into data/ and check that each file is the right chapter."""
import re
import time
import urllib.request
from pathlib import Path

import pymupdf

BASE = "https://ncert.nic.in/textbook/pdf/"
FILES = {
    # file name in data/: (NCERT file, words expected in the first two pages)
    "physics_11_ch04_laws_of_motion.pdf": ("keph104.pdf", "laws of motion"),
    "physics_11_ch05_work_energy_power.pdf": ("keph105.pdf", "work, energy and power"),
    "physics_11_ch07_gravitation.pdf": ("keph107.pdf", "gravitation"),
    "physics_11_ch09_fluids.pdf": ("keph202.pdf", "mechanical properties of fluids"),
    "physics_11_ch10_thermal.pdf": ("keph203.pdf", "thermal properties of matter"),
    "science_08_pressure.pdf": ("hecu106.pdf", "pressure, winds"),
}


def download(url: str, path: Path, attempts: int = 6, wait: int = 5) -> None:
    """Download to a .part file, resuming after a dropped connection, then rename it when complete."""
    part = path.with_name(path.name + ".part")
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "Mozilla/5.0"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
                resumed = response.status == 206
                total = int(response.headers.get("Content-Length", 0)) + (have if resumed else 0)
                with part.open("ab" if resumed else "wb") as out:
                    while block := response.read(64 * 1024):
                        out.write(block)
            if total and part.stat().st_size != total:
                raise OSError(f"incomplete: {part.stat().st_size} of {total} bytes")
            part.replace(path)
            return
        except Exception as error:
            if attempt == attempts:
                raise
            print(f"  {path.name}: attempt {attempt} failed ({type(error).__name__}), retrying in {wait} s")
            time.sleep(wait)


def letters(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower())


def check(path: Path, title: str) -> str:
    try:
        with pymupdf.open(path) as pdf:
            start = "".join(pdf[i].get_text() for i in range(min(2, pdf.page_count)))
            pages = pdf.page_count
    except Exception:
        return "NOT A READABLE PDF - download it by hand"
    return f"OK ({pages} pages)" if letters(title) in letters(start) else "CHECK BY HAND - chapter title not found"


def main() -> None:
    folder = Path("data")
    folder.mkdir(exist_ok=True)
    for name, (remote, title) in FILES.items():
        path = folder / name
        if not path.exists():
            try:
                download(BASE + remote, path)
            except Exception as error:
                print(f"{name:<42}FAILED ({type(error).__name__}) - open {BASE + remote} in a browser and save it as data/{name}")
                continue
        print(f"{name:<42}{check(path, title)}")
    notes = folder / "physics_11_notes.docx"
    print(f"{notes.name:<42}{'OK' if notes.exists() else 'MISSING'}")


if __name__ == "__main__":
    main()
