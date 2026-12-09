"""Build and self-check the arXiv source bundle for the MOTH-50 paper.

    python paper/make_arxiv_bundle.py

Compiles ``main.tex`` with tectonic to produce ``main.bbl``, stages only the
files ``main.tex`` actually references, writes ``paper/build/moth-50-arxiv.tar.gz``
and recompiles the extracted archive in a clean directory, so a missing file
fails here and not on arXiv. arXiv itself builds with pdflatex; the sources are
ASCII-only so the engine difference does not matter for characters.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

PAPER = Path(__file__).resolve().parent
BUILD = PAPER / "build"
ALWAYS = ["main.tex", "arxiv.sty", "references.bib"]
REFERENCE = re.compile(r"\\(?:includegraphics(?:\[[^\]]*\])?|input)\{([^}]+)\}")


def _run(args: list[str], cwd: Path) -> None:
    result = subprocess.run(args, cwd=cwd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        sys.stderr.write(result.stdout + result.stderr)
        raise SystemExit(f"failed: {' '.join(args)}")


def _referenced(tex: str) -> list[str]:
    return sorted(set(REFERENCE.findall(tex)))


def main() -> int:
    if shutil.which("tectonic") is None:
        raise SystemExit("tectonic is required (see paper/README.md)")
    shutil.rmtree(BUILD, ignore_errors=True)
    (BUILD / "intermediates").mkdir(parents=True)
    _run(
        [
            "tectonic",
            "-X",
            "compile",
            "main.tex",
            "--keep-intermediates",
            "--outdir",
            "build/intermediates",
        ],
        PAPER,
    )

    stage = BUILD / "stage"
    stage.mkdir()
    for name in ALWAYS:
        shutil.copy2(PAPER / name, stage / name)
    shutil.copy2(BUILD / "intermediates" / "main.bbl", stage / "main.bbl")
    for rel in _referenced((PAPER / "main.tex").read_text(encoding="utf-8")):
        source = PAPER / rel
        if not source.is_file():
            raise SystemExit(f"main.tex references a missing file: {rel}")
        (stage / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, stage / rel)

    archive = BUILD / "moth-50-arxiv.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                tar.add(path, arcname=str(path.relative_to(stage)))

    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        _run(["tectonic", "-X", "compile", "main.tex"], Path(tmp))
        pdf = Path(tmp) / "main.pdf"
        pages = subprocess.run(
            ["pdfinfo", str(pdf)], capture_output=True, text=True, check=False
        ).stdout
        print(next((line for line in pages.splitlines() if line.startswith("Pages")), "built"))

    names = sorted(p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file())
    print(f"wrote {archive} ({archive.stat().st_size / 1024:.0f} KB)")
    print("\n".join(f"  {name}" for name in names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
