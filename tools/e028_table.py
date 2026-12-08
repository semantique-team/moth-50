"""Build the E-028 frontier-baseline table for the MOTH-50 paper.

Reads the per-set ``moth_eval`` metrics under ``runs/E-028/`` and writes
``paper/tables/baselines.tex``. A missing system/set is rendered as ``--`` so
the paper always compiles; the script prints which cells are still missing.

    python tools/e028_table.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETS = ["t600", "fleurs-it", "fleurs-en", "cs-fleurs"]

SYSTEMS = [
    # label, directory, size
    ("Moth-20 0.8.1", None, "19.7\\,MB"),
    ("\\moth{} (product)", None, "49.2\\,MB"),
    ("Whisper large-v3-turbo, forced it", "whisper-it", "1.62\\,GB"),
    ("Whisper large-v3-turbo, auto", "whisper-auto", "1.62\\,GB"),
    ("Parakeet-TDT-0.6B-v3", "parakeet", "0.67\\,GB"),
    ("Canary-1B-v2, forced it", "canary-it", "3.92\\,GB"),
]

# Fixed rows transcribed from the product and Moth-20 reports.
FIXED = {
    "Moth-20 0.8.1": {
        "t600": ("24.08", "55.23"),
        "fleurs-it": ("20.16",),
        "fleurs-en": ("49.81",),
        "cs-fleurs": ("--",),
    },
    "\\moth{} (product)": {
        "t600": ("12.30", "78.14"),
        "fleurs-it": ("11.83",),
        "fleurs-en": ("28.20",),
        "cs-fleurs": ("34.81",),
    },
}

# Cells that are deliberately not run (see experiments/E-028-paper-baselines.md):
# forcing Italian on English read speech measures translation, not recognition.
NOT_RUN = {"whisper-it/fleurs-it", "whisper-it/fleurs-en", "canary-it/fleurs-en"}


def _metrics(runs: Path, system: str, set_name: str) -> dict | None:
    path = runs / system / set_name / f"{set_name}.metrics.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("overall", data)


def _cell(runs: Path, system: str, set_name: str, field: str = "wer") -> str:
    metrics = _metrics(runs, system, set_name)
    if metrics is None or metrics.get(field) is None:
        return "--"
    return f"{metrics[field] * 100:.2f}"


def build(runs: Path, out: Path) -> list[str]:
    """Write the table and return the missing ``system/set`` cells."""
    lines = [
        "\\begin{table}[t]",
        "  \\centering",
        "  \\small",
        "  \\begin{tabular}{lrlrrrr}",
        "    \\toprule",
        "    System & Size & T-600 WER & T-600 ETA & FLEURS-IT & FLEURS-EN & CS-FLEURS \\\\",
        "    \\midrule",
    ]
    missing: list[str] = []
    for label, directory, size in SYSTEMS:
        cells: list[str] = []
        for set_name in SETS:
            if label in FIXED:
                cells.extend(FIXED[label][set_name])
                continue
            assert directory is not None
            if set_name == "t600":
                cells.extend(
                    (
                        _cell(runs, directory, set_name, "wer"),
                        _cell(runs, directory, set_name, "eta"),
                    )
                )
            else:
                cells.append(_cell(runs, directory, set_name, "wer"))
            cell = f"{directory}/{set_name}"
            if _metrics(runs, directory, set_name) is None and cell not in NOT_RUN:
                missing.append(cell)
        lines.append(f"    {label} & {size} & " + " & ".join(cells) + " \\\\")
    lines += [
        "    \\bottomrule",
        "  \\end{tabular}",
        "  \\caption{Frontier comparison on the same manifests. WER/ETA are percentages; ETA is",
        "  undefined on FLEURS and CS-FLEURS (no aligned English spans). A dash is a cell that was",
        "  not run or is undefined; forced-Italian decoding was not run on English-only FLEURS-EN,",
        "  nor for Whisper on FLEURS-IT. Sizes are the released",
        "  artifact (INT8 or fp16 checkpoint as published), not the runtime or dependencies. The",
        "  comparison is not matched in pretraining data, parameters or compute. Rows are",
        "  report-only and did not select the product.}",
        "  \\label{tab:baseline}",
        "\\end{table}",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return missing


def _diff(runs: Path, system: str, set_name: str, field: str) -> str:
    """``frontier - MOTH-50`` in pp with its paired 95 % CI, or ``--``."""
    path = runs / system / set_name / f"{set_name}.metrics.json"
    if not path.is_file():
        return "--"
    vs = json.loads(path.read_text(encoding="utf-8")).get("vs_moth50")
    if not vs or vs.get(f"{field}_diff") is None:
        return "--"
    lo, hi = vs[f"{field}_diff_ci"]
    cells = (vs[f"{field}_diff"], lo, hi)
    point, lo, hi = (f"{value * 100:+.2f}".replace("-", "$-$") for value in cells)
    return f"{point} [{lo}, {hi}]"


def build_paired(runs: Path, out: Path) -> None:
    """Write the paired frontier-minus-MOTH-50 table."""
    columns = [
        ("T-600 $\\Delta$WER", "t600", "wer"),
        ("T-600 $\\Delta$ETA", "t600", "eta"),
        ("CS-FLEURS $\\Delta$WER", "cs-fleurs", "wer"),
    ]
    lines = [
        "\\begin{table}[t]",
        "  \\centering",
        "  \\small",
        "  \\begin{tabular}{lccc}",
        "    \\toprule",
        "    System & " + " & ".join(name for name, _, _ in columns) + " \\\\",
        "    \\midrule",
    ]
    for label, directory, _ in SYSTEMS:
        if directory is None:
            continue
        cells = [_diff(runs, directory, set_name, field) for _, set_name, field in columns]
        lines.append(f"    {label} & " + " & ".join(cells) + " \\\\")
    lines += [
        "    \\bottomrule",
        "  \\end{tabular}",
        "  \\caption{Paired difference to \\moth{} (frontier minus \\moth, percentage points) with a",
        "  95\\,\\% paired utterance bootstrap (1{,}000 resamples, seed 0). For WER a negative value",
        "  means the frontier system is more accurate; for ETA a positive value does. An interval",
        "  that contains zero is a tie. On FLEURS-IT and FLEURS-EN every interval excludes zero in",
        "  favour of the frontier system.}",
        "  \\label{tab:paired}",
        "\\end{table}",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=ROOT / "runs/E-028")
    parser.add_argument("--out", type=Path, default=ROOT / "paper/tables/baselines.tex")
    args = parser.parse_args(argv)
    missing = build(args.runs, args.out)
    paired = args.out.with_name("baselines_paired.tex")
    build_paired(args.runs, paired)
    print("wrote", args.out, paired)
    if missing:
        print("missing:", ", ".join(missing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
