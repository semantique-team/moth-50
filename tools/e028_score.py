"""Score the E-028 baseline hypothesis files with MOTH-50's one evaluator.

Reads every ``runs/E-028/<system>/<set>/<set>.jsonl`` and writes
``<set>.metrics.json`` next to it, using the same manifests and the vendored
Moth-20 scorer/normalizer as every product number. Report-only: no number here
selects the product.

    python tools/e028_score.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/moth-stt"))

from moth_eval import _compare, score_rows

RUNS = ROOT / "runs/E-028"
SETS = {
    "t600": ROOT.parent / "moth-cs-dataset/manifests/test.jsonl",
    "s1dev": ROOT.parent / "moth-cs-dataset/manifests/R-S1-dev.jsonl",
    "fleurs-it": ROOT.parent / "moth-stt/data/manifests/fleurs_it_test.jsonl",
    "fleurs-en": ROOT.parent / "moth-stt/data/manifests/fleurs_en_test.jsonl",
    "cs-fleurs": ROOT / "data/manifests/cs-fleurs-read.jsonl",
}
# MOTH-50 0.9.8-e023-r1 hypotheses on the same sets, for the paired comparison.
PRODUCT_HYP = {
    "t600": ROOT / "runs/E-023/t600-s0.hyp.jsonl",
    "s1dev": ROOT / "runs/E-023/s1-dev-s0.hyp.jsonl",
    "fleurs-it": ROOT / "runs/E-023/fleurs-it-s0.hyp.jsonl",
    "fleurs-en": ROOT / "runs/E-023/fleurs-en-s0.hyp.jsonl",
    "cs-fleurs": ROOT / "runs/E-008/cs-fleurs-read-0.9.7.hyp.jsonl",
}


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _product(set_name: str, rows: list[dict], cache: dict[str, dict]) -> dict:
    """Score MOTH-50's own hypotheses on a set once and reuse the result."""
    if set_name not in cache:
        hyps = {row["id"]: row["hyp"] for row in _read_jsonl(PRODUCT_HYP[set_name])}
        cache[set_name] = score_rows(rows, hyps, bootstrap=1000, seed=0)
        overall = cache[set_name]["overall"]
        eta = f"{overall['eta'] * 100:.2f}" if overall["eta"] is not None else "--"
        print(f"MOTH-50 check {set_name:10s} WER={overall['wer'] * 100:6.2f} ETA={eta}")
    return cache[set_name]


def main() -> int:
    scored = 0
    product: dict[str, dict] = {}
    for system_dir in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        for set_dir in sorted(p for p in system_dir.iterdir() if p.is_dir()):
            hyp_path = set_dir / f"{set_dir.name}.jsonl"
            if not hyp_path.is_file():
                continue
            manifest = SETS.get(set_dir.name)
            if manifest is None:
                print(f"skip {hyp_path}: unknown set")
                continue
            rows = _read_jsonl(manifest)
            hyps = {row["id"]: row["hyp"] for row in _read_jsonl(hyp_path)}
            result = score_rows(rows, hyps, bootstrap=1000, seed=0)
            if set_dir.name in PRODUCT_HYP:
                result["vs_moth50"] = _compare(
                    result, _product(set_dir.name, rows, product), bootstrap=1000, seed=0
                )
            result |= {
                "system": system_dir.name,
                "set": set_dir.name,
                "manifest": str(manifest),
                "manifest_sha256": _sha256(manifest),
                "hyp": str(hyp_path),
                "hyp_sha256": _sha256(hyp_path),
            }
            out = set_dir / f"{set_dir.name}.metrics.json"
            out.write_text(
                json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            overall = result["overall"]
            print(
                f"{system_dir.name:14s} {set_dir.name:10s} "
                f"n={overall['n']:5d} WER={overall['wer'] * 100:6.2f} "
                f"ETA={('%.2f' % (overall['eta'] * 100)) if overall['eta'] is not None else '  --'}"
            )
            scored += 1
    print(f"scored {scored} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
