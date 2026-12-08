import json

import e028_table


def _metrics(root, system, set_name, wer, eta=None):
    path = root / system / set_name / f"{set_name}.metrics.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"overall": {"n": 10, "wer": wer, "eta": eta}}), encoding="utf-8")


def test_build_fills_cells_and_marks_missing(tmp_path):
    runs = tmp_path / "E-028"
    _metrics(runs, "parakeet", "t600", 0.1224, 0.8188)
    _metrics(runs, "parakeet", "fleurs-it", 0.0370)

    missing = e028_table.build(runs, tmp_path / "baselines.tex")

    text = (tmp_path / "baselines.tex").read_text(encoding="utf-8")
    assert "12.24 & 81.88" in text
    assert "3.70" in text
    assert "whisper-auto/t600" in missing
    assert "parakeet/cs-fleurs" in missing
    assert "parakeet/t600" not in missing
    assert "34.81" in text


def test_build_paired_renders_signed_diff_with_interval(tmp_path):
    runs = tmp_path / "E-028"
    path = runs / "parakeet" / "t600" / "t600.metrics.json"
    path.parent.mkdir(parents=True)
    vs = {
        "wer_diff": -0.0006,
        "wer_diff_ci": [-0.0188, 0.0189],
        "eta_diff": 0.0374,
        "eta_diff_ci": [0.0, 0.0774],
    }
    path.write_text(json.dumps({"overall": {}, "vs_moth50": vs}), encoding="utf-8")

    e028_table.build_paired(runs, tmp_path / "paired.tex")

    text = (tmp_path / "paired.tex").read_text(encoding="utf-8")
    assert "$-$0.06 [$-$1.88, +1.89]" in text
    assert "+3.74 [+0.00, +7.74]" in text
    # A system with no metrics file renders dashes, not a stale value.
    assert "Canary-1B-v2, forced it & -- & -- & --" in text
