"""Frontier baselines on the MOTH-50 evaluation sets (E-028).

Runs one external ASR system over one reference manifest and writes
``{id, hyp, latency_s}`` JSONL plus a ``meta.json``. Scoring is deliberately
separate: pass the hypothesis file to ``vendor/moth-stt/moth_eval.py`` so every
system is scored with MOTH-50's one normalizer and ETA definition.

    uv run --frozen --project ../moth-stt --extra training -- \\
      python tools/e028_baselines.py --family whisper \\
      --model-dir /path/to/whisper-large-v3-turbo \\
      --manifest ../moth-cs-dataset/manifests/test.jsonl \\
      --audio-root ../moth-cs-dataset --set-name t600 \\
      --language it --device mps --out-dir runs/E-028/whisper-it/t600

    uv run --frozen --project ../moth-stt --extra training --with sherpa-onnx -- \\
      python tools/e028_baselines.py --family parakeet \\
      --model-dir /path/to/parakeet-tdt-0.6b-v3-int8 \\
      --manifest ../moth-cs-dataset/manifests/test.jsonl \\
      --audio-root ../moth-cs-dataset --set-name t600 \\
      --num-threads 4 --out-dir runs/E-028/parakeet/t600

Families: ``whisper`` (transformers, fp32), ``canary`` (transformers, fp32) and
``parakeet`` (sherpa-onnx transducer, int8). The audio is resampled with the
same helper E-018 used (``stt.data.build_mel.load_audio_16k``).

This is a report-only comparison: no number here selects the product model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MOTH = ROOT.parent / "moth-stt"
sys.path.insert(0, str(MOTH))

from stt.data.build_mel import load_audio_16k


def _read_manifest(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _load_pcm(path: Path) -> tuple[np.ndarray, float]:
    pcm = load_audio_16k(path)
    return pcm, len(pcm) / 16000.0


def _make_whisper(model_dir: Path, device: str, language: str):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        str(model_dir), local_files_only=True, torch_dtype=torch.float32
    )
    model.eval().to(device)

    def transcribe(pcm: np.ndarray) -> str:
        features = processor(pcm, sampling_rate=16000, return_tensors="pt").input_features.to(
            device
        )
        kwargs = {"task": "transcribe", "max_new_tokens": 440}
        if language != "auto":
            kwargs["language"] = language
        with torch.inference_mode():
            generated = model.generate(features, **kwargs)
        if device == "mps":
            torch.mps.synchronize()
        return processor.batch_decode(generated, skip_special_tokens=True)[0].strip()

    return transcribe


def _make_canary(model_dir: Path, device: str, language: str):
    import torch
    from transformers import AutoProcessor, CanaryForConditionalGeneration

    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model = CanaryForConditionalGeneration.from_pretrained(
        str(model_dir), local_files_only=True, torch_dtype=torch.float32
    )
    model.eval().to(device)

    def transcribe(pcm: np.ndarray) -> str:
        inputs = processor.apply_transcription_request(
            audio=pcm,
            source_language=language,
            target_language=language,
            sampling_rate=16000,
        ).to(device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=256)
        if device == "mps":
            torch.mps.synchronize()
        return processor.batch_decode(generated, skip_special_tokens=True)[0].strip()

    return transcribe


def _make_parakeet(model_dir: Path, num_threads: int):
    import sherpa_onnx

    recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(model_dir / "encoder.int8.onnx"),
        decoder=str(model_dir / "decoder.int8.onnx"),
        joiner=str(model_dir / "joiner.int8.onnx"),
        tokens=str(model_dir / "tokens.txt"),
        num_threads=num_threads,
        model_type="nemo_transducer",
        decoding_method="greedy_search",
    )

    def transcribe(pcm: np.ndarray) -> str:
        stream = recognizer.create_stream()
        stream.accept_waveform(16000, pcm)
        recognizer.decode_stream(stream)
        return str(stream.result.text).strip()

    return transcribe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--family", required=True, choices=["whisper", "canary", "parakeet"])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--set-name", required=True)
    parser.add_argument("--language", default="it")
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"])
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    rows = _read_manifest(args.manifest)
    if args.limit is not None:
        rows = rows[: args.limit]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.family == "whisper":
        transcribe = _make_whisper(args.model_dir, args.device, args.language)
    elif args.family == "canary":
        transcribe = _make_canary(args.model_dir, args.device, args.language)
    else:
        transcribe = _make_parakeet(args.model_dir, args.num_threads)

    started = time.time()
    audio_seconds = 0.0
    hyps = []
    errors = []
    per_clip = []
    for index, row in enumerate(rows, 1):
        try:
            pcm, seconds = _load_pcm(args.audio_root / row["audio"])
            audio_seconds += seconds
            clip_started = time.perf_counter()
            text = transcribe(pcm)
            latency = time.perf_counter() - clip_started
            hyps.append({"id": row["id"], "hyp": text, "latency_s": round(latency, 4)})
            per_clip.append(latency)
        except Exception as exc:  # noqa: BLE001 - per-clip error, keep going
            errors.append({"id": row.get("id"), "error": f"{type(exc).__name__}: {exc}"})
        if index % 50 == 0:
            print(f"{index}/{len(rows)} clips", flush=True)

    wall = time.time() - started
    out = args.out_dir / f"{args.set_name}.jsonl"
    out.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in hyps), encoding="utf-8"
    )
    meta = {
        "tool": "tools/e028_baselines.py",
        "family": args.family,
        "model_dir": str(args.model_dir),
        "manifest": str(args.manifest),
        "audio_root": str(args.audio_root),
        "set": args.set_name,
        "language": args.language,
        "device": args.device,
        "clips": len(hyps),
        "errors": errors,
        "audio_seconds": round(audio_seconds, 2),
        "wall_seconds": round(wall, 2),
        "rtfx": round(audio_seconds / wall, 3) if wall else None,
        "latency_s_mean": round(float(np.mean(per_clip)), 4) if per_clip else None,
        "latency_s_p50": round(float(np.percentile(per_clip, 50)), 4) if per_clip else None,
        "output": str(out),
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: meta[k]
                for k in ("set", "clips", "errors", "audio_seconds", "wall_seconds", "rtfx")
            },
            indent=2,
        )
    )
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
