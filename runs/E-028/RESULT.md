# E-028 — Frontier baselines on the MOTH-50 evaluation sets

> **Status: done 2026-12-08 (D39). Report-only.** The systems below are general
> purpose ASR models; they never select, rank or change the MOTH-50 product.
> Each row is a different hypothesis producer scored by MOTH-50's one evaluator
> on the same manifest as the product number.

## Setup

- Pre-registration: `experiments/E-028-paper-baselines.md`.
- Runner: `tools/e028_baselines.py` (Whisper and Canary via Transformers fp32 on
  MPS; Parakeet via sherpa-onnx int8 on CPU, greedy search). Canary needs
  `librosa`, which is not in the `moth-stt` environment; it was added as an
  ephemeral `uv run --with librosa` overlay, with no change to any lockfile.
- Scorer: `tools/e028_score.py` → `vendor/moth-stt/moth_eval.py`, 1,000-sample
  utterance bootstrap, seed 0. Same normalizer and ETA definition as
  `runs/E-023/`.
- **Product check.** The scorer re-scores MOTH-50's own hypothesis files
  (`runs/E-023/*.hyp.jsonl`, `runs/E-008/cs-fleurs-read-0.9.7.hyp.jsonl`) and
  reproduces the published numbers exactly: T-600 12.30 / 78.14, S1-dev
  13.38 / 75.15, FLEURS-IT 11.83, FLEURS-EN 28.20, CS-FLEURS 34.81.
- **Paired comparison.** Each frontier file also carries `vs_moth50`, a paired
  utterance bootstrap (frontier − MOTH-50, same utterances).
- Language handling: `whisper-it` and `canary-it` force Italian; `whisper-auto`
  lets Whisper detect the language; Parakeet has no language token. Forced
  Italian is **not** run on English-only FLEURS-EN (it would measure
  translation), nor for Whisper on FLEURS-IT. Whisper and Canary were run only
  on the sets listed below; S1-dev was run for Parakeet only.
- All 14 runs finished with 0 errors. The product numbers are unchanged:
  `runs/E-023/t600-s0.json`, `s1-dev-s0.json`, `fleurs-{it,en}-s0.json`,
  `runs/E-008/`.

## Results

Percent; `--` means not run or undefined (no aligned English spans → no ETA).
Sizes are the released artifact.

| System | Size | T-600 WER | T-600 ETA | S1-dev WER | S1-dev ETA | FLEURS-IT | FLEURS-EN | CS-FLEURS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Moth-20 0.8.1 | 19.7 MB | 24.08 | 55.23 | 22.25\* | 62.11\* | 20.16 | 49.81 | -- |
| **MOTH-50** | **49.2 MB** | 12.30 | 78.14 | 13.38 | 75.15 | 11.83 | 28.20 | 34.81 |
| Whisper large-v3-turbo, forced it | 1.62 GB | 10.15 | 80.54 | -- | -- | -- | -- | 9.99 |
| Whisper large-v3-turbo, auto | 1.62 GB | 11.96 | 84.76 | -- | -- | 2.30 | 4.35 | 10.06 |
| Parakeet-TDT-0.6B-v3 | 0.67 GB | 12.24 | 81.88 | 6.40 | 89.26 | 3.70 | 5.85 | 12.73 |
| Canary-1B-v2, forced it | 3.92 GB | 17.95 | 56.47 | -- | -- | 2.23 | -- | 14.56 |

\*Moth-20's S1-dev numbers are the historical E-005/S1-dev readout and are
**optimistic**: 900/960 S1-dev cues were in its E-031 LM corpus (P2). They are
shown for completeness, not as a fair S1-dev comparison. The T-600 and FLEURS
columns are the clean Moth-20 comparisons.

### Paired difference to MOTH-50 (frontier − MOTH-50, pp, 95 % CI)

For WER a negative value means the frontier system is more accurate; for ETA a
positive value does. An interval containing zero is a tie.

| System | Set | ΔWER | ΔETA |
|---|---|---|---|
| Whisper, forced it | T-600 | −2.15 [−3.98, +0.00] (tie) | +2.40 [−2.13, +6.59] (tie) |
| Whisper, auto | T-600 | −0.34 [−2.46, +1.78] (tie) | **+6.62 [+2.91, +10.13]** |
| Parakeet | T-600 | −0.06 [−1.88, +1.89] (tie) | +3.74 [+0.00, +7.74] (tie) |
| Canary, forced it | T-600 | **+5.65 [+3.20, +8.54]** | **−21.67 [−27.63, −16.05]** |
| Parakeet | S1-dev | −6.98 [−7.98, −6.04] | +14.11 [+11.88, +16.48] |
| Whisper, auto | FLEURS-IT | −9.53 [−10.20, −8.91] | -- |
| Parakeet | FLEURS-IT | −8.13 [−8.73, −7.56] | -- |
| Canary, forced it | FLEURS-IT | −9.60 [−10.26, −8.99] | -- |
| Whisper, auto | FLEURS-EN | −23.84 [−25.10, −22.65] | -- |
| Parakeet | FLEURS-EN | −22.35 [−23.58, −21.21] | -- |
| Whisper, forced it | CS-FLEURS | −24.82 [−26.70, −22.93] | -- |
| Whisper, auto | CS-FLEURS | −24.74 [−26.66, −22.85] | -- |
| Parakeet | CS-FLEURS | −22.08 [−23.97, −20.34] | -- |
| Canary, forced it | CS-FLEURS | −20.25 [−22.62, −18.04] | -- |

### T-600 by category (WER % / ETA %)

| Category (clips) | MOTH-50 | Whisper it | Whisper auto | Parakeet | Canary it |
|---|---:|---:|---:|---:|---:|
| single_word (150) | 13.26 / 73.33 | 5.63 / 90.67 | 7.28 / 90.67 | 8.80 / 82.00 | 9.39 / 77.33 |
| phrase (100) | 18.86 / 60.28 | 12.20 / 78.04 | 14.80 / 76.64 | 12.03 / 77.57 | 11.54 / 76.17 |
| brand (100) | **7.36 / 87.25** | 11.82 / 83.22 | 21.12 / 79.19 | 19.38 / 77.85 | 12.60 / 79.87 |
| acronym (60) | 10.98 / **85.00** | 10.06 / 78.33 | 10.67 / 78.33 | 13.72 / 66.67 | 13.41 / 66.67 |
| italianized (80) | **3.75 / 96.25** | 7.77 / 76.25 | 11.80 / 72.50 | 12.60 / 63.75 | 12.87 / 58.75 |
| switch (60) | 16.01 / 79.27 | 12.94 / 83.74 | 15.57 / 88.62 | 15.13 / 88.21 | 36.84 / 41.06 |
| control_it (30) | 7.84 / -- | 0.49 / -- | 1.47 / -- | 6.37 / -- | 2.45 / -- |
| control_en (20) | 15.97 / 85.42 | 33.33 / 68.75 | 1.39 / 99.31 | 2.78 / 97.92 | 100.69 / 2.08 |

Per-category figures are descriptive: 20–150 clips per cell, no paired interval
per category.

## What the comparison says

- **T-600 is a tie, not a deficit.** Parakeet and both Whisper modes are inside
  the paired WER interval of MOTH-50; Whisper with automatic language
  detection is ahead on ETA (+6.62 pp, CI excludes zero); forced-Italian
  Canary is clearly worse on both.
- **Every external set is a large gap.** On FLEURS-IT/EN and CS-FLEURS every
  frontier system is 8–25 pp better in WER and every interval is far from zero.
  The T-600 tie should not be read as general parity: T-600 comes from the same
  recording programme as the gold clips MOTH-50 trained on (repeated ×50),
  which the frontier systems never saw.
- **Forced language decoding translates.** Whisper-it has 33.33 % and Canary
  100.69 % WER on the English-only control (they output Italian);
  Canary also fails on mid-sentence switches (36.84 % on `switch`).
  Automatic detection fixes the English control for Whisper at a cost on
  Italian categories (brand 21.12 vs 11.82 % WER).
- **Where the small model is ahead (T-600, descriptive).** Italianised terms
  and brand names (best WER and ETA of the five systems) and acronym ETA. It is
  not ahead on acronym WER (both Whisper modes are better).
- **The result is not that MOTH-50 is the most accurate system.** It is that a
  49.2 MB package ties larger models on the in-domain scripted mixed test and
  deploys on CPU and in a browser tab. A user who needs general accuracy
  should choose a larger model.
- **Pretraining overlap is uncontrolled.** Parakeet, Whisper and Canary were
  trained on large, partly undisclosed corpora; FLEURS or CS-FLEURS material may
  be in their pretraining data. The comparison is descriptive, not a clean
  generalisation test, and the models differ in decoding (autoregressive vs CTC
  vs transducer).

## Throughput (indicative only)

`meta.json` records RTFx per run (Parakeet 21–32 on CPU int8; Canary 14–27 and
Whisper 1.4–10 on MPS fp32). These are **not** a controlled benchmark: runs
overlapped with other jobs on the same machine, so RTFx is not used in the
paper. The browser RTFx of MOTH-50 (28.48, isolated) is in `runs/E-023/RESULT.md`
and is a different runtime.

## Artifacts

- `whisper-it/<set>/`, `whisper-auto/<set>/`, `parakeet/<set>/`,
  `canary-it/<set>/` — `{set}.jsonl` (hypotheses), `{set}.metrics.json`
  (per-utterance scores, breakdowns, `vs_moth50`), `meta.json`.
- `paper/tables/baselines.tex`, `paper/tables/baselines_paired.tex` — generated
  tables (`python tools/e028_table.py`).
- `experiments/E-028-paper-baselines.md` — pre-registration.

## Reproduce

```bash
# one runner, one set (example); add --with librosa for Canary
uv run --frozen --project ../moth-stt --extra training -- \
  python tools/e028_baselines.py --family whisper \
  --model-dir /path/to/whisper-large-v3-turbo \
  --manifest ../moth-cs-dataset/manifests/test.jsonl \
  --audio-root ../moth-cs-dataset --set-name t600 --language it --device mps \
  --out-dir runs/E-028/whisper-it/t600

uv run --frozen python tools/e028_score.py   # scores + paired vs MOTH-50
python tools/e028_table.py                   # paper tables
```

The model directories are not in git. The hypothesis files and metrics are.
The CS-FLEURS manifest is rebuilt locally by `tools/build_cs_fleurs_manifest.py`
(CC-BY-NC-4.0, not redistributed). The CS-FLEURS files in this directory hold
only the frontier systems' own output and per-utterance error counts, not the
dataset's reference text.
