# E-028 — Frontier baselines on the MOTH-50 evaluation sets

- **Date:** 2026-12-08 (D39)
- **Question:** how do three general-purpose ASR systems compare with the 49.2 MB
  MOTH-50 product on the *same* evaluation sets, scored with the *same*
  normalizer and ETA definition?
- **Status:** report-only. No number here selects, ranks or changes the product
  model, decoder, LM, seed or package.

## Why this exists

The paper needs a comparison that is not a leaderboard. Moth-20 compared itself
with Whisper-tiny and Whistle at similar artifact sizes; MOTH-50 is 49.2 MB and
must be placed next to systems that are 0.6--3.9 GB. E-018 already measured the
same candidates on the 1,413-clip gold-train set, but as *teachers* (WER/ETA/
Italianised ETA on gold only). E-028 re-runs the candidates on the paper's
evaluation sets so the table is apples-to-apples in the scorer, not in the
models.

## Systems (pinned)

| System | Model | Licence | Artifact |
|---|---|---|---|
| Whisper large-v3-turbo, forced `it` | `openai/whisper-large-v3-turbo` | MIT | 1.62 GB fp32 |
| Whisper large-v3-turbo, auto language | same | MIT | 1.62 GB fp32 |
| Parakeet TDT 0.6B v3 | `nvidia/parakeet-tdt-0.6b-v3`, sherpa-onnx int8 | CC-BY-4.0 | 0.67 GB |
| Canary-1B-v2, forced `it` | `nvidia/canary-1b-v2` | CC-BY-4.0 | 3.92 GB fp32 |

Voxtral Mini 3B is not run: E-018 measured 0.009 RTFx on this 16 GB M5, which
projects to over 100 h for the sets here.

## Sets (same manifests as the product)

- `t600`: `../moth-cs-dataset/manifests/test.jsonl` (600 clips, 0.386 h).
- `s1dev`: `../moth-cs-dataset/manifests/R-S1-dev.jsonl` (960 clips, 0.855 h).
- `fleurs-it`: `../moth-stt/data/manifests/fleurs_it_test.jsonl` (697 clips, 2.742 h).
- `fleurs-en`: `../moth-stt/data/manifests/fleurs_en_test.jsonl` (525 clips, 1.388 h).
- `cs-fleurs`: `data/manifests/cs-fleurs-read.jsonl` (176 clips, 0.508 h;
  CC-BY-NC-4.0, test-only, not redistributed).

Whisper forced-`it` is not run on FLEURS-EN (forcing Italian on English read
speech measures translation, not recognition). Canary forced-`it` is not run on
FLEURS-EN for the same reason. The auto/`it` choice is recorded with every run.

## Scoring

Each runner writes `{id, hyp, latency_s}` JSONL. `tools/e028_score.py` scores it
with `vendor/moth-stt/moth_eval.py`: the one normalizer, corpus WER, ETA from
aligned English spans, insertion rate, per-category and per-speaker breakdowns,
and 95 % utterance bootstrap (1,000 resamples, seed 0). The product numbers are
unchanged and come from the frozen readout (`runs/E-023/`).

## Expected outcome and non-claims

The expectation is not that a 49.2 MB CTC model wins a general benchmark. The
useful result is the shape of the trade-off: whether a 0.67 GB multilingual
system is at parity on the mixed set, how much of the gap is monolingual English,
and what the browser/CPU deployment costs. A tie is reported as a tie. No
baseline result changes the paper's validity boundary.

## Amendments (disclosed 2026-12-08, after the runs)

The pre-registration above lists every system on every set. What was actually
run, and what was added, is below; none of it changes the product.

- **Coverage was trimmed to fit one 16 GB laptop.** Whisper and Canary were run
  only on T-600, FLEURS-IT/EN (Whisper auto; Canary FLEURS-IT) and CS-FLEURS,
  not on S1-dev. Whisper forced-`it` was run on T-600 and CS-FLEURS only (not
  FLEURS-IT). Parakeet was run on all five sets. The paper table marks every
  cell that was not run with a dash.
- **Paired comparison added post hoc.** After the first scores showed several
  T-600 differences below 1 pp, `tools/e028_score.py` was extended to add a
  paired utterance bootstrap against MOTH-50's own hypotheses (`vs_moth50`).
  This is an analysis of already-collected output, not a new selection step. It
  also re-scores MOTH-50 from its hypothesis files and reproduces the published
  numbers exactly.
- **Environment.** The first Canary launch failed on all three sets within two
  seconds because the Transformers Canary feature extractor needs `librosa`,
  which the `moth-stt` environment does not have. It was relaunched with an
  ephemeral `uv run --with librosa` overlay; no lockfile changed, and a 5-clip
  smoke test preceded the full run.
- **Throughput is not reported.** Some runs overlapped with other jobs on the
  same machine, so RTFx in `meta.json` is indicative only.
- **Outcome.** The expectation above ("a tie is reported as a tie") held: the
  frontier systems tie MOTH-50 on T-600 WER and are far ahead on every external
  set. See `runs/E-028/RESULT.md`.
