<img src="docs/assets/logo.png" alt="MOTH-50" width="76" align="left" hspace="16" vspace="4">

# MOTH-50

[![Release](https://img.shields.io/badge/release-0.9.8--e023--r1-blue)](https://github.com/semantique-team/moth-50/releases/tag/v0.9.8-e023-r1)
[![Status](https://img.shields.io/badge/status-final%20%C2%B7%20line%20closed-lightgrey)](STATUS.md)
[![Package](https://img.shields.io/badge/package-49.2%20MB%20%2F%2050%20MB-3DA639)](MODEL_CARD.md)
[![License](https://img.shields.io/badge/license-Apache--2.0-3DA639)](LICENSE)
[![Model](https://img.shields.io/badge/model-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/semantique-team/moth-50)

**MOTH-50** is a very small, open **Italian + English code-switching speech-to-text** model:
a pretrained Whisper-base encoder (MIT), **six additional pre-LN transformer blocks** and a linear
CTC head over a shared 1,024-piece IT+EN SentencePiece BPE. **39.3 M acoustic parameters**, a
**49.2 MB complete runtime package**, running on CPU and in a browser tab through ONNX Runtime
Web / WASM. Encoder-only CTC, record-then-transcribe: not streaming and not an LLM decoder.

<br clear="left" />

> **Final release — the model line is closed (2026-11-24, D36).**
> `0.9.8-e023-r1` is the final product: the E-023 R1 seed 0 acoustic model with the E-034c LM.
> The T-600 release guard passed (**12.30 % WER / 78.14 % ETA** vs **13.70 / 76.13** for
> E-005 + E-034c). E-027 (the TTS fine-tune) tied and was not adopted; no further training arm
> is planned. `0.9.8` is a NOTICE-only repackaging of `0.9.7` with byte-identical runtime assets
> (D37). See [`STATUS.md`](STATUS.md) and [`MODEL_CARD.md`](MODEL_CARD.md) for the full state.

[**Live demo**](https://semantique-team-moth-50-demo.static.hf.space) ·
[**Weights**](https://huggingface.co/semantique-team/moth-50) ·
[**Dataset**](https://huggingface.co/datasets/semantique-team/moth-cs) ·
[Model card](MODEL_CARD.md) ·
[Release notes](docs/releases/0.9.8-e023-r1.md) ·
[Experiment ledger](experiments/README.md)

For reproducible research: the preprint draft is [`paper/main.pdf`](paper/main.pdf)
([LaTeX source and figures](paper/)), the citation is [`CITATION.cff`](CITATION.cff),
and the per-utterance hypotheses behind every number are in `runs/`.

## What it does

Italian sentences with English words and phrases inside them — *"ho spostato il meeting a
domani"*, *"il deploy è andato bene, facciamo un quick sync dopo la call"*. Italian tech jargon,
acronyms, brands, Italianised verbs (*deployato*, *pushare*, *loggare*). It runs the same bytes
on a laptop CPU and in a browser tab; a Silero VAD suppresses silence and stationary noise.

All numbers below use the INT8 ONNX graph, the E-034c LM and the frozen decoder: beam 12,
top-k 10, LM weight 0.55, token bonus 2.7.

| Set | n | WER | ETA | How to read it |
|---|---:|---:|---:|---|
| dev-macro (MLS-IT + LS-EN dev) | 3,939 | **14.33 %** | — | internal model selection; IT 19.50 / EN 9.15 |
| S1-dev (held-out S1 takes) | 960 | **13.38 %** | **75.15 %** | S1 voice; never trained on |
| R-S1-cal (calibration cues) | 400 | **12.85 %** | **75.50 %** | S1 voice; ranking set |
| T-600 (S1+S2+S3, read) | 600 | **12.30 %** | **78.14 %** | declared repeated read |
| T-600, S3 (never trained) | 200 | 13.37 % | 75.77 % | repeatedly evaluated |
| FLEURS-IT test (filtered) | 697 | **11.83 %** | — | report-only, read once |
| FLEURS-EN test (filtered) | 525 | **28.20 %** | — | report-only, read once |
| CS-FLEURS-READ IT–EN | 176 | **34.81 %** [32.89–36.81] | — | external, one speaker, read once; **CC-BY-NC-4.0, test-only, not redistributed** |

On the same repeated T-600, Moth-20 (`moth-stt` 0.8.1) scores 24.08 / 55.23, with FLEURS-IT
20.16 and FLEURS-EN 49.81. T-600 is a **comparability guard, not an untouched test**; S3 was
never trained but has been evaluated repeatedly. FLEURS and CS-FLEURS were read once,
report-only, and never used to select anything. Full precision, paired CIs, per-speaker rows
and the evidence boundary are in [`MODEL_CARD.md`](MODEL_CARD.md).

**Browser.** The release transcript is exact on the smoke clip at **RTFx 28.48** (4 threads,
cross-origin isolated, SIMD, 79.7 ms load). The public static demo serves the same bytes without
COOP/COEP, so it runs 1-thread WASM at about **10× realtime**. Browser S1-dev WER is
**13.7180 %** vs 13.3820 % in Python (+0.34 pp [−0.13, +0.79], a tie) with the min-runs-3
segmentation rule.

## What it does not do

- **No punctuation, no casing.** Output is lowercase and numbers are spelled out.
- **Pure English is weak**: 28.20 % WER on FLEURS-EN. This is a code-switching model, not a
  bilingual ASR model.
- **English terms remain the error class.** On T-600, ETA is 79.27 % on `switch`, 85.42 % on
  `control_en`, 85.00 % on acronyms and 87.25 % on brands. There is no user glossary or keyterm
  injection: E-026 measured one and did not expose it (D35).
- **Known voices, read speech.** S1, S2 and S3 are the recording-programme voices; S3 was never
  trained on but has been evaluated repeatedly. Do not claim unseen-speaker generalisation
  beyond FLEURS/CS-FLEURS.
- **One external mixed speaker.** CS-FLEURS-READ is 176 utterances from one speaker; it is a
  single point, not a speaker range. It is **CC-BY-NC-4.0, test-only and never training data**; the
  transcripts are not redistributed (the manifest is rebuilt from the pinned download and was
  purged from the git history on 2026-12-08). The model is not validated on spontaneous or
  overlapping speech, far-field audio, strong non-Italian accents, children or unseen dialects.
- **30 s maximum per recording** and no streaming. Do not use it for safety-critical, medical,
  legal or financial decisions without human review.

## Using it

Release binaries are not versioned in git. Download the verified package from Hugging Face:

```bash
hf download semantique-team/moth-50 --local-dir moth-50-release
```

`config.json` declares the five runtime assets; the browser page verifies every sha256 before
running. Together with `config.json` and `NOTICE` they form the seven-file package.

| File | Bytes | Role |
|---|---:|---|
| `model.int8.onnx` | 40,039,997 | acoustic INT8 graph (`mel` → `log_probs`, 50 Hz) |
| `lm_bpe3.bin` | 7,787,184 | E-034c packed MOTHLMB2 LM |
| `silero_vad.onnx` | 1,289,603 | 16 kHz Silero VAD |
| `mel_filters.bin` | 64,320 | Whisper mel filterbank |
| `vocab.json` | 17,193 | 1,024-piece BPE vocabulary |
| `config.json` + `NOTICE` | 1,359 + 4,441 | hashes, decoder settings, attribution |
| **Required total** | **49,204,097** | **795,903 B under the 50,000,000 B ceiling** |

### Run the browser runtime locally

```bash
npm ci --prefix vendor/moth-stt-web
python3 tools/serve_web.py --release moth-50-release
```

Then open <http://127.0.0.1:8765>. The default server sets COOP/COEP so WASM threads work;
`--no-isolation` reproduces the 1-thread public demo. The reference runtime is the vendored
`vendor/moth-stt-web/` at upstream `0e15442` plus the documented one-file patch (E-016b, D29).

### Python / ONNX

There is no separate `pip` runtime in this repository. The package is a standard ONNX graph plus
JSON vocabulary, mel filters, a Silero VAD graph and the packed LM; `config.json` gives the input
name, output name, frame rate, decoder settings and hashes. The browser runtime in
`vendor/moth-stt-web/` is the reference implementation of the full path (VAD → features → graph →
beam + LM → text).

## Architecture and package

| Component | Setting |
|---|---|
| Acoustic model | Whisper-base encoder (6 layers, 512 width, 8 heads, 2048 FFN) + 6 pre-LN transformer blocks + linear CTC |
| Acoustic parameters | 39,259,649 |
| Tokenizer | 1,024-piece SentencePiece BPE, sha256 `d6e1054e…` |
| Language model | E-034c, packed MOTHLMB2, 7,787,184 B, sha256 `7a4332f1…` |
| VAD | Silero 16 kHz, 1,289,603 B |
| Decoder | beam 12, top-k 10, LM weight 0.55, token bonus 2.7 |
| INT8 graph | 40,039,997 B, sha256 `85abd830…` |
| Release package | **49,204,097 B**, 795,903 B of room |

The 50 MB ceiling covers the full required runtime package — acoustic graph, LM, VAD, vocabulary,
mel filters, config and NOTICE — not the web page, ORT Web/WASM or Python dependencies. The
100 MB tier was evaluated and rejected. Memory: 13.37 GB without checkpointing, 3.68 GB with
per-block activation checkpointing; checkpointing is the default (D15).

## Training and data

The product is E-023 R1 **seed 0**, trained from the pretrained Whisper-base encoder for 40,000
steps on an M5 Pro (16 GB): AdamW, warmup + cosine, encoder LR 3e-5, head LR 3e-4, EMA 0.9998,
bf16, activation checkpointing, 192 audio-s / 32-clip batch cap. Training data per epoch:

| Source | Clips | Hours | Licence |
|---|---:|---:|---|
| Common Voice IT 27, clean-50 | 56,769 | 84.22 | CC0 |
| Common Voice IT 27, noisy-50 | 56,349 | 83.56 | CC0; MUSAN noise (CC-BY-4.0) |
| MLS Italian train | 40,953 | 169.89 | CC-BY-4.0 |
| LibriSpeech train-clean-100 | 28,370 | 100.00 | CC-BY-4.0 |
| Spliced IT+EN | 20,623 | 110.00 | derived from the above |
| Gold v1.0.0, repeated ×50 | 1,413 | 0.96 (×50 = 48.0) | CC-BY-4.0 |

S1-dev and R-S1-cal are held out; no S1-dev or R-S1-cal audio was trained on. No TTS audio is in
the product: E-027 rendered four permissive voices but the arm tied and was not adopted (D36).
The recorded dataset is [`semantique-team/moth-cs`](https://huggingface.co/datasets/semantique-team/moth-cs)
`v1.0.0`; the training mixture and shard build are documented in `data/README.md` and
`training/README.md`.

## How it got here

- **E-023 R1** is the E-011 recipe with `lr_encoder` 3e-5. Seed mean: dev-macro 14.3578 %,
  S1-dev 13.7911 / 74.6826, R-S1-cal 12.6679 / 75.4305. Seed 0 was selected by the R-S1-cal ETA
  rule, passed the T-600 guard and became the product (D27).
- **E-034c** is the clean LM rebuild. E-034 B's advertised S1-dev gain was mostly memorisation:
  900 of 960 S1-dev cues were exact sentences of the E-031 LM corpus (P2). E-005 + E-034c
  (`0.9.6-e034c`, D25) is retired from the product line and remains the historical reference.
- **Leak note.** S1-dev was drawn from the pool that fed the E-031 LM corpus; the 900/960 exact
  matches made every pre-E-034c S1-dev number optimistic. E-034c removes those sentences and
  every product number here uses it. Historical E-034 B / E-011 S1-dev figures are not product
  numbers and must not be quoted as such.
- **The line closed on negative or tied results.** E-024 (×3-term LM), E-025 (LLM-written LM
  text), E-026 (realistic glossary) and E-027 (TTS fine-tune) were all measured and not adopted.
  E-018 found no qualifying mixed IT–EN teacher, so E-019 stays monolingual Italian (D31).
  D36 closed the model line; nothing is being trained.

The decisions, gates and full history are in [`STATUS.md`](STATUS.md),
[`docs/decisions.md`](docs/decisions.md) and the per-run `RESULT.md` files.

## Layout

| Path | What |
|---|---|
| `STATUS.md` | session handoff: what is done, what is running, exact next commands |
| `MODEL_CARD.md` | evidence boundary, training data, evaluation, weaknesses, provenance, licences |
| `paper/` | preprint source (`main.tex`), generated figures and the built `main.pdf` |
| `docs/decisions.md` | D1–D39 |
| `experiments/` | E-001–E-027 pre-registrations, gates and the experiment ledger |
| `runs/` | one directory per experiment: configs, logs, metrics, hypotheses, release and browser records |
| `training/` | trainer, configs, data build, initialization and resume |
| `tools/` | build, evaluate, calibrate, export, NOTICE, upload and publish tools |
| `vendor/moth-stt/` | evaluation semantics copied from the frozen Moth-20 repository |
| `vendor/moth-stt-web/` | browser runtime at upstream `0e15442` + the one-file patch |
| `data/` | dataset pins, manifests, tokenizer and source lock |

## Reproducing

```bash
uv sync --frozen
uv run --frozen pytest -q
uv run --frozen ruff check .
```

Every number traces to a committed `runs/E-0NN/` artifact. Checkpoints, raw audio, mel shards
and release binaries are not in git, so a clean clone can re-score the committed hypotheses but
cannot retrain the model. The release is rebuilt with `tools/export_release.py`, repackaged with
`tools/renotice_release.py`, and published with `tools/upload_hf.py` and
`tools/publish_space.py`; each tool re-verifies the sha256 values before touching the network.

## Evidence boundary and rules

Read [`MODEL_CARD.md`](MODEL_CARD.md) before citing any number. In short: the evaluation is
scripted read speech with known voices, code-switching is read rather than spontaneous, T-600
has been read repeatedly, and the external mixed set has one speaker. Do not describe a tie as
a win; report per-speaker ranges.

Repository rules: no training on `test` or `anchor`; no S3 in `train`; no CC-BY-NC data in
training (CS-FLEURS and SwitchLingua are evaluation-only); no audio or checkpoints in git; one
logical change per commit; `ruff` and `pytest` before a commit; the model card states the
evidence boundary.

## Licence and provenance

Code, weights and the release package are Apache-2.0; the paper source is Apache-2.0 and uses the
MIT-licensed arxiv-style template. The Whisper-base encoder is MIT, Silero VAD is MIT, and the
training data is CC0 / CC-BY-4.0 as listed above. CS-FLEURS and SwitchLingua are CC-BY-NC and
test-only; they are not in training and are not redistributed. CS-FLEURS transcripts were purged
from the git history on 2026-12-08; the manifest is rebuilt from the pinned download by
`tools/build_cs_fleurs_manifest.py`. No voice cloning of S1/S2/S3 was used, and no commercial-API
output was used for labels, text or LM data. The repository attribution is in [`NOTICE`](NOTICE);
the release package carries its own NOTICE.

Published at <https://huggingface.co/semantique-team/moth-50>, with the live demo at
<https://semantique-team-moth-50-demo.static.hf.space> and release notes at
<https://github.com/semantique-team/moth-50/releases/tag/v0.9.8-e023-r1>. Cite the repository
and the model card.

`MOTH-50` is the model and display name; `moth-50` is the repository and package path. The
previous model, Moth-20, is the archived [`moth-stt`](https://github.com/semantique-team/moth-stt)
0.8.1; its repository name is deliberately unchanged because it is published, archived and
cited.
