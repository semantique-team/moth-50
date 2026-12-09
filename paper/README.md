# MOTH-50 paper

LaTeX source for the preprint **MOTH-50: A 49.2 MB Italian–English
Code-Switching Speech Recognizer Built on a Pretrained Whisper-Base Encoder**.

The paper is an empirical system/case-study report. It states the evidence
boundary explicitly: all code-switching quality numbers come from scripted read
speech and three known voices, the external mixed set has one speaker, and the
public FLEURS results are read speech from other speakers. Do not strengthen
those claims without new recordings or a new holdout.

## Template

The paper uses the widely used **arxiv-style** template:

- Upstream: <https://github.com/kourgeorge/arxiv-style>
- `arxiv.sty` is copied to this directory unmodified; `template/` keeps the
  upstream `template.tex`, `references.bib`, `orcid.pdf` and `License.txt`.
- Licence: MIT, Copyright (c) 2020 George Kour. See `template/License.txt`.
- The paper's `references.bib` replaces the template's example bibliography.

## Build

The repository uses [tectonic](https://tectonic-typesetting.github.io/), which
resolves LaTeX packages on demand:

```bash
cd paper
tectonic -X compile main.tex
```

The output is `paper/main.pdf`. A second pass is normally unnecessary. To
inspect warnings:

```bash
tectonic -X compile main.tex --print 2>&1 | grep -iE "undefined|overfull|warning"
```

## Tables and figures

Every number is generated from or transcribed out of a retained artifact:

```bash
python tools/e028_table.py                      # frontier table from runs/E-028/*
uv run --with matplotlib python paper/figures/make_figures.py
```

| Figure | Data source |
|---|---|
| `fig_lineage.pdf` | `runs/E-002/dev-reference.json`, `runs/E-005/`, `runs/E-011/`, `runs/E-023/` |
| `fig_speakers.pdf`, `fig_categories.pdf` | `runs/E-023/t600-s0.json` |
| `fig_package.pdf` | `runs/E-023/export-report-0.9.8.json`, `MODEL_CARD.md` |
| `fig_browser.pdf` | `runs/E-016/rtfx-1thread-nonisolated.json`, `runs/E-023/browser-run-0.9.8.json` |
| `fig_training.pdf` | `runs/E-023/r1-s0/dev-*.json` |

The architecture diagram is TikZ inside `main.tex`. The frontier baseline table
(`tables/baselines.tex`) and the paired-difference table
(`tables/baselines_paired.tex`) are generated from the E-028 `moth_eval` metrics
by `tools/e028_table.py`; a missing system/set renders as `--` so the paper
still builds.

## Structure

1. Introduction
2. Related work
3. System (task, architecture, tokenizer, decoding, runtime)
4. Data (open corpora, recorded mixed speech, splicing/noise, splits, leakage)
5. Training (hardware, recipe, lineage, gates)
6. Evaluation protocol
7. Results (main, frontier baselines, per-speaker/category, quantization/browser, seeds)
8. Negative results
9. Validity and discussion
10. Conclusion
- Appendix A: release manifest
- Appendix B: experiment index
- Appendix C: reproduction notes

## Before submitting to arXiv

The bundle, the form fields and the owner decisions are in [`ARXIV.md`](ARXIV.md);
`python paper/make_arxiv_bundle.py` builds and self-checks the archive.

1. Confirm the author names and affiliation in `main.tex`.
2. Choose the primary category (`cs.CL` or `cs.SD` are the natural choices) and
   the arXiv licence.
3. Re-read the validity boundary in Section 9. The paper intentionally does not
   claim spontaneous code-switching, unseen-speaker generalisation on the mixed
   task, or equivalence from a "tie".
4. If the release changes, update the release table (`tab:release`) and the
   hashes; do not edit only the prose.
5. Keep the CS-FLEURS label: **CC-BY-NC-4.0, test-only, not redistributed**.
6. The baseline rows are report-only and use the same normalizer and ETA
   definition; do not turn them into a leaderboard.
