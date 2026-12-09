# arXiv submission sheet

The bundle is built and self-checked by one command; the web form needs an
arXiv account and the authors' confirmation, so it is filled in by hand.

```bash
python paper/make_arxiv_bundle.py
# -> paper/build/moth-50-arxiv.tar.gz (about 53 KB)
```

The script compiles `main.tex` (to produce `main.bbl`), stages only the files
`main.tex` references, writes the archive and recompiles the extracted copy in a
clean directory. Last run: 13 pages, 31 citations resolved, 11 files:
`main.tex`, `arxiv.sty`, `main.bbl`, `references.bib`, five figure PDFs and two
generated tables. `main.pdf` is not included (arXiv builds its own).

## Form fields

| Field | Value |
|---|---|
| Title | MOTH-50: A 49.2 MB Italian–English Code-Switching Speech Recognizer Built on a Pretrained Whisper-Base Encoder |
| Authors | Tancredi Bosi, Roberto Zanolli (as in `main.tex`; **confirm names and affiliation**) |
| Primary category | `cs.CL` (suggested) |
| Cross-lists | `eess.AS`, `cs.SD` (suggested) |
| Comments | 13 pages; code, model and data: https://github.com/semantique-team/moth-50 |
| Licence | owner's choice; CC BY 4.0 matches the dataset licence (the repo's paper source stays Apache-2.0) |
| Abstract | below (1,548 characters; the form limit is 1,920, the PDF abstract is 2,223) |

Abstract for the form (plain text):

> Italian technical speech often embeds English words and phrases inside Italian sentences, and compact open recognizers that force one language per clip degrade at those switches. We present MOTH-50, a record-then-transcribe Italian-English code-switching ASR system whose complete runtime package is 49,204,097 bytes, under a hard 50 MB ceiling. It starts from a pretrained Whisper-base encoder, adds six transformer blocks and a linear CTC head over a shared 1,024-piece SentencePiece vocabulary, and drops the autoregressive decoder and the language token. The 39.3M-parameter model runs on a CPU and in a browser tab through ONNX Runtime Web, and trains in 15.8 h on one 16 GB laptop. On a 600-utterance scripted mixed test set it reaches 12.30% WER and 78.14% English-term accuracy (ETA), against 24.08% / 55.23% for the earlier 19.7 MB Moth-20; on filtered FLEURS it reaches 11.83% (Italian) and 28.20% (English) WER, and on a one-speaker external mixed set 34.81%. General-purpose systems 14 to 33 times larger (Whisper large-v3-turbo, Parakeet-TDT-0.6B-v3) tie MOTH-50 on scripted mixed-test WER but are far more accurate on every external set, so the contribution is the package size and a measured development record, not an accuracy record. The record includes a language-model rebuild that removed a 900/960-sentence evaluation leak and four negative or tied experiments. All code-switching evidence is scripted read speech from three known voices; the paper makes no claim of spontaneous code-switching or unseen-speaker generalisation.

## Owner decisions and checks

1. Author names, order and affiliation.
2. Categories and licence (table above are suggestions).
3. Endorsement: a first submission to a category may require an endorser.
4. arXiv builds with **pdflatex**; this repo builds with tectonic (XeTeX). The
   sources are ASCII-only and every package is standard, but the local build
   cannot prove the pdflatex result. Open arXiv's compile log and preview
   before announcing, and fix anything it reports.
5. `main.tex` carries `\date{December 2026}`; update it if the submission
   month changes.
6. After arXiv assigns an ID, add it to `README.md`, `CITATION.cff`
   and to the Hugging Face model card.
