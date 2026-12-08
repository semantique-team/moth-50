# Experiments — MOTH-50

New ledger, starting at **E-001**. Do not import Moth's E-xxx IDs; cite them as
external evidence.

## Template

```markdown
## E-0NN — <title> (H<k>)

- **Date**:
- **Hypothesis**:
- **Model configuration**: (encoder, head, vocab, variant; link to `runs/E-0NN/config.yaml`; git SHA)
- **Dataset**: (moth-cs revision + manifest hashes; external corpora + versions; hours per source)
- **Training parameters**: (optimizer, LR, schedule, batch seconds, epochs, augmentation, precision)
- **Hardware**:
- **Compute and cost**:
- **Metrics**: (WER/ETA, per-speaker range, CIs, link to `metrics.json`)
- **Result**:
- **Conclusion**: (confirmed/rejected; gate decision; next experiment)
```

## Discipline

- Pre-register the gate before running; do not move it after seeing the result.
- Report per-speaker numbers, not only the pooled mean; three speakers cannot
  estimate speaker variance.
- A tie is a tie: report the interval, not a winner.
- Keep negative results; they are the most useful part of the record.
- Every run has a `runs/<id>/` directory with config, metrics and logs.
  Checkpoints are private and gitignored.

## Experiments

The model line is closed (D36); rows marked **not run** are retained for the record.

| ID | Question | Status |
|---|---|---|
| E-001 | Reproduce Moth 0.8.1 on the canonical dataset with the vendored evaluator | done: 24.0826 / 55.2253, matches E-038 |
| E-002 | Freeze the evaluation protocol and the data mixture (S1 new sessions + external test); MPS memory probe with and without activation checkpointing (`tools/probe_training.py`) | protocol frozen; 200-step probe passed (13.37 / 3.68 GB); 0.8.1 dev reference re-scored (23.0170 macro); data mixture and shards ready; S1-dev **960/960 (51.30 min, 2026-11-19)**, QC clean |
| E-003 | Architecture screen: Whisper-base vs base+2/+4/+6 on the same mixture | **done**: base+6 wins; greedy dev 48.12 / 36.90 / 34.73 / 33.46 %, two seeds on +4/+6 (33.55 % / 34.74 %); E-005 long run and gate complete |
| E-004 | Package-budget trade-off; re-scoped after E-005: where the E-012 headroom goes (unpruned LM vs base+7 vs base+4 + large LM) | **done 2026-11-21, arm B adopted, then superseded by E-034c (D25) and E-023 R1 (D27)**: E-034 N2_1_1 unpruned LM packed lossless, package 49,210,224 B; dev-macro 16.9863 % vs 17.6212 %, S1-dev 11.6289 / 79.8340 vs 14.0541 / 75.5371 (withdrawn by P2), T-600 13.4748 / 76.5101; browser RTFx 28.36. C/D not run (E-011 veto); `runs/E-004/RESULT.md` |
| E-005 | Full fine-tune of the winner; INT8 export; browser run | **done, gate PASS**: A3 readout **17.5565 / 17.6212 %** FP32/INT8 vs 23.0170 % (paired **−5.4605 / −5.3957 pp**); S1-dev **13.9956 / 14.0541 %** vs **22.2498 %**, ETA **75.34 / 75.54 %** vs **62.11 %**, no regression; A3 package **47,836,502 B** (2.16 MB headroom); browser exact, **RTFx 22.3**. Superseded by E-034c (D25) and E-023 R1 (D27); S1-dev term-error analysis in `tools/eta_breakdown.py` |
| E-006 | Data scale: VoxPopuli IT, gold repetition, word-level splicing, pseudo-labels, new S1 sessions, TTS | **partly folded into the R1 mixture, then closed (D36)**: gold repetition ×50 and spliced IT+EN are in the product training data; VoxPopuli, pseudo-labels and new S1 sessions were not run (D34); TTS became E-027 and tied |
| E-007 | Optional architecture: 25 Hz extra blocks, conv adapters, dropout/EMA, LID auxiliary | split into E-011 (EMA), E-013, E-014, E-015 |
| E-008 | External evaluation: CS-FLEURS-READ (test-only), FLEURS, per-speaker ranges; ceilings from the E-018 teacher and frontier APIs (evaluation-only) | **done 2026-11-24 (external number only)**: CS-FLEURS-READ 34.8085 % [32.8929, 36.8120], 176 utterances / one speaker, insertion 2.26 %, no ETA; ceiling read not run; `runs/E-008/RESULT.md` |
| E-009 | Decoder recalibration (LM weight × token bonus) on dev-macro + S1-dev | **done 2026-11-19**: dev-macro best **0.45 / 2.0** (17.3427 %, −0.2786 pp) **rejected by the S1-dev veto** (+0.5844 pp WER / −1.1230 pp ETA); frozen **0.55 / 2.7** stays; `runs/E-009/RESULT.md` |
| E-010 | Encoder-LR screen: 1e-4 vs 3e-5 on base+4/base+6 | **done 2026-11-19**: 1e-4 wins both; base+4 33.4003 % (−1.33 pp), base+6 32.3912 % (−1.07 pp); `runs/E-010/RESULT.md` |
| E-011 | ~3 epochs + weight EMA, two seeds | **done 2026-11-21**: dev-macro 15.8584/15.7945 vs 17.5565 (−1.70/−1.76 pp), but S1-dev seed 0 ETA −2.20 pp (CI excludes 0); **not adopted**, E-005 stays; `runs/E-011/RESULT.md` |
| E-012 | Package bytes: 16 kHz-only Silero graph, lossless packed A3 LM | **done 2026-11-19, both gates pass**: 2,040 real clips bit-identical; A3 5,381,992 → 3,353,840 B; package 44,770,433 B; browser exact, RTFx 24.63; `runs/E-012/RESULT.md` |
| E-013 | Extra blocks before `final_ln` | **not run**: model line closed (D36) |
| E-014 | Conformer-style convolution in the extra blocks at equal bytes | **not run**: model line closed (D36) |
| E-015 | 25 Hz extra blocks (review P7) | not triggered: E-016 passed the 1-thread gate at 21.17× (20 s) |
| E-016 | Browser: 1-thread RTFx, browser-vs-Python WER, vendored runtime | **done 2026-11-23 (D28/D29)**: 1-thread **10.93/19.74/21.17×** (pass); browser default +0.72 pp WER vs Python, `segment:false` +0.35 pp (tie); **E-016b min-runs-3 13.7180 % (+0.34 pp, tie)**; runtime vendored at `0e15442`; `runs/E-016/RESULT.md`, `runs/E-016/E-016b.md` |
| E-017 | Mixed calibration set separate from the S1-dev gate (new session or S1-dev split) | **done 2026-11-21, frozen**: 400/400 takes, level-matched, manifest + shards, E-002 §8; control E-005 + E-034c 13.9212 / 75.6291; `runs/E-017/RESULT.md` |
| E-018 | Teacher bake-off on the gold train set (Parakeet, Canary, Whisper-turbo, Voxtral; optional SOV/Nemotron) | **done 2026-11-23, no mixed teacher (D31)**: Parakeet 9.95/79.47/62.71, Whisper-it 9.92/80.12/70.76, Whisper-auto 10.99/82.60/69.92, Canary 13.60/68.62/61.44; Voxtral excluded (cost); `runs/E-018/RESULT.md` |
| E-019 | Teacher labels: Granary Italian, VoxPopuli unlabelled, unscripted S1 sessions | **not run**: model line closed (D36); monolingual Italian only (D31); unscripted S1 sessions dropped (D34) |
| E-020/E-025 | LLM-written mixed IT–EN text for the LM | **done 2026-11-23, not adopted (D33)**: 6,000 generated → 3,521 filtered, 249 eval 4-gram drops; packed LM 7,833,032 B; R-S1-cal 12.8917/75.6291 vs 12.8469/75.4967 (ties); `experiments/E-025-e020-llm-text.md`, `runs/E-025/RESULT.md` |
| E-021 | Targeted acronym, brand and elision data (recordings + permissive TTS) | **TTS arm only**: re-pre-registered as **E-027**, which tied and was not adopted (D36); recordings dropped (D34) |
| E-022 | Keyterm (contextual) biasing re-test as a product feature | **done 2026-11-23, oracle ceiling, not shipped (D32)**: acr+brand ETA +5.82 pp step 1; knee b=5; S1-dev oracle 10.47/84.96 vs 13.38/75.15; `control_it` insertion unchanged; step 3 is E-026, measured and not exposed (D35); `runs/E-022/RESULT.md` |
| E-023 | R1 recipe ablation: E-011 with encoder LR 3e-5 (H1) | **done 2026-11-23, adopted (D27)**: 2b report-only (D26), T-600 guard passed 12.2993 / 78.1400 vs 13.7041 / 76.1266; product `0.9.8-e023-r1` after the NOTICE-only repackaging (D37); `runs/E-023/RESULT.md` |
| E-024 | P8 ×3-term unpruned LM | **done 2026-11-23, not adopted (D30)**: same corpus/size/lossless; R-S1-cal identical (12.8469 / 75.4967, 0.0 pp), S1-dev tie (13.3966 / 75.0977); gate 1 failed; `experiments/E-024-p8-lm-x3.md`, `runs/E-024/RESULT.md` |
| E-026 | E-022 step 3: realistic glossary — distractor-only harm, partial recall | **done 2026-11-23, not exposed (D35)**: amended grid (541-term pool, 12 cal decodes); A500 harmless at every bonus; *b\**=5.0, B50 cal 11.1012/80.9272 vs 12.8917/75.6291 (WER −1.7905, ETA +5.2980); S1-dev veto fails on WER +0.1315 pp [+0.0283, +0.2597]; `experiments/E-026-e022-glossary.md`, `runs/E-026/RESULT.md` |
| E-027 | E-021 arm 2: TTS fine-tune (Kokoro + Piper Italian voices, E-025 text) from R1 s0 vs a same-length control, 2 seeds each | **done 2026-11-24, not adopted, model line closed (D36)**: 19,276 clips / 20.83 h at 9.49 % of the epoch; cal seed mean 12.5112/76.0927 vs control 13.0260/75.6954 (gate 1 tie, WER −0.515 pp [−1.367, +0.271]); dev-macro +0.150 pp [+0.038, +0.269] vs product (gate 4 fail); report-only: the `switch` loss repeats on S1-dev, likely from English sentences read with the Italian G2P; `experiments/E-027-e021-tts.md`, `runs/E-027/RESULT.md` |
| E-028 | Paper baselines: frontier systems on the same MOTH-50 eval sets (T-600, S1-dev, FLEURS-IT/EN, CS-FLEURS-READ), one normalizer and ETA definition, report-only | **done 2026-12-08 (D39)**: Whisper large-v3-turbo (it/auto), Parakeet-TDT-0.6B-v3 and Canary-1B-v2; hypotheses and `moth_eval` metrics in `runs/E-028/`; generated tables in `paper/tables/`; T-600 is a tie on WER for Parakeet/Whisper and far behind on every external set; no number selects the product |

The rationale, parameter counts and gates for E-003–E-008 are in
`docs/architecture-options.md`; the corrected Moth evidence, the measurements
and the proposals that may change them are in `docs/review-2026-11-17.md`. The
post-E-005 plan (E-009–E-023 and the re-scoped E-004/E-006) and its gates are in
`experiments/next-experiments.md`; later pre-registrations have their own files
(`E-024-p8-lm-x3.md`, `E-025-e020-llm-text.md`, `E-026-e022-glossary.md`,
`E-027-e021-tts.md`); the
frontier-model review behind E-017–E-022
is `docs/frontier-stt-2026-11-19.md` (D24). Do
not start E-003 before E-002 has frozen the evaluation protocol; T is a
comparability set, not a clean test. There is no 100 MB experiment: the tier is
rejected. No CC-BY-NC data in training.
