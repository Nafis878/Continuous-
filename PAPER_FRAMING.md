# Paper framing (Q1 target) — working document

Status: 2026-11-29. Evidence = `results/crb_2026-11-27_T4_full` (v1), the finished CRB v2 run (Drive
`CRB_v2/results`) and the planned CRB v3 continuation (published SOTA models, N-CMAPSS cruise track,
consistency skill).

## Working title

**Does the evaluation protocol change what we learn about RUL models? A statistically rigorous
continuous benchmark, the consistency–accuracy trade-off, and why simple smoothing rivals learned
temporal-consistency methods**

## Thesis (one paragraph)

Deep RUL models are almost always ranked on one prediction per test engine (the last window), yet
they are deployed continuously. Scoring every window of every trajectory — with temporal-consistency
and prognostic metrics, 5 seeds and proper statistics — changes which model "wins", exposes a
consistency–accuracy trade-off that last-window scoring hides, and shows that a simple causal
smoothing of the predictions delivers the temporal consistency that recent learned
consistency/ordering methods aim for. A learned consistency loss mainly matters near failure.

## Contributions and the evidence for each

| # | Claim | Evidence | Status |
|---|---|---|---|
| C1 | An open, fixed protocol for continuous RUL evaluation (step-1 windows, every test window, validation-only selection, 5 seeds, Friedman/Nemenyi + Holm-corrected Wilcoxon), with prognostic metrics (α-accuracy, relative accuracy, prognostic horizon, α-λ) and the TCE metric | `BENCHMARK.md`, `ml_pipeline/`, v1 results | ✅ protocol; prognostic metrics in v2 |
| C2 | Protocol matters: continuous vs. last-window scoring changes the winner | v1: winner changes on 2/5 CMAPSS/PHM08 sets, Kendall τ 0.52–0.91 | ✅ moderate — report honestly, not as "rankings collapse" |
| C3 | TCE (consecutive-window consistency) measures something RMSE does not; it is 0 for perfect predictions (unlike [4]'s metrics), and its **skill score** Skill@h = 1 − TCE_h / TCE_h(constant) cannot be won by a constant predictor | v1: Spearman(RMSE, TCE) −0.43…+0.25. Perfect predictions: TCE = 0, while [4]'s R = 0.77 and view variance = 4.6 (unit test); their uncertainty formula −mean log(Var+ε) decreases as variance grows. **v2 caveat:** MeanRUL has the lowest raw TCE (0.74) and view variance 0, so raw TCE must never be read alone → v3 reports Skill@1/10/30 (MeanRUL = 0 exactly) and the RMSE–TCE Pareto front | ⏳ skill numbers in v3 (back-filled from v2 predictions) |
| C4 | Consistency–accuracy trade-off: causal smoothing cuts TCE on every architecture but costs accuracy near failure | v1 §6: TCE −0.42…−2.61* on 4 archs; RMSE +0.25…+0.51, RMSE≤30 +0.62* (CATT, Transformer) | ✅ |
| C5 | **Simple smoothing gives more consistency than learned temporal-consistency methods; learned losses give more accuracy near failure** | v2 §8 (Holm): smoothing beats MVC on TCE on every backbone (Transformer +0.99*, TCN +2.63*, TGRN +3.02*); MVC barely changes TCE vs. its own plain backbone (−0.03/−0.08/−0.17, n.s.), even on the paper's TGRN; but MVC and Mono beat Transformer+Smooth on RMSE≤30 (−1.12*, −1.63*) | ✅ v2; v3 adds smoothing on DAST/TSMixer and the cruise track |
| C6 | A learned consistency loss (TCT) mainly improves near-failure accuracy / late predictions | v1: CATT+TCT vs CATT+Smooth RMSE≤30 −0.61* (uncorrected); ablation: no-consistency → last-window PHM +442* | ⚠️ modest; needs v2 + Holm |
| C7 | Condition-aware preprocessing matters on multi-regime data | v1 study: clustering FD004 LSTM 17.25→14.91 (best on FD004) | ✅ known technique — supporting evidence only |

**Dropped as novelty claims** (kept only as evaluated models): CATT (hybrid TCN/attention and
condition clustering exist [8][9][10]) and TCT as "a new method for smoothness" (consistency /
ordering losses exist [4][5][6]; smoothing explains its TCE gain).

## Positioning against related work

- Prognostic metrics over time exist (Saxena et al. [1]; review of 19 metrics [2]; online
  evaluation without run-to-failure data [3]). **We do not claim continuous evaluation as a
  concept**; we contribute a deep-learning benchmark that operationalises it at scale with
  statistics, adds the TCE consistency metric, and shows the conclusions it changes.
- Learned consistency / monotonicity for RUL is active (2026: [4][5][6]). We test whether these
  gains exceed what causal smoothing (EWMA, Kalman [7]) gives for free — a sobering, useful result
  either way.
- Benchmarks: CruiseBench [11] (N-CMAPSS cruise stage, native resolution), rul-datasets, bayesrul
  (uncertainty), FedCMAPSS (federated). CRB differs: multi-dataset, continuous trajectory scoring,
  consistency metric, statistical testing.

## Experiments still needed for Q1

1. ~~CRB v2 run~~ done (2026-11-29): 600 benchmark + 900 extended runs, predictions saved; decides C5.
2. ~~Full-text check of [4]~~ done (2026-11-29): MVC implemented from the paper; note its m
   inconsistency (Sec. 3.5: 0.1, Table 10: 0.5 — we use 0.5) and that its reported baselines mix
   copied and re-run numbers (their Sec. 4.3), evaluated on C-MAPSS only, without smoothing baselines.
3. **N-CMAPSS at native resolution** — implemented as option A (CruiseBench protocol, cruise track,
   `--with-cruise`); results in v3. CRB selects on validation, CruiseBench on test → our numbers are
   conservative; their published TSMixer/TCN/GRU/LSTM numbers are printed alongside.
4. **Published SOTA models** — implemented: DAST (IEEE TIM 2022, from paper + official code), STAR
   (Sensors 2024, from the paper; FD002 setting), TSMixer (TMLR 2023, CruiseBench's best); results in v3.
   Unreported details are listed in `models/deep.py` docstrings (threat to validity).
5. Report all multiple comparisons with Holm correction; pre-register the comparison list.

### N-CMAPSS decision (resolved: option A implemented)

Full-resolution windows (1 Hz, ~5 M rows per file) cannot be trained step-1 on a T4 in reasonable
time (≈50× current compute). Options:
- **A.** Follow CruiseBench's protocol (cruise-stage, native resolution, downsampled windows) for
  N-CMAPSS and compare against its reported baselines — strongest for reviewers.
- **B.** Downsample within each flight (e.g. 0.1 Hz) and keep step-1 windows at that rate —
  stays continuous, ~5× current compute.
- **C.** Keep cycle-level N-CMAPSS but report it separately as low-power (limitation section).

## Threats to validity (to address in the paper)

- RUL cap (125/100) shapes both RMSE and TCE; report sensitivity to the cap.
- PHM08 official test labels are hidden → held-out training units.
- MVC: implemented from the full text, but [4] does not report patch length, model width, depth or
  early_len, nor whether its RUL target is capped/standardized; our protocol (window 30, batch 256,
  early stopping, ≤40 epochs) differs from theirs (window 40, batch 2048, 150 epochs) by design —
  all models share one protocol.
- Loss weights (λ, MVC/Mono weights = 1) are not tuned per method except λ (validation-selected).
- 5 seeds × 10 datasets → 50 pairs per comparison; N-CMAPSS contributes noisy pairs.

## Target venues (Q1)

Reliability Engineering & System Safety; Mechanical Systems and Signal Processing; IEEE Transactions
on Reliability; IEEE Transactions on Industrial Informatics. Benchmark/evaluation framing fits RESS
and IEEE TR best.

## Draft outline

1. Introduction — deployment is continuous, evaluation is not; contributions C1–C6.
2. Related work — prognostic metrics [1–3]; consistency/monotonicity learning [4–6]; filtering [7];
   multi-condition models [8–10]; benchmarks [11].
3. The Continuous RUL Benchmark — data, protocol, metrics (incl. TCE, prognostic metrics), statistics.
4. Models — baselines, smoothing/Kalman post-processing, learned consistency (TCT, MVC, Mono).
5. Results — (a) leaderboard + CD diagram; (b) protocol sensitivity; (c) trade-off; (d) smoothing vs
   learned consistency; (e) prognostic metrics; (f) condition clustering.
6. Discussion — recommendations for evaluating and deploying RUL models; limitations.
7. Conclusion.

## References (from the literature check, abstract level)

[1] Saxena et al., Metrics for Offline Evaluation of Prognostic Performance, IJPHM.
[2] Baptista et al., Revision and implementation of metrics to evaluate the performance of prognostics models, Measurement, 2024.
[3] Roychoudhury et al., Evaluation of RUL Prediction Algorithms in the Absence of Run-to-Failure Ground Truth Data, PHM Society Europe, 2026.
[4] Li, B.; Xia, X.; Liu, Y. Multi-View Temporal Structure-Aware Learning for Remaining Useful Life Prediction. Appl. Sci. 2026, 16, 8865, doi:10.3390/app16178865.
[5] Wang et al., Uncertainty-Aware Bearing RUL Prediction Based on Conformal Prediction (monotonicity constraint), PHM Society Europe, 2026.
[6] Wang et al., Degradation manifold dynamic consistency network for probabilistic RUL prediction, NDT&E, 2026.
[7] Yıldırım et al., A Kalman Filtering Approach for Turbofan Engine RUL Prediction, Machines, 2026.
[8] Wang et al., RUL prediction under multiple operating conditions based on attention and deep learning (ABiTCI), Adv. Eng. Informatics, 2024.
[9] Xu et al., Spatio-temporal degradation modeling and RUL prediction under multiple operating conditions, RESS, 2022.
[10] Liu et al., Multi-Condition RUL Prediction Based on Mixture of Encoders, Entropy, 2025.
[11] Cheng et al., CruiseBench: A Real-Flight-Aligned N-CMAPSS Benchmark for Engine RUL Prediction, arXiv, 2026.
