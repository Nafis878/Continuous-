# Continuous RUL Benchmark (CRB)

A benchmark for **remaining-useful-life (RUL) prediction in the continuous domain**:
a model is scored on **every** sliding window along each test trajectory, not only on
the final window of each engine.

## Why a continuous benchmark?

The classic CMAPSS protocol scores one prediction per test engine (its last window, ~100–250
numbers per dataset). In deployment a model runs **continuously**, producing an estimate at every
cycle. A model can look good on last windows and still be erratic or dangerously late along the
trajectory. CRB measures the whole trajectory:

- **accuracy** at every cycle (continuous RMSE / MAE / R²),
- **safety** near failure (RMSE where true RUL ≤ 30; late-prediction rate; PHM score),
- **temporal coherence** (trajectory consistency error, TCE),

while still reporting the classic last-window RMSE / PHM score for comparison with published work.

## Protocol (fixed — do not change when comparing models)

| Item | Specification |
|---|---|
| Datasets | CMAPSS FD001, FD002, FD003, FD004; PHM08; N-CMAPSS DS01, DS02, DS03, DS05, DS07 (not in git; downloaded from NASA by `run_pipeline.py --with-ncmapss`), cycle-level here and at native resolution in the cruise track below |
| Splits | unit-level, seed 42 (`datasets/ablation_data.py`). CMAPSS: official test set; 15% of train units → validation. PHM08: official test RUL is hidden → 20% of train units held out as test, 15% → validation. N-CMAPSS: official `dev`/`test`; 20% of dev units → validation |
| Windows | continuous sliding windows, **step 1**; length 30 (CMAPSS, PHM08) / 20 (N-CMAPSS); units shorter than the window are left-padded with their first row |
| Features | FD001/FD003: 3 settings + 14 informative sensors (17). FD002/FD004/PHM08: all 24. N-CMAPSS: cycle-averaged W (4) + X_s (14) |
| Scaling | `StandardScaler` fit on training windows only |
| Target | piece-wise linear RUL capped at 125 (N-CMAPSS: 100) |
| Test (continuous) | every window of every test unit (CMAPSS labels at each cycle = official last-cycle RUL + cycles remaining) |
| Test (last-window) | last window per test unit. PHM08: each held-out unit is cut at 5 random cycles before failure first. Not defined for N-CMAPSS (last window is always RUL 0) |
| Predictions | clipped at 0. Causal post-processing is allowed only if it uses past windows of the same unit and is tuned on validation |
| Seeds | 3 model seeds (42, 43, 44); report mean ± std. Data splits never change |
| Selection | any hyper-parameter / early-stopping / post-processing choice uses validation only |

## Metrics

| Metric | Definition | |
|---|---|---|
| **RMSE** (primary) | RMSE over all continuous test windows | ↓ |
| MAE, R² | over all continuous test windows | ↓ / ↑ |
| RMSE≤30 | RMSE on windows whose true RUL ≤ 30 (critical zone) | ↓ |
| PHM / window | NASA asymmetric score averaged per window | ↓ |
| late_rate | fraction of windows with prediction > truth (late = unsafe) | ↓ |
| **TCE** | trajectory consistency error: mean \|Δŷ − Δy\| between consecutive windows of a unit | ↓ |
| **Skill@h** (h = 1, 10, 30) | consistency skill vs. the constant predictor: 1 − TCE_h / TCE_h(constant), where TCE_h = mean \|(ŷ_{c+h} − ŷ_c) − (y_{c+h} − y_c)\| over cycle pairs h apart in a unit (predictions averaged per cycle) and TCE_h(constant) = mean \|y_{c+h} − y_c\|. 1 = predicted changes match the true ones; 0 = no better than never changing the prediction (MeanRUL is exactly 0); < 0 = jitter exceeds the true change. TCE_1 equals TCE on cycle-level data | ↑ |
| Last RMSE / Last PHM | classic last-window RMSE and summed PHM score | ↓ |
| α-accuracy (α = 0.2) | share of windows with \|ŷ − y\| ≤ 0.2·y (y > 0) — Saxena et al. | ↑ |
| Relative accuracy | mean of 1 − \|ŷ − y\| / y over windows with y > 0 | ↑ |
| Prognostic horizon | run-to-failure units only (PHM08, N-CMAPSS): true RUL at the earliest window from which all later predictions stay within ±0.2·cap; mean over units | ↑ |
| α-λ accuracy | run-to-failure units only: share with \|ŷ − y\| ≤ 0.2·y at λ = 0.5 (half-way to failure) | ↑ |
| R (k = 3) | ordering reliability of Li et al. 2026: share of windows with ŷ[t−3] > ŷ[t] > ŷ[t+3]; also on strictly decreasing truth only (`order_rel_k3_dec`), since on the capped plateau even perfect predictions cannot be strictly ordered | ↑ |
| View variance (k = 3) | mean Var(ŷ[t−3], ŷ[t], ŷ[t+3]) — the dispersion behind Li et al.'s “uncertainty”; nonzero even for perfect predictions | ↓ |

Every run also saves its per-window test predictions to `predictions/<dataset>/<model>__s<seed>.npz`
(arrays `y`, `p`, `u`), so further metrics can be computed without retraining.

**Read TCE together with accuracy.** TCE alone is minimised by a constant predictor (MeanRUL has the lowest
TCE of all models, because the true RUL changes by at most one cycle per step). The analysis therefore reports
Skill@h, which is 0 for every constant predictor, and the RMSE–TCE Pareto front (`analysis/tce_skill.csv`,
`pareto_skill.png`). Skill columns missing from older runs are back-filled from the saved predictions.

Ranking per dataset uses mean continuous RMSE; the summary table also reports average rank across datasets.

## Models

**Reference baselines** (all trained by the same code, same budget: AdamW, lr 1e-3, batch 256,
≤40 epochs, early stopping on validation, standardized target):

| Model | Description |
|---|---|
| MeanRUL | predicts the training-set mean (sanity floor) |
| Ridge | linear model on flattened windows |
| HistGB | histogram gradient boosting on flattened windows |
| LSTM | 2×64 LSTM |
| BiLSTM-Attn | bidirectional 2×64 LSTM + attention pooling |
| CNN1D | 4-layer 1D-CNN over time (in the spirit of Li et al., 2018) |
| CNN-LSTM | 2 conv layers → LSTM |
| TCN | 4 dilated causal residual blocks (dilations 1, 2, 4, 8) |
| Transformer | 2-layer pre-norm Transformer encoder, learned positions |
| RandomForest | optional (`--models RandomForest`), slow on Colab CPUs |

**Published RUL architectures** (re-implemented from the papers; same trainer and budget as every other
model, so differences come from the architecture alone; unreported details are listed in the docstrings of
`models/deep.py`):

| Model | Source | Configuration |
|---|---|---|
| DAST | Zhang, Song & Li, *IEEE Trans. Instrum. Meas.* 71 (2022); official code github.com/Zzzsdu/DAST | parallel sensor encoder (sensor = token) and time-step encoder, d = 64, 2 + 2 encoder blocks, 1 masked decoder block on the last 4 steps, 4 heads, dropout 0.2, FC 64 → 1 (paper Table II) |
| STAR | Fan, Li & Chang, *Sensors* 24(3):824 (2024) | patch embedding per sensor (8 patches), two-stage (temporal → sensor-wise) attention, patch merging over 4 scales, per-scale decoders and MLPs; paper Table 4 FD002 setting d = 64, 4 heads, 4 scales for every dataset |
| TSMixer | Chen et al., *TMLR* (2023); best model of CruiseBench (2026) | 2 mixer blocks (time-mixing linear + feature MLP width 36), batch norm, dropout 0.1, temporal projection → linear head (CruiseBench Table 5.1) |

`DAST+Smooth` and `TSMixer+Smooth` (extended stage) add the same causal smoothing to the published models
(`STAR+Smooth` is available with `--models`).

**Proposed**

- **CATT — Condition-Aware TCN-Transformer** (architecture, `models/deep.py::CATTNet`)
  1. *Condition-aware embedding*: sensor channels are projected and modulated by FiLM
     (per-timestep scale/shift) computed from the operating-condition channels
     (CMAPSS op1–op3, N-CMAPSS W). A learned replacement for per-regime normalization; FiLM
     is initialised to the identity.
  2. *Multi-scale causal TCN*: dilated causal residual blocks (1, 2, 4, 8) with skip aggregation.
  3. *Transformer encoder* over the multi-scale features for global context.
  4. Head on [last step ; attention-pooled summary].
- **TCT — Trajectory-Consistent Training** (method, `models/deep.py::DeepRUL`)
  1. *Consistency loss*: for two windows of the same unit `d ∈ [1, 10]` cycles apart, penalise
     `((ŷ_{t+d} − ŷ_t) − (y_{t+d} − y_t))²` — the prediction must evolve like true RUL
     (drop d cycles, or stay flat while capped). Weight λ = 1.
  2. *Asymmetric loss*: late errors (ŷ > y) weighted ×1.5, in line with the PHM score.
  3. *Causal trajectory smoothing* at inference: `s_t = α·ŷ_t + (1 − α)·(s_{t−1} − 1)`
     (held at the cap), α chosen on validation from {none, 0.7, 0.5, 0.35, 0.25, 0.15, 0.1}.
- Reported variants: `CATT` (architecture only), `CATT+TCT` (full proposal), `TCN+TCT`
  (method on a strong baseline, to show TCT is architecture-agnostic).

## Statistical analysis

`ml_pipeline/analyze_results.py` (run automatically as the pipeline's analysis stage) writes
`analysis/REPORT.md`, `stats.json` and `cd_diagram.png`: Friedman test over datasets with Nemenyi
critical difference (Demsar, 2006); paired Wilcoxon signed-rank tests over (dataset, seed) for the
proposed models vs. every baseline (Holm-corrected); the effect of TCT on CATT and TCN (RMSE,
RMSE<=30, TCE, last-window PHM); continuous vs. last-window ranking agreement (Kendall tau); and the
TCT component ablation.

## Published consistency / filtering baselines

Run in the extended-ablation stage (`--with-tct-ablation`), on the Transformer and TCN backbones,
with the same trainer and budget as every other model (all loss weights 1.0):

| Model | Method |
|---|---|
| `X+MVC` | multi-view temporal structure-aware learning (Li, Xia & Liu, *Appl. Sci.* 2026, 16, 8865), implemented from the full text: views = the same trajectory's windows shifted by ±k cycles (k = 3; samples without both shifts excluded from the view losses), L = MSE(view 0) + 0.1·mean Var(μ₋ₖ, μ₀, μ₊ₖ) + 0.2·mean[ReLU(μ₀ − μ₋ₖ + m) + ReLU(μ₊ₖ − μ₀ + m)], m = 0.5 (Table 10; Sec. 3.5 states 0.1). Losses in RUL cycles as in the paper. Inference on the current window only |
| `TGRN`, `TGRN+MVC` | the paper's dual-branch Transformer–GRN backbone (patches, full + early branch, 2 GRNs, SE); unreported sizes set to p = 5, H = 64, L = 2, 4 heads, early = half the patches. `TGRN+MVC` = the paper's full method, `TGRN+Smooth` = its backbone + causal smoothing |
| `X+Mono` | monotonicity constraint: relu(ŷ_later − ŷ_earlier)² for windows of the same unit up to 10 cycles apart |
| `X+Kalman` | causal 2-state constant-velocity Kalman filter (RUL + degradation rate) on the predictions; process noises chosen on validation |
| `X+Smooth` | causal exponential smoothing (the TCT smoothing step alone); strength chosen on validation |

## N-CMAPSS cruise track (native resolution, CruiseBench protocol)

The cycle-level N-CMAPSS sets above average each flight to one row and have only 3–6 test units. The cruise
track (`--with-cruise`, datasets `CRUISE-DS01/02/03/05/07`, output `OUT/cruise/`) evaluates N-CMAPSS at its
native 1 Hz resolution under the protocol of CruiseBench (Cheng & Miao, arXiv:2607.19380, 2026), setting
CruiseBench-eta5-W256-S10, so the numbers are comparable with that benchmark:

| Item | Specification |
|---|---|
| Rows | samples inside the released CPM-N-CMAPSS cruise mask (common-altitude method; one interval per flight; fetched from the CruiseBench repository at a pinned commit, SHA-256 checked) |
| Inputs | W (4) + X_s (14) = 18 channels, min-max scaled on training rows |
| Windows | 256 samples, stride 10, never crossing a flight; label = RUL at the last sample, capped at the η = 5 % cap (DS01 38, DS02 34, DS03 34, DS05 38, DS07 39) |
| Split | official dev / test; 20 % of the dev units (seed 42) held out for validation |
| Scoring | every test window (≈ 36k–101k per dataset); all CRB metrics, Skill@h per flight cycle |
| Training | shared trainer; each epoch visits a fresh random subset of 32,768 training windows; float16 autocast on CUDA |

**Deviation from CruiseBench, on purpose:** CruiseBench has no validation split and reports the best *test* RMSE
over epochs. CRB never selects anything on test, so models train on fewer units and CRB numbers are
conservative. CruiseBench's published TSMixer/TCN/GRU/LSTM numbers are printed next to ours in the report.
Causal smoothing uses the elapsed cycle count between windows (0 within a flight), which is known online. The
multi-view (MVC) and monotonicity baselines are defined on one-window-per-cycle data and are not run here.

**STAR training recipe on this track.** With the shared recipe (lr 1e-3, no warmup) 13 of 15 STAR runs collapsed to
a near-constant predictor (validation RMSE ≥ 0.8 × the constant predictor's), which no other architecture did;
its 20 post-LN attention blocks over 256-step windows need the usual Transformer warmup. STAR therefore uses
lr 5e-4 with linear warmup over 2 epochs on the cruise track only (`CRUISE_STAR_RECIPE`; the cycle-level STAR runs
did not collapse and are unchanged). Each run records its `recipe`; the replaced runs stay in
`cruise/runs.before_rerun.csv` and the report states both. The report also gives the validation–test gap and
per-test-unit errors (`cruise_val_test_gap.csv`, `cruise_per_unit.csv`).

**Cruise cache.** `ml_pipeline/build_cruise_cache.py` (CPU only) downloads N-CMAPSS once and stores the scaled
cruise rows and windows (bit-identical to a fresh build) in `$CRB_CRUISE_CACHE`, so a GPU session can train on
the cruise track without the 15 GB download. `colab_star_fix.ipynb` uses it for the STAR re-run.

## TCT component ablation

`--with-tct-ablation` trains CATT+TCT variants that change exactly one thing: no consistency loss,
no late penalty, no causal smoothing, and consistency weight lambda = 0.3 / 3 (default 1).

## Running

```bash
python ml_pipeline/run_benchmark.py --quick        # smoke test, ~2 min on CPU
python ml_pipeline/run_benchmark.py                # full benchmark (all models, 3 seeds)
python ml_pipeline/run_benchmark.py --datasets FD001 FD004 --models CATT+TCT TCN
python ml_pipeline/run_benchmark.py --out results/crb   # custom output dir (resumable)
```

On Google Colab use `colab_run.ipynb` (T4 GPU): code comes from this GitHub repo and results go
to the Google Drive of whoever runs it (`My Drive/CRB/results`). Runs are appended to `runs.csv`
one at a time, and re-running the same command **resumes** (finished runs are skipped).
N-CMAPSS is not on GitHub; `python run_pipeline.py --all` (the notebook default) downloads the five
benchmark files from NASA (~15 GB, streamed and CRC-checked) and includes them.

Outputs (`ml_pipeline/results/benchmark/` or `--out`):

- `runs.csv` — one row per (dataset, model, seed) with every metric
- `leaderboard.csv`, `LEADERBOARD.md` — mean ± std per dataset, ranked by continuous RMSE
- `leaderboard_avg_rank.csv` — average rank across datasets
- `config.json` — exact settings, device and torch version

## Adding a model

Add an entry to `make_model()` in `ml_pipeline/run_benchmark.py`. A model needs
`fit(X, y, X_val, y_val)` and `predict(X)` on `(N, T, F)` windows. Optionally:
`uses_units = True` to receive `units=` / `val_units=` in `fit`, and `postprocess(pred, units)`
for causal trajectory post-processing. New PyTorch architectures can be registered in
`models/deep.py::ARCHS` and trained with `DeepRUL` to get the identical training budget.
