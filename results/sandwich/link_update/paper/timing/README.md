# Run time: NeuralPLSI with the scale-adjusted sandwich against PLSI with its bootstrap

How long does each method take to give intervals on one thread? NeuralPLSI is fitted by minibatch AdamW
with the frozen correction, then the scale-adjusted sandwich is computed. SplinePLSI (PLSI) is fitted,
then its pairs bootstrap runs with 1,000 refits. The run, on 2026-12-20, took 3.0 hours on one
Apple M4 laptop.

**In one sentence.** On one thread of an Apple M4, the NeuralPLSI fit plus the scale-adjusted sandwich took a
median of 0.12–0.17 s at n = 2,000 and 2.1–2.9 s at n = 100,000. The sandwich itself took at most 0.13 s.
PLSI's fit plus a 1,000-refit bootstrap took 1.1–3.5 minutes at n = 2,000 and 1.2–2.3 hours at
n = 100,000, 600 to 3,700 times as long.

## Findings

1. **Complete:** 81 of 81 datasets, with no failed step.
   - The scale-adjusted sandwich (spline) dropped no direction and flagged no large step.
   - Its largest scaled condition number was 5.7e9, below the 1e12 limit.
   - Every PLSI fit converged.
2. **The sandwich is a small part of the cost.** At n = 100,000 the spline sandwich took 0.04–0.13 s,
   against 1.6–4.2 s for the fit.
3. **PLSI's bootstrap dominates.** The ratio of PLSI's time to NeuralPLSI's (medians over datasets)
   grows from 610–1,480 at n = 2,000 to 1,550–3,670 at n = 100,000. Binary and Cox outcomes cost PLSI
   two to three times what continuous outcomes do.
4. **Multiplying up from the first draws checks out.** At n = 2,000, where the full 1,000 refits ran:
   - The first 50 draws × 20 came to 0.995 of the measured time (median over 27 datasets; range
     0.89–1.08).
   - The first 20 draws × 50 came to 1.016 (range 0.87–1.60).
   - n = 100,000 uses 20 draws, so its 1,000-refit times are good as medians but rough for any one
     dataset.

## Results

Medians over 9 datasets (3 links × 3 seeds). Times are wall-clock on one thread. The ratio is
(PLSI fit + bootstrap) / (NeuralPLSI fit + spline sandwich), per dataset, median (range).

| n | Outcome | NeuralPLSI fit | Scale-adjusted sandwich (spline) | PLSI fit | PLSI bootstrap, 1,000 refits | Ratio |
|---|---|---|---|---|---|---|
| 2,000 | continuous | 0.12 s | 0.002 s | 0.07 s | 69 s | 610 (440–870) |
| 2,000 | binary | 0.12 s | 0.002 s | 0.19 s | 210 s | 1,480 (1,230–2,230) |
| 2,000 | Cox | 0.17 s | 0.003 s | 0.20 s | 187 s | 1,140 (910–1,530) |
| 20,000 | continuous | 0.42 s | 0.008 s | 0.67 s | 13 min* | 1,790 (990–2,200) |
| 20,000 | binary | 0.47 s | 0.009 s | 1.5 s | 30 min* | 3,660 (2,480–5,110) |
| 20,000 | Cox | 0.64 s | 0.018 s | 1.8 s | 27 min* | 2,960 (2,030–3,120) |
| 100,000 | continuous | 2.8 s | 0.038 s | 3.4 s | 72 min† | 1,550 (1,100–2,570) |
| 100,000 | binary | 2.2 s | 0.039 s | 6.7 s | 139 min† | 3,670 (2,520–5,800) |
| 100,000 | Cox | 2.0 s | 0.11 s | 8.8 s | 138 min† | 3,650 (2,230–4,490) |

\* the first 50 refits × 20. † the first 20 refits × 50.

The sandwich with the scale terms only (`adjust='scale'`) took 0.002–0.06 s. The sandwich at the fit
(`adjust='none'`, here the frozen one) took 0.002–0.15 s. Both are in `tables/timing_summary.csv`, with
the minimum and maximum of every column.

## Design

| | |
|---|---|
| Datasets | the main simulation's independent design: continuous, binary and Cox outcomes; linear, sigmoid and threshold links; 8 exposures, 3 covariates; n = 2,000, 20,000 and 100,000; data seeds 0–2 (`link_design.make_data`) |
| NeuralPLSI | `NeuralPLSI(optimizer='adam_frozen', hidden_units=32, ...)` with the main simulation's settings (`link_experiment.TRAIN`, fit seed 1337) |
| Sandwich | `inference_sandwich(X, Z, y, adjust=...)` for `'none'`, `'scale'` and `'spline'` (the default, m = 6), on the fitted model |
| PLSI | `SplinePLSI(family).fit(..., random_state=seed)` with the package defaults |
| PLSI bootstrap | `inference_bootstrap(n_samples=k, random_state=seed, n_jobs=1)`, the link on 121 points from −3 to 3, as in [plsi_bootstrap](../plsi_bootstrap/README.md) |
| Refits timed | 1,000 at n = 2,000, plus the first 20 and the first 50 as a check; the first 50 at n = 20,000; the first 20 at n = 100,000. The draws are the same for any B, so the first k are those of a 1,000-refit run |

**How the times were taken:**
- **One process, one step at a time, on one thread.**
  - OpenMP, OpenBLAS, MKL and Accelerate were limited to one thread before NumPy loaded.
  - The engine's fits are single-threaded, and the bootstraps ran with `n_jobs=1`.
  - CPU time never exceeded wall time (CPU/wall at most 1.001), so no step used a second thread.
  - Two steps fell below 0.98: a PLSI fit at 0.93 and one 20-refit bootstrap at 0.89. That process waited for
    the CPU, so its wall time is inflated. The bootstrap is the n = 2,000 dataset whose 20-refit
    extrapolation came out 1.60 (1.42 by CPU time).
- **Outside the times:** data generation. A warm-up dataset (n = 500) ran first, so the engine's
  loading is not timed either.
- **The fit includes the frozen correction.** The engine runs AdamW and the frozen correction's Newton
  steps (2–5, usually 3) in one call, so the two are not timed apart.
- **Timed before the frozen correction's safeguards.** The run used the engine as it was on
  2026-12-20. The safeguarded fit (NeuralPLSI's docstring, added afterwards) also runs the
  correction's convergence test, which costs about one frozen sandwich: the `sandwich_none` column,
  0.002–0.15 s. A fit is refit only when it fails that test. In the main simulation's independent
  design, no saved fit at n ≥ 2,000 failed it (the safeguard check, see the
  [main README](../../main/README.md#post-hoc-checks)), so the timed sizes would add only the test.
  These times were not rerun.
- **The machine:** an Apple M4 laptop, macOS 26.3, Python 3.11.14, NumPy 2.2.6 with Accelerate. It is
  the same kind of machine as [results/scalability](../../../../scalability/README.md), which times the
  fits alone, sigmoid link only. Other work on the laptop could have slowed some steps.
- **The data:** the generator's draws depend on the LAPACK build, so these datasets follow the main
  simulation's design and seeds but are not its exact datasets, which were generated on BigPurple.

## Files

| File | Contents |
|---|---|
| `tables/timing_summary.csv` | per n and outcome: median, minimum and maximum of every step, the totals and the ratio |
| `tables/timing_records.csv` | per dataset: every step's wall time and CPU/wall ratio, the 1,000-refit time and how it was obtained |
| `tables/extrapolation_check.csv` | at n = 2,000: the first k refits × 1000/k over the measured 1,000, for k = 20 and 50 |
| `tables/checks.json` | completeness, errors (none), the CPU/wall range and the extrapolation check |

The per-dataset records (`records.jsonl`, with the fits' diagnostics) and the machine record (`run.json`)
are with the run's records (see Reproduce).

## Reproduce

Run id `timing_v1`; records under `output/sandwich/link_update/timing_v1/` (not in git).

```bash
PYTHONPATH=python:reproduce/sandwich python reproduce/sandwich/inference_timing.py run         # about 3 hours; resumes
PYTHONPATH=python:reproduce/sandwich python reproduce/sandwich/inference_timing.py summarize   # writes tables/
```
