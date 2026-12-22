# Test: an index term in the scoring step (arm `both_index`)

Does adding the index u = Xβ̂ as one more column of the scoring step fix the γ intervals when the
covariates depend on the exposures, without a cost when they are independent? Arm `both_index`
(v, j and u) against `both` (v, j) and `fixed` (Naive). Run on 2026-12-22 in three parts: A, the main
tables' 135,000 saved fits rescored (no refits); B, 18,000 new fits of a new design; C, NHANES with
age standardized. Every part is complete and validated.

## Findings

Coverages are out of 500 datasets (Monte Carlo SE about 0.010 at 0.95). The criteria, fixed by the
user before the runs:

- **C1.** Independent design, n ≥ 2,000: `both_index` coverage no worse than `both` beyond Monte
  Carlo error, and its standard errors at most about 5% larger in the median cell.
- **C2.** `linear_dep` and `joint_dep`, n ≥ 2,000: γ coverage of `both_index` close to 0.95 and not
  falling as n increases; β coverage no worse than `both`'s.
- **C3.** Failures no more than for `both`, also with the linear link, where v, j and u are nearly
  collinear; dropped columns and condition-limit failures reported by cell.
- **C4.** `even_dep`, `kink_dep` and `step_dep` for information only: the index term is not expected
  to fix them.

*Reading chosen after the results:* "beyond Monte Carlo error" is taken as a paired difference on the
same datasets of more than two of its Monte Carlo SEs (`tables/paired.csv`). C1's verdict is the same
under any reading.

1. **Independent design, n ≥ 2,000: no cost. Met.** `both_index` and `both` give the same intervals:
   coverage differs by −0.6 to +0.4 points on the same datasets, never beyond 2 Monte Carlo SEs
   (504 cell-quantity comparisons). The SEs are equal to three decimals in every cell (median
   ratio 1.000, largest 1.000).
2. **`linear_dep` and `joint_dep`, n ≥ 2,000: γ restored, β unchanged. Met, with these exceptions.**
   - **Exceptions.** 9 of 180 γ values (`linear_dep`) and 3 of 81 (`joint_dep`) are below 0.93, the
     lowest 0.918. In one cell of each design the coverage falls from n = 2,000 to 100,000 by more
     than 2 Monte Carlo SEs. Two falls in 72 such comparisons is about what chance gives
     (interpretation).
   - **The two lowest `linear_dep` values** (Cox γ∥ at n = 100,000, 0.918 and 0.922) equal the
     independent design's `both` in the same cells exactly. The dependence designs keep the
     independent datasets and only rotate Z, so these are the known shortfall of those datasets, not
     an effect of the index term. `joint_dep`'s lowest (continuous γ1 at n = 100,000, 0.918 and
     0.922) has no such explanation: that design has its own data.
   - `linear_dep`: `both_index` covers γ at 0.918–0.964 (`both` 0.622–0.964, `fixed` from 0.474).
     The request's example, continuous threshold γ2, goes from 0.640 under `both` to 0.954 at
     n = 100,000; under `both_index` it is 0.928–0.964 at every n.
   - `joint_dep`: `both_index` covers γ at 0.918–0.970 (`both` 0.706–0.970, `fixed` from 0.556).
   - **Along n:** from n = 2,000 to 100,000 `both_index`'s γ coverage changes by −3.2 to +2.6
     points (`linear_dep`) and −3.0 to +2.8 (`joint_dep`). It falls beyond 2 Monte Carlo SEs in one
     cell of each: Cox threshold `gamma_par` (−3.2) and binary sigmoid γ3 (−3.0). `both` falls by up
     to 24.8 and 18.8 points.
   - **β:** never worse than `both` beyond 2 Monte Carlo SEs (0 of 324 and 0 of 243 comparisons;
     differences −0.6 to +1.4 points).
   - **Cost:** γ SEs a median 1.000 times `both`'s, at most 1.14 (`linear_dep`) and 1.07
     (`joint_dep`).
3. **Failures: none. Met.** No arm failed, dropped a column or hit the condition limit in any of the
   306 cells, the linear link included (`tables/failures.csv`).
   - **Conditioning.** `both_index`'s largest scaled condition number is 6.1 × 10⁷ with the linear
     link (`both`: 1.1 × 10⁶), 2.0 × 10⁵ with the sigmoid and 6.0 × 10⁴ with the threshold link,
     against the limit of 10¹².
   - **Part B's fits.** All 18,000 pass the frozen correction's test (`fit.json` of each fit):
     218 after damped steps, and 2 after one restart, both binary threshold at n = 500.
4. **`even_dep`, `kink_dep` and `step_dep` (for information): not fixed, as expected.** γ⊥ at
   n ≥ 2,000 under `both_index`: even 0.640–0.956, kink 0.474–0.954, step 0.814–0.956, against
   0.630–0.952, 0.472–0.954 and 0.790–0.948 under `both`.
5. **Small samples (n = 500 and 1,000, outside the criteria).** `both_index` differs from `both`
   by −1.6 to +19.2 points; it is worse beyond 2 Monte Carlo SEs in 11 of 1,368 comparisons, by at
   most 1.6 points (listed below).
6. **NHANES (`tables/nhanes_index.csv`).** Over the 20 AdamW fits with age standardized, `both` and
   `both_index` agree to within 0.003 on every estimate and 0.0002 on every combined SE. Every
   interval keeps its side of zero under both arms. Sex (Female) includes zero: −0.076 (−0.167,
   0.016) and −0.077 (−0.168, 0.015).

## Decisions fixed before the runs

- **Folder.** The request's name for the main tables exists nowhere in the repository, on Dropbox or
  on the cluster; it is read as the safeguarded main tables (`results/sandwich/link_update/main/`).
  This test sits with the other checks (`checks/index_term/`, moved there on 2026-12-22 at the user's
  request). Nothing in `main/`, the paper tables or the package default is changed.
- **The arm.** `both_index` = `both` plus the index u = Xβ̂ as one more column of the version-1
  design (`reproduce/sandwich/link_update.py`, score version `link_update/3`). Everything else is
  unchanged: the fits, the single scoring step, the sandwich, and the rank and condition limits.
- **Check 1** (`fixed` and `both` reproduce the main tables' numbers on the same fits): every estimate within
  1e-6 of its SE and every SE within 1e-6 relative.
- **Check 2** (`both_index` equals `both_shape` on `linear_dep`): the same tolerances. Both checks are
  in `reproduce/sandwich/link_index.py` (`CHECK1_TOL`, `CHECK2_TOL`).
- **Part A, no refits.** Each saved fit is the one in the main tables' records: its re-refined pilot,
  or else the original or reused one. Before scoring, its model hash must equal the record's, the
  regenerated data must match its fingerprints, and its files must match their hashes. Any missing
  or mismatched fit stops the run.
- **Part C.** No earlier NHANES run had standardized age, so this is a new run.
  - Age is z-scored over the 800 rows for fitting (`--standardize-age`). Every age estimate, SE and
    interval is then divided by age's SD to report it per year. The intercept is at the mean age.
  - The stored-fit gate of the NHANES check (relative 1e-6 against `results/nhanes`) cannot apply:
    standardizing age changes the fits themselves. A check before the run found the L-BFGS
    coefficients 11% apart at most (0.011 absolute), and AdamW β up to 0.027 apart. The difference
    from the stored fit is recorded instead.
- **Part C, combining the 20 AdamW fits.** "Combined standard errors" is not defined in the request
  or in any earlier note. With m = 20 fits, per coefficient:
  - estimate: the mean of the 20 updated estimates. For β the mean vector is then rescaled to unit
    norm, and its SEs are divided by the same norm.
  - combined SE: Rubin's rule, √(W + (1 + 1/m)·B). Here W is the mean of the 20 squared SEs and B
    the variance of the 20 estimates across fits.
  - interval: estimate ± 1.96 × combined SE.
  - W, B and the combined SE are reported as separate columns, so other rules can be applied.
- **Judging.** The criteria under Findings, as the user fixed them, applied after the runs with
  nothing tuned.

## Checks (section 2)

1. **`fixed` and `both` reproduce the main tables.** Over all 135,000 datasets the largest difference is
   0.0, for estimates and SEs alike.
2. **`both_index` equals `both_shape` on `linear_dep`.** Over its 27,000 datasets the largest
   difference is 4.7 × 10⁻¹¹ SE in an estimate and 3.4 × 10⁻¹² in an SE.
3. **Smoke cells and validators.**
   - Part A: 9 datasets of cells 1, 11 and 30 (reused, own and re-refined fits), merged with
     checks 1 and 2 before the array (`validation.smoke.json`).
   - Part B: a smoke run of cells 0 and 26, seeds 0–1, through the validator.
   - Both full runs then passed their validators: Part A 135,000 of 135,000; Part B 18,000 of
     18,000 fits, every arm ok.
4. **The request's pilot (`joint_dep`, threshold, n = 20,000, γ1)**, against the full run's 500
   datasets:

   | Outcome | `fixed` | `both` | `both_index` | pilot (200 datasets) |
   |---|---|---|---|---|
   | Continuous | 0.700 | 0.822 | 0.958 | 0.685, 0.845, 0.940 |
   | Binary | 0.880 | 0.890 | 0.944 | 0.875, 0.865, 0.935 |
   | Cox | 0.936 | 0.930 | 0.950 | |

## Small-sample cells where `both_index` is worse

n < 2,000, more than 2 paired Monte Carlo SEs below `both` (11 of 1,368):

| Design | Outcome | Link | n | Quantity | `both` | `both_index` |
|---|---|---|---|---|---|---|
| kink_dep | continuous | linear | 500 | β4 | 0.950 | 0.938 |
| kink_dep | binary | threshold | 500 | β7 | 0.874 | 0.864 |
| step_dep | binary | threshold | 500 | β1 | 0.820 | 0.808 |
| independent | Cox | linear | 500 | β2 | 0.944 | 0.936 |
| even_dep | Cox | sigmoid | 500 | β4 | 0.930 | 0.914 |
| step_dep | binary | linear | 1,000 | γ⊥ | 0.952 | 0.944 |
| joint_dep | binary | sigmoid | 500 | γ3 | 0.942 | 0.932 |
| joint_dep | binary | threshold | 500 | β2 | 0.838 | 0.830 |
| joint_dep | binary | threshold | 500 | γ2 | 0.936 | 0.928 |
| joint_dep | Cox | sigmoid | 500 | β7 | 0.944 | 0.936 |
| joint_dep | Cox | sigmoid | 500 | γ3 | 0.920 | 0.910 |

## NHANES with age standardized (Part C)

- **Run.** 20 L-BFGS and 20 AdamW fits (seeds 0–19) with age standardized, scored with every arm of
  the NHANES check plus `both_index`; tables in `nhanes/tables/`. Age's mean and SD over the 800 rows
  are 39.2 and 22.86 years.
- **The fits.** All 20 AdamW fits pass the frozen correction's test, none damped or restarted.
- **The stored-fit difference** (recorded, not a gate): route L's primary fit differs from the stored
  raw-age fit by at most 11% relative, with age per year 0.0058 against 0.0055.
- **Side effects of standardizing age, reported but not part of this test.**
  - The AdamW fits vary much less across seeds. In `nhanes_index.csv` the between-fit SD under
    `both` is 0.02–0.26 times the within-fit SE. With age in years (the NHANES check) the spread across
    seeds was a median 0.40 SE.
  - On route L the spline arms hit the condition limit more often: `both_full6` in 15 of 20 fits
    and `both_full10` in 20 of 20, against 0 and 15 in the NHANES check.
- **The table.** `nhanes_index.csv` has the NHANES table's rows, and per arm the estimate, combined
  SE, 95% interval, within-fit SE and between-fit SD, as defined above.

## Files

| File | Contents |
|---|---|
| `tables/coverage.csv` | coverage and its Monte Carlo SE, per run, design, outcome, link, n, arm and quantity |
| `tables/sesd.csv` | mean SE, SD of the estimates and SE/SD with its Monte Carlo SE |
| `tables/estimation.csv` | bias, SD and RMSE of the estimates (Monte Carlo SEs for bias and RMSE) |
| `tables/length.csv` | mean interval length and its paired ratio to `both` |
| `tables/failures.csv` | per cell and arm: ok, reduced rank, failed, condition-limit failures, datasets with a dropped column and dropped columns, failed fits |
| `tables/paired.csv` | `both_index` against `both` on the same datasets: coverage difference with its paired Monte Carlo SE, and the ratio of mean SEs |
| `tables/nhanes_index.csv` | NHANES, the 20 AdamW fits under `both` and `both_index` |
| `nhanes/` | Part C in full (tables and figure, as in `checks/nhanes`) |

Quantities: β1–β8, γ1–γ3, `beta_sum`, `gamma_par` and `gamma_perp`; for `joint_dep` the coordinates
and `beta_sum` only.

## Reproduce

Records under `output/sandwich/link_update/<run id>/` (not in git).
- **Part A** (`index_v1`):
  1. `reproduce/sandwich/link_index_setup.slurm`: tests, manifests, the expected model hashes and
     both smokes.
  2. `link_index.slurm score` as an array over 0–269, then `link_index.slurm merge` (checks 1 and 2).
- **Part B** (`joint_v1`): `link_experiment.slurm J joint_v1` as arrays over 0–35, then
  `link_validate.slurm experiment:joint_v1`. The design is `link_design.joint_data`.
- **Part C** (`inference_v5`): `python reproduce/nhanes_inference.py --standardize-age --index-arm
  --out results/sandwich/link_update/checks/index_term/nhanes`.
- **Tables:** `PYTHONPATH=python:reproduce/sandwich python reproduce/sandwich/summarize_index.py
  tables`, then `... summarize_index.py nhanes`.
- **Code version:** score version `link_update/3`. The jobs ran on BigPurple on 2026-12-22 (setup
  31298694, scoring 31298695–6, merge 31298697, fits 31298698–700, validator 31298701).
