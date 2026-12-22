# Main simulation: does one scoring step repair the intervals after an AdamW fit?

NeuralPLSI is fitted by minibatch AdamW with the frozen correction. The 95% intervals for the exposure
weights β and the covariate effects γ then come from several sandwich methods, and each is checked
against the truth. Run on 2026-12-17 on BigPurple; every run is complete and validated. The plan,
with the expectations checked below, was written before any fit. On 2026-12-21, after these results, the frozen
correction gained safeguards (finding 7). Every fit that fails its test was re-refined, and the
bootstrap rerun where such fits were common. The tables and figures are from those runs.

| | |
|---|---|
| Model | g(Xᵀβ) + Zᵀγ: 8 exposures X, 3 covariates Z, a 2 × 32 network for g |
| Outcomes | continuous, binary, Cox |
| True links g | linear, sigmoid, threshold |
| Covariate designs | independent; or exposures that depend on Z through a linear, even, kink or step shape |
| Sample sizes | 500, 1,000, 2,000, 5,000, 20,000, 100,000 |
| Datasets | 500 per cell, 135,000 in all |
| Checks on the same datasets | a full-batch L-BFGS fit with the full sandwich, and SplinePLSI estimates (independent design, n ≤ 20,000: 22,500 datasets); the pairs bootstrap with 500 refits (independent design, n ≤ 2,000, 200 datasets per cell: 5,400) |

The method names (Naive, Scale, Spline) and the quantities covered (β, Σβ, γ∥, γ⊥) are
explained in the [overview](../README.md#methods).

## Findings

Coverages are out of 500 datasets (Monte Carlo SE about 0.010 at 0.95).

1. **Failures: almost none.** No fit failed (0 of 135,000 AdamW, 22,500 L-BFGS and 5,400 bootstrap
   fits, nor any re-refinement or rerun bootstrap of finding 7). 44 of 2.7 million interval computations failed, all with the linear link and all as
   "ill-conditioned information": 40 of the 10-knot Spline variant, 3 of Spline and 1 of a spline
   variant.
2. **The Naive interval breaks down as n grows.** With the link held fixed, γ∥ coverage at
   n = 100,000 is 0.62–0.73 for Cox and 0.75–0.91 for binary outcomes. Σβ coverage falls with n for
   every outcome and link, down to 0.556 (continuous outcome, linear link).
3. **Scale and Spline restore coverage when exposures and covariates are independent, from
   n = 2,000.** Of the 180 summary coverages from n = 2,000 on, 17 for Scale and 18 for Spline
   are more than 2 Monte Carlo SEs below 0.95. The lowest is 0.918. They are:
   - binary outcomes with the threshold link: β and Σβ, 0.924–0.942;
   - continuous outcomes: γ∥ 0.920–0.926 at n = 20,000 and the γ block 0.935–0.937 at n = 5,000,
     both equally low in every method, the full-batch fit included, which points to the shared
     datasets rather than to a method; also, with the threshold link, the γ block at n = 20,000
     (0.937, Scale) and β (0.936–0.941);
   - Cox γ∥ at n = 100,000 with the sigmoid and threshold links, 0.918–0.924;
   - for Spline only, binary γ⊥ with the linear link at n = 20,000 (0.926) and the Cox γ block
     with the threshold link at n = 100,000 (0.936).
4. **When exposures depend on the covariates, the spline directions are needed.** Naive loses γ⊥
   under every dependence shape (n = 100,000: 0.29–0.87). Scale loses it under the even, kink
   and step shapes (0.47–0.91), and under the linear shape with the threshold link (0.62–0.85).
   Spline stays within 0.016 of an oracle that is given the true shape (0.910–0.966 for
   n ≥ 1,000). Its γ⊥ intervals are 1.01–1.25 times as long as Scale's.
5. **Small samples (n ≤ 1,000) remain hard.** With binary and Cox outcomes, Σβ and γ fall short in
   every method. At n = 500 the percentile bootstrap covers γ∥ and Σβ better (by 3–15.5 points), with
   intervals mostly 0.97–1.30 times as long as Scale's (up to 1.8).
6. **The full-batch L-BFGS fit with the full sandwich** covers every quantity at 0.938–0.964 at
   n = 2,000 and 0.924–0.974 at n = 5,000–20,000, but not at n = 500 (β 0.73–0.94).
7. **The frozen correction's safeguards (added after these results).** The safeguards are damped
   Newton steps, a convergence test, and up to three restarts (NeuralPLSI's docstring).
   - **Who fails.** The test fails at 1,052 of the 135,000 saved fits, all at n ≤ 2,000; 795 are
     binary threshold.
   - **All re-refined; all now pass.** 1,017 passed without a restart (all but a few after damped
     steps) and 35 after one restart.
   - **Independent design: coverage barely moves.** Its 98 failing fits change coverage by at most
     1.4 points on the summary quantities and 2.4 on single coordinates, all at n ≤ 1,000.
   - **Dependence designs: some cells move a lot.** The other 954 failing fits are concentrated
     there, up to 47% of a cell. Changes reach 13.2 points at n = 500, 3.2 at n = 1,000 and 0.2 at
     n = 2,000. The largest are in binary threshold `linear_dep` at n = 500: Spline γ⊥ goes from
     0.626 to 0.758 and Σβ from 0.656 to 0.780. Of the 655 summary coverages that changed, 514
     rose.
   - **SE/SD at n = 500 moves a lot**, because a few unconverged fits had inflated the SD. For Cox
     sigmoid at n = 500, Naive's β block SE/SD rises from 0.60 to 0.93, and Scale's β block RMSE
     drops from 0.075 to 0.050.
   - **Bootstrap.** It was rerun in the four cells where more than 1% of the fits failed. With
     safeguarded refits, its binary threshold intervals at n = 500 are 12% shorter for β and γ∥,
     and γ∥ coverage falls from 0.960 to 0.935.

![Coverage of the 95% intervals, independent design](figures/coverage_independent.png)

*Coverage of the 95% intervals, independent design. Rows: outcome and true link. Columns: the
quantity covered. Dashed line: 0.95. Bars: ±1.96 Monte Carlo SE.*

## Files

| File | Contents |
|---|---|
| `figures/coverage_independent.{pdf,png}` | the figure above |
| `figures/coverage_dependence_gamma_perp.{pdf,png}`, `…_gamma_par.{pdf,png}` | coverage of γ⊥ and γ∥ in the four dependence designs |
| `tables/summary.md` | the main coverage tables for Naive, Scale, Spline and the full-batch fit |
| `tables/coverage.csv` | coverage and its Monte Carlo SE per cell, method and quantity |
| `tables/length.csv` | mean interval length, and its ratio to Scale's |
| `tables/estimation.csv` | bias and RMSE of the estimates, and the RMSE of the fitted link |
| `tables/sesd.csv` | mean SE over the SD of the estimates |
| `tables/diagnostics.csv` | variance-inflation and Hausman diagnostics; the full-batch fit's Newton steps and Hessian |
| `tables/selection.csv` | which method the automatic rule chose |
| `tables/failures.csv` | failure counts and reasons |
| `tables/decomposition.csv` | the part of each method's error that comes from the link (computed with the truth) |
| `tables/bootstrap.csv`, `tables/bootstrap_paired.csv` | bootstrap coverage and length, alone and paired with the other methods |
| `tables/safeguard.csv` | per cell: fits failing the frozen correction's test, and the outcome of their re-refinement (finding 7) |
| `posthoc/` | splits by how far each fit landed from the truth, and how far each frozen correction stopped from its optimum, written after the results |

## Reproduce

Run ids:
- `core_v1`: AdamW fits and every interval method.
- `fullbatch_v1`: full-batch fits and SplinePLSI.
- `bootgrid_v1`: the bootstrap.
- `safeguard_v1`: `core_v1` with every fit that fails the frozen correction's test re-refined.
- `safeguard_boot_v1`: `bootgrid_v1`'s four rerun cells.

Their records are under `output/sandwich/link_update/<run id>/` (not in git).
- Fits, on the cluster: `reproduce/sandwich/link_core_setup.slurm`, then
  `link_experiment.slurm U core_v1`, `link_fullbatch.slurm` and `link_bootstrap.slurm bootgrid_v1`.
- The safeguards: `link_safeguard_setup.slurm`, then `link_safeguard.slurm` with `check` (array
  0–269), `refine` and `merge`. Then `link_bootstrap.py manifest --run-id safeguard_boot_v1
  --core-run safeguard_v1 --stop 200 --replicates 500 --cells 5 6 7 14`,
  `link_bootstrap.slurm safeguard_boot_v1` (array 0–3) and its validator.
  `link_safeguard.py table` writes `tables/safeguard.csv`.
- Tables and figures: `PYTHONPATH=python:reproduce/sandwich python reproduce/sandwich/summarize_core.py`
  (defaults `safeguard_v1`, `fullbatch_v1`, `bootgrid_v1` and `safeguard_boot_v1`; on the cluster in
  `link_safeguard_summary.slurm`). Add `--figures-only` to redraw the figures from the tables, and
  `--run-id core_v1 --bootstrap bootgrid_v1` for the tables before the safeguards.

## Detailed results

*Written after the run, in the run's own terms: method and target codes are explained in the [glossary](../README.md#methods), and file names refer to `tables/`, `figures/` and `posthoc/`.*

**Status.** Run on 2026-12-17 on BigPurple; all three runs are complete and validated. (The run ids
that name their record folders are under Reproduce.)
- **The original fits:** 135,000 datasets (116,400 new fits and 18,600 reused pilots); every fit and
  every scoring step succeeded, and every reused seed passed the reuse check.
- **The full-batch run:** 22,500 datasets; every L-BFGS fit, full sandwich and PLSI fit returned.
- **The bootstrap run:** 5,400 datasets × 500 replicates; every original refit equals the original
  fit of its dataset exactly.
- **The safeguarded fits**, added on 2026-12-21 after these results:
  - **Gate.** A fresh fit of seeds 0–9 of every independent cell by the safeguarded engine (540
    fits) gave the original fits bit for bit; 2 of them took damped steps.
  - **Check.** Every one of the 135,000 saved fits was tested as saved: 1,052 fail.
  - **Re-refinement.** All 1,052 failing fits were re-refined from their saved states, rescored by
    every interval method and merged into the original records. No other row changed, and the
    validator found no problems.
  - **Scope.** The rule as specified re-refined the independent design only, so those 98 fits were
    done first. The 954 in the dependence designs followed the same day, at the user's request,
    with the same code. The bootstrap rerun and the no-refinement check involve the independent
    design only, so they are unaffected.
- **The bootstrap rerun:** the bootstrap run's cells with more than 1% failing fits (binary threshold
  n = 500 and 1,000, Cox linear and sigmoid n = 500), rerun with safeguarded refits.
  - Each original fit equals the safeguarded fit in 798 of 800 datasets, and is within
    7 × 10⁻⁷ SE in the other 2.
  - Seven re-refined datasets fall in the bootstrap run's other cells, which were not rerun. For those 7,
    `bootstrap_paired.csv` compares bootstrap draws around the pilot before re-refinement with the
    re-refined fit's intervals.
- Tables and figures: `coverage.csv`, `length.csv`, `estimation.csv`, `sesd.csv`, `diagnostics.csv`,
  `selection.csv`, `failures.csv`, `decomposition.csv`, `bootstrap.csv`, `bootstrap_paired.csv`,
  `summary.md`, `coverage_independent.pdf` and `coverage_dependence_{gamma_perp,gamma_par}.pdf`; post hoc
  tables in `posthoc/` (labelled post hoc wherever they are used below).
- **A quadratic link was dropped.** A fourth link, g(u) = u², was run after this plan was written. It
  was dropped from the study on 2026-12-17 and its results removed: with Cox outcomes 16–43% of the
  AdamW pilots at n = 500, and still 15–19% at n = 20,000 in three of the five designs, ended far from
  the true link (close to a flat link), so every interval method undercovered there. Nothing below
  uses it.

Coverages below are out of 500 datasets with MCSE about 0.010 at 0.95 (0.004–0.006 for the block
averages); exact MCSEs are in the tables. The figures' y-axis stops at 0.6, so lower coverages (several
`fixed` values at n = 100,000) run off the panels.

### Implementation notes (how the plan was carried out)

- **Code.** Study `U` (the original fits) in `link_experiment.py` (cells in `link_design.cells('U')`, ordered by n: tasks 0–134
  n ≤ 2,000, 135–224 n = 5,000 and 20,000, 225–269 n = 100,000); `link_fullbatch.py` (new);
  `link_bootstrap.py --core-run`; `summarize_core.py` (new); Slurm scripts `link_core_setup.slurm`,
  `link_fullbatch.slurm`, `link_core_summary.slurm`; tests `reproduce/tests/test_core_study.py`.
- **Reuse.** Every cell of the original fits carries its reuse segments in the manifest (`sources`: pilot run,
  scores run, study, seeds). A reused seed is never refit or rescored: the run regenerates the data,
  checks the source pilot with the source run's fit key (training settings, train seed 1337, engine,
  data seed, data fingerprints, file hashes), checks that the source's native, scores and diagnostics
  files are complete, and writes only `link.json` (the link error) in its own records. The validator reads
  the reused records from the source runs and labels them with their source.
- **One scoring configuration.** The original run scores each design group with the methods of its source runs,
  so the score hashes are those of the reused scores: `b1a323942ee3` (independent, ARMS2) and
  `1e357ae654db` (dependence, ARMS2 + `both_shape`).
- **Data version.** The manifest records the current label
  (`simulate_data(historical RandomState, x_dist)+stress_rotation/2`). The kink and step shapes exist
  only under this label; for normal exposures and the linear and even shapes it generates the same
  datasets as version 1. That a seed gives the same dataset as in the earlier runs is checked directly:
  every reused seed's regenerated data must match the source pilot's fingerprints.
- **Link error.** `link_design.link_error`: d = mean of (ĝ − g₀)² over the 666 points of
  `linspace(−3, 3, 1000)` with |u| ≤ 2 (`main_simulation.py` grid, `plot_inference.py` DENSE = 2; the
  Cox truth anchored at g(0) = 0, as both estimators are), ĝ from the saved pilot model (float32, as in
  the main simulation).
- **`lbfgs_full` contrasts.** `nplsi_sandwich` returns marginal SEs only. The contrast SEs come from the
  same engine call in rotated coordinates: X B′ and Z A′ with the β and γ weights rotated by B and A
  (orthogonal; B's first row is 1/√8, A's rows are the `gamma_par` and `gamma_perp` directions and the
  third coordinate). Neither β nor γ is penalized and the index, link and anchor are unchanged, so the
  objective and the sandwich are equivariant: SE(Σβ) = √8·SE((Bβ)₁), SE(`gamma_par`) = SE((Aγ)₁),
  SE(`gamma_perp`) = SE((Aγ)₂). The rotated weights are float32, so each dataset records the relative
  change of the trace of each block's variance (zero in exact arithmetic). Before the run this was
  checked against an independent torch covariance (`sandwich.py`): binary agreed to 1e-7; continuous
  differed by up to 2% in a fit whose Hessian's smallest eigenvalue was 1e-7, where the engine's own
  SEs are equally sensitive.
- **Coverage denominators.** A dataset whose arm failed, or whose bootstrap failed, counts as not
  covered (decision 4); bias, RMSE, SE/SD and lengths use the datasets where the arm succeeded, and
  `failures.csv` counts the rest.
- **Smoke cells.** The plan names the bootstrap's and fullbatch's Cox cells without a link. The smoke
  used the sigmoid link: its core pilots are reused (from the earlier small-sample study at n = 2,000
  and the grid study at n = 20,000), so the pairing and data checks ran in the smoke; the smoke's own
  cells are at n = 100,000 only.
- **Resources (deviation).** The plan's requests were set before any run; the jobs were sized from
  the smoke and then from measured use (40 workers per task). Measured: core cells at most a few
  minutes each (MaxRSS 7.5 GB at n = 100,000), fullbatch n = 20,000 about 42 minutes, bootstrap cells
  at most 34 minutes, validators under a minute (up to 4.5 GB) and summaries under 6 minutes (0.6 GB).
  The full-batch run at n = 20,000 requested 32 GB (the smoke's 0.65 GB per worker times 40); Slurm
  recorded 5.6 GB, a sampled value that can understate the peak.

### Failures

- **Fits.** None of the 135,000 AdamW pilots, 22,500 L-BFGS fits or 5,400 bootstrap originals failed.
  PLSI returned in all 22,500 datasets and reported non-convergence in 3 (linear link, continuous
  n = 500; linear, Cox n = 20,000; threshold, binary n = 500); they are kept, as in the main simulation.
- **Arms.** 44 arm failures in 2,700,000 arm-datasets, all with the linear link and all for the reason
  "ill-conditioned information" (the condition limit):
  - `both_full10`: 40 (38 at n = 100,000, one at Cox `kink_dep` n = 1,000, one at continuous
    `step_dep` n = 2,000); at most 6 of 500 in a cell (binary `even_dep`, `kink_dep` and `linear_dep`
    at n = 100,000).
  - `both_full6`: 3, continuous n = 100,000 (`independent`, `linear_dep`, `kink_dep`); one in 500 each.
  - `both_spline10`: 1, continuous `kink_dep` n = 100,000.
  - `fixed`, `both` and the other arms: none. No arm dropped a column under the rank policy in any cell.
- **Bootstrap.** No replicate set failed, in the bootstrap run or its rerun.
- **Safeguards.** All 1,052 re-refinements passed the test (35 after one restart).

### Expectations

1. **Naive along n: met for `gamma_par` and the independent `gamma_perp`; partly met for `beta_sum`.**
   - `fixed` `gamma_par`, binary and Cox, from n = 2,000 to 100,000: binary 0.948 → 0.910 (linear),
     0.916 → 0.752 (sigmoid), 0.912 → 0.830 (threshold); Cox 0.910 → 0.734, 0.866 → 0.620,
     0.900 → 0.710. n = 5,000 lies between 2,000 and 20,000 in all six. Below n = 2,000 the fall is
     not monotone: n = 500 sits below n = 1,000 in every cell.
   - `beta_sum` falls from n = 2,000 to 100,000 for every outcome and link (continuous linear
     0.864 → 0.556, the largest loss). n = 5,000 lies between 2,000 and 20,000 in 5 of 9; in binary
     sigmoid and threshold and Cox linear and sigmoid, n = 20,000 sits 1.4–2.2 points above n = 5,000
     (about one SE of the difference).
   - Independent `gamma_perp` stays at 0.928–0.964 under `fixed`.
2. **Spline, independent design: met with the predicted exceptions, and two more.**
   - From n = 2,000 on, `both_full6` is below 0.95 by more than 2 MCSE in 18 of 180 summary values
     (`beta_block`, `gamma_block`, `gamma_par`, `gamma_perp`, `beta_sum`), and above by more than
     2 MCSE in 7.
   - Predicted: binary threshold `beta_block` 0.927, 0.935, 0.938 at n = 2,000, 5,000 and 20,000, and
     also 0.942 (0.004) at n = 100,000; `beta_sum` 0.924 at n = 2,000 and 0.926 at n = 5,000.
   - Not predicted:
     - Continuous `gamma_par` 0.920–0.926 at n = 20,000 and `gamma_block` 0.935–0.936 at n = 5,000, for
       all three links and every arm (`lbfgs_full` included). One seed gives the same X, Z, u and noise
       for every link, so these are one seed-set event seen three times (expectation 5), not three.
     - Cox `gamma_par` 0.918–0.932 at n = 100,000 in `both` and `both_full6` for all three links, the
       same seed-set reading (expectation 5).
     - Continuous threshold `beta_block` 0.939 (n = 2,000) and 0.941 (n = 100,000); binary linear
       `gamma_perp` 0.926 at n = 20,000.
   - n ≤ 1,000: `beta_sum` and γ with binary and Cox fall short in every arm, as predicted. The β block
     is also short for continuous and Cox at n = 500 (0.930–0.937) and continuous threshold at
     n = 1,000 (0.922); not predicted.
   - n = 500 Cox `gamma_par`: `both_full6` 0.896, 0.872, 0.888 against `both` 0.920, 0.900, 0.912
     (linear, sigmoid, threshold), as predicted (the sigmoid and threshold cells are the reused
     datasets of the earlier small-sample study).
   - Coordinates from n = 2,000 on: 13 of 396 more than 2 MCSE below 0.95, 5 of them binary threshold.
3. **Linear link: no rank-policy losses; a few condition-limit failures.**
   - No arm lost a column to the rank policy. The failures are the 44 listed above, 42 of them at
     n = 100,000 and 40 of them `both_full10`.
   - Naive loss with the linear link at n = 100,000: `gamma_par` 0.910 (binary) and 0.734 (Cox);
     `beta_sum` 0.556 (continuous), 0.804 (binary), 0.658 (Cox), the lowest `beta_sum` of the three
     links for continuous and Cox.
4. **Dependence designs: met for `fixed`, `both_full6` and `both_shape`; one unpredicted loss for
   `both`; the length prediction not met.**
   - `fixed` loses `gamma_perp` under all four shapes (n = 100,000: `linear_dep` 0.474–0.774,
     `even_dep` 0.472–0.874, `kink_dep` 0.288–0.868, `step_dep` 0.510–0.862). The loss grows from
     n = 2,000–5,000 on; n = 500 is also low (0.41–0.94), below n = 1,000 in most cells.
   - `both` loses `gamma_perp` under even, kink and step (n = 100,000: 0.630–0.896, 0.472–0.886,
     0.790–0.914).
   - Not predicted: under `linear_dep` with the threshold link `both` also loses `gamma_perp`
     (n = 100,000: 0.622 continuous, 0.720 binary, 0.850 Cox; 0.75–0.94 at n = 2,000–20,000). With the
     linear and sigmoid links `both` holds there (0.924–0.964).
   - `both_full6` against `both_shape`, `gamma_perp`, n ≥ 1,000: largest difference 0.016 over 180
     cells; `both_full6` 0.910–0.966 and `both_shape` 0.908–0.964, the low end at binary threshold
     `linear_dep` n = 1,000 in both.
   - `both_full10` with the threshold link: no condition-limit failure. Its 33 dependence-design
     failures are all with the linear link.
   - Length: at n = 500 `both_full6` is 1.01–1.21 times as long as `both` for `gamma_perp`. The ratio
     is not largest at n = 500: with the linear and sigmoid links it grows to 1.23 and 1.25 at
     n = 100,000, and only with the threshold link does it fall (1.19 → 1.15).
   - At n = 500 `both_full6` is short for binary threshold `linear_dep` (0.758; `both_shape` 0.766) and
     `step_dep` (0.874), and for Cox (0.898–0.936; more than 2 MCSE below 0.95 in 7 of the 12 Cox
     cells).
5. **Seeds 0–499: not testable from the tables; consistent.** The cells named in expectation 2 (continuous
   γ at n = 5,000–20,000, Cox `gamma_par` at n = 100,000) sit 0.02–0.03 below 0.95 in every arm and link,
   in line with the seed-set effect; the tables do not split seeds 0–199 from 200–499.
6. **Full batch: met at n = 2,000, not at n = 500; no ridge effect visible in coverage.**
   - n = 2,000: every target 0.938–0.964. n = 1,000: 0.930–0.972 except binary threshold `beta_block`
     0.891 and `beta_sum` 0.900. n = 500: `beta_block` 0.726–0.944 and `beta_sum` 0.728–0.940 (binary
     threshold the lowest), Cox `gamma_par` 0.918–0.926.
   - n = 5,000 and 20,000: `gamma_par` 0.924–0.962 and `beta_sum` 0.924–0.974. Continuous `gamma_par`
     0.924–0.934 matches the AdamW arms' on the same datasets (0.920–0.932), so no ridge-specific loss
     shows.
   - Link RMSE: `lbfgs_full` keeps falling with n except Cox threshold, where it stays at 0.19 from
     n = 2,000 to 20,000 (0.191, 0.185, 0.186), consistent with a bias that does not shrink with n.
     AdamW: 0.314 → 0.194 → 0.139 at n = 2,000, 20,000, 100,000.
   - Newton step: median 0.01–0.21 SE; share above 1 SE up to 10% (Cox threshold n = 20,000). The
     smallest Hessian eigenvalue is non-positive in 5–55% of datasets per cell.
   - Contrast SEs: in 882 of 22,500 datasets (0–17% per cell, most at n = 500) the rotated sandwich
     changed a block's variance trace by more than 10⁻³, up to 145-fold in one dataset; 355 of them are
     at n = 500 and 61 at n = 20,000. Post hoc (`reproduce/sandwich/posthoc_fullbatch.py`,
     `posthoc/rotation.csv`): leaving those datasets out changes `lbfgs_full` contrast coverage by at most 0.013 in any cell;
     their contrast SEs are larger (median up to 2.6 times the cell's).
   - PLSI estimation: from n = 2,000 on, β block RMSE within 5% of `lbfgs_full`'s with the linear and
     sigmoid links and 4–21% above it with the threshold link; at binary n = 500, 0.164, 0.083, 0.213
     against 0.118, 0.074, 0.138. PLSI link RMSE at binary n = 500 is
     1.41 (0.16), 1.63 (0.41) and 2.20 (0.62), driven by a few datasets, and with the threshold link it
     stays high as n grows (continuous 0.080, Cox 0.26 at n = 20,000).
7. **Bootstrap: the n = 500 prediction met; the n = 800 range holds in 100 of 135 values.**
   - Percentile minus `both`, summary targets: within −0.5 to +2.5 points in 100 of 135 values.
     Outside: 22 of the 45 at n = 500, all above except two within 2 MCSE (continuous linear
     `gamma_perp` and `beta_sum`, −1.5 each). At n = 1,000 and 2,000, 13:
     - above: binary threshold `beta_block` and `beta_sum` (+4.0 to +8.0, where `both` is short),
       Cox `gamma_par` and `gamma_perp` (+3.5 to +5.0), continuous threshold `beta_sum` +4.0 and
       binary sigmoid `gamma_perp` +3.0 (n = 1,000), binary linear `beta_sum` +4.0 (n = 2,000);
     - below: binary threshold `gamma_perp` −2.0 (1.2) and `gamma_par` −1.0 (0.7) at n = 1,000, and
       Cox threshold `beta_block` −1.2 (0.45) at n = 2,000.
   - n = 500: the bootstrap covers better for binary and Cox `gamma_block`, `gamma_par` and `beta_sum`
     (+2.3 to +15.5 points); not for `gamma_perp` (0.0 to +2.0).
   - Length, percentile over `both`: 0.97–1.17 for most targets; Cox `gamma_par` 1.07–1.17 (7.7% at
     n = 800); `beta_sum` 1.02–1.30 (binary threshold 1.29–1.79); continuous and binary threshold
     `beta_block` 1.08–1.37.

### Post hoc checks

Written after the results; not part of the plan. The first two condition on the truth, so
they describe the runs and are not methods; the third uses the fits alone. All three were
computed on the original fits, before the safeguards of finding 7.

- **Pilots far from the truth** (`reproduce/sandwich/posthoc_link_spread.py`,
  `posthoc/link_spread.csv`): the share of AdamW pilots with link error d > 1 is at most 0.118
  of a cell at n = 500 (binary threshold `linear_dep`), at most 0.018 at n = 1,000, 0.002 at 2,000 and
  none from 5,000. Leaving them out raises n = 500 independent `both_full6` coverage by at most 2.7
  points (binary sigmoid `beta_sum` 0.930 → 0.957); the n = 500 Cox `gamma_par` shortfall remains
  (0.889–0.897 among the near fits). So they do not explain the small-n shortfalls of expectation 2
  (checked for the independent design and `both_full6` only); expectation 7 was not examined this way.
  For binary at n = 500, d > 1 is a weak split: in binary threshold `linear_dep` 0.708 of the pilots
  have cos(β̂, β₀) < 0.9 (median 0.788) against 0.118 with d > 1, so the index is poorly estimated in
  most fits there, not only in the far ones (at n = 1,000 the largest such share is 0.146).
- **L-BFGS fits far from the truth** (`posthoc/lbfgs_far.csv`): 1 of 22,500 (binary
  threshold, n = 500), so they do not explain the `lbfgs_full` shortfall at n = 500 in expectation 6.
- **Frozen corrections that stopped short** (`reproduce/sandwich/posthoc_correction.py`,
  `posthoc/frozen_correction.csv`, written on 2026-12-21, no refits).
  - **No fit hit the iteration limit.** None of the 135,000 AdamW pilots used all 50 Newton
    iterations of the frozen correction; the most was 14.
  - **Remaining step:** the step left at the corrected fit, measured by the frozen sandwich in SE units (the
    larger of β's and γ's), exceeds 0.01 SE in 1,020 fits and 1 SE in 645. The median over all fits is
    1e-6 SE.
  - **All at n ≤ 2,000:** 836 at n = 500, 175 at n = 1,000 and 9 at n = 2,000, the last two binary only.
    From n = 5,000 the largest is 8.3e-5 SE.
  - **Binary threshold** accounts for 422 of the 645 above 1 SE.
  - **Hessian:** the frozen Hessian's eigenvalue nearest zero is ≤ 0 (not positive definite) in 849 fits,
    all at n ≤ 2,000. That is a lower bound: a negative eigenvalue farther from zero than the smallest
    positive one would be missed. Only 14 of them have a remaining step under 0.01 SE, so 1,034 fits
    have either flag. No fit reached the iteration cap.
  - **Independent design:**
    - n = 500: 85 of 4,500 flagged, 53 of them binary threshold.
    - n = 1,000: 12 flagged, all binary.
    - From n = 2,000: none, and the eigenvalue nearest zero is at least 0.013.
  - **Follow-up: the safeguard's test** (finding 7) checks positive definiteness by
    a Cholesky factorization, which also catches the eigenvalues missed above.
    - 1,052 fits fail it, all of them not positive definite (against 849 by the eigenvalue nearest
      zero).
    - 1,020 have a remaining step of at least 0.01 SE, as above.
    - Every cell has at least as many failing fits as flagged fits; the 18 extra fits are 1 in the
      independent design and 17 in the dependence designs.
