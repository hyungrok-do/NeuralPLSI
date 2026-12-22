# Check: intervals without the frozen correction

What does the frozen correction contribute? In the main simulation every AdamW fit is followed by
the frozen correction: Newton steps on β and γ with the network held fixed. Here the same datasets
are fitted by AdamW and then the exact γ fit, with β and the network left where AdamW stopped
(the package's optimizer `adam_exact_gamma`). The fits are then scored by the same interval methods. Run on
2026-12-21 on BigPurple, complete and validated. It was added after the main results; no plan was
written before the run. The comparison is paired with the main tables (the safeguarded fits) on the same
datasets.

| | |
|---|---|
| Design | the main simulation's independent design: continuous, binary and Cox outcomes; linear, sigmoid and threshold links; n = 500, 1,000, 2,000, 5,000, 20,000, 100,000 |
| Datasets | 500 per cell, 27,000 in all: the main simulation's datasets, seeds 0–499 |
| Fits | the main simulation's AdamW fits (same epochs and best epoch in all 27,000), then the exact γ fit instead of the frozen correction |
| Compared with | the main tables' fits of the same datasets, after the frozen correction with its safeguards |

## Findings

Coverage differences are no refinement minus the main tables, in points, on the same 500 datasets
per cell (paired MCSE up to 1.4 points).

1. **Failures: as in the main run.** No fit failed. 7 of 297,000 interval computations (11 methods
   × 27,000 datasets) failed, all at n = 100,000 with the linear link (Spline 1, its 10-knot variant
   6), against 8 in the same cells of the main run.
2. **From n = 1,000, Naive, Scale and Spline barely need the correction.** Their own scoring step
   does the work. On the summary quantities (β, Σβ, γ block, γ∥, γ⊥) coverage changes by −1.6 to
   +0.8 points at n = 1,000, and by −1.0 to +0.8 from n = 2,000. β RMSE is within 2% of the main
   run's from n = 2,000 (up to 15% higher at n = 1,000).
3. **At n = 500 they lose without it.**
   - β block, binary threshold: −6.2 to −6.7 points (0.82 against 0.88).
   - β block, binary linear: −3.4 to −3.8 points. Σβ: up to −3.4. γ∥: −2.0 to +1.0.
   - β RMSE is 1.3–2.0 times the main run's, and Scale's β SE/SD falls to 0.51–0.77 (main run
     0.77–1.04).
   - 31 of the 135 summary coverages are more than 2 MCSE lower, and 5 higher.
   - **A minority of fits drives this** (post hoc, `posthoc/robust.csv`). For Scale:
     - the median β error is unchanged (ratio 0.99–1.09);
     - 2–23 of the 500 datasets per cell are more than twice as far off as in the main run;
     - the robust SE/SD (median SE over the MAD) is 0.73–1.05, against 0.84–1.05.

     The typical fit loses little; a few fits that AdamW left far from the root lose a lot.
4. **The package's frozen sandwich needs the correction at every n.** At the uncorrected fit:
   - β block coverage is 0.85–0.90 at n = 500, 0.91–0.92 at n = 2,000 and 5,000, and 0.46–0.78 at
     n = 100,000 (17–48 points below the main run).
   - Its γ block moves little: within 1.4 points up to n = 20,000, at most −2.8 at n = 100,000.
   - It gives no Σβ or γ∥ intervals.
   - **Exploding SEs.** At n = 500 a few uncorrected fits have a nearly singular frozen Hessian.
     The worst, Cox threshold seed 321, has a β SE of 4,716 against a cell median of 0.064, which
     makes that cell's SE/SD 65.7 (`posthoc/native_outliers.csv`).
5. **The uncorrected fits stop about 1 SE short, and further as n grows.** The frozen sandwich's
   remaining Newton step for β at the uncorrected fit:
   - median 0.82–1.22 SE at n ≤ 5,000 (above 1 SE in 25–73% of the datasets);
   - median 0.93–2.16 SE at n = 20,000;
   - median 2.2–4.9 SE at n = 100,000 (above 1 SE in 98–100%).

   One reading, not tested here: the SE shrinks as 1/√n and AdamW's distance from the root more
   slowly. After the correction every independent-design fit in the main tables passes the
   safeguard's test (remaining step below 0.01 SE).

6. **Naive with no step at all is not valid either** (post hoc, `posthoc/unrefined_interval.csv`).
   Naive in the tables takes one scoring step before its interval. Here its interval is instead
   centred at the unrefined fit θ₀, with Naive's sandwich (the link held fixed) evaluated there.
   - β block: 0.77–0.91 at n = 500, 0.89–0.94 at n = 2,000 and 0.47–0.78 at n = 100,000. With
     the step these are 0.82–0.94, 0.92–0.96 and 0.93–0.95. SE/SD at n = 100,000 is 0.32–0.62.
   - Σβ at n = 100,000: 0.39–0.61, against 0.56–0.92 with the step.
   - γ moves little: −4.0 to +0.6 points from Naive with its step, at every n. The exact γ fit
     already left γ at its optimum given β and the link, so the step moves mainly β.

## Files

| File | Contents |
|---|---|
| `tables/summary.md` | coverage without refinement, with the paired difference from the main tables, for the frozen sandwich, Naive, Scale and Spline; and the remaining Newton steps |
| `tables/paired.csv` | per cell, method and quantity: both runs' coverage, their paired difference and its MCSE, and both runs' SE/SD |
| `tables/coverage.csv`, `tables/length.csv`, `tables/estimation.csv`, `tables/sesd.csv` | this run alone, with the main tables' columns and Monte Carlo SEs |
| `tables/newton.csv` | per cell: the frozen sandwich's remaining Newton step for β and γ (median, 90th percentile, largest, share above 0.1 and 1 SE) |
| `posthoc/robust.csv` | post hoc, n = 500 and 1,000: β RMSE with and without the worst 1% of datasets, median error, SE/SD and its robust version, for both runs; datasets more than twice as far off without refinement |
| `posthoc/unrefined_interval.csv` | post hoc: the interval at the unrefined fit with no Newton or scoring step; per outcome, link, n and quantity: R, failures, coverage with MCSE, bias, SD, mean SE, SE/SD with MCSE (checks in `unrefined_interval.json`) |
| `posthoc/native_outliers.csv` | post hoc: per cell, the frozen sandwich's largest β SE without refinement, its seed and the cell median |

## Reproduce

Run id `norefine_v1` (Study `NR` in `reproduce/sandwich/link_design.py`); records under
`output/sandwich/link_update/norefine_v1/` (not in git).
- Fits, on the cluster: `reproduce/sandwich/link_norefine_setup.slurm` (tests, manifest, a smoke and
  the pairing gate), then `link_experiment.slurm NR norefine_v1` over tasks 0–53 and its validator.
- Pairing: `reproduce/sandwich/link_norefine_pairing.py`.
- Tables: `PYTHONPATH=python:reproduce/sandwich python reproduce/sandwich/summarize_norefine.py`
  (reads `norefine_v1` and `safeguard_v1`; on the cluster in `link_safeguard_summary.slurm`).
- Post hoc: `reproduce/sandwich/posthoc_norefine.py` (written after the results; run on the cluster,
  where `safeguard_v1`'s records are).
- Post hoc: `reproduce/sandwich/posthoc_norefine_naive.py --workers 40` writes
  `posthoc/unrefined_interval.csv`. It ran on the cluster, where the per-dataset files are
  (job 31282434). No fit was redone.
  - **Inputs.** The center is θ₀ = (`pilot_b`, the fit's saved γ). The covariance is the `fixed`
    arm's `cov_full` V at θ₀, ordered γ (3) then the tangent coordinates d (7).
  - **SEs.** γ: √diag(V_γγ). β: √diag(T V_dd Tᵀ), with T = `tangent_basis(pilot_b)`.
  - **Checks:**
    - rebuilding the `fixed` arm's covariance from V reproduces the stored one exactly;
    - the saved γ equals the `fixed` arm's γ minus its step (10⁻¹⁶);
    - the center's bias and SD equal the `native_frozen` rows of `tables/estimation.csv` and
      `tables/sesd.csv`, to the float32 rounding of the saved β (1.5 × 10⁻⁶ and 7 × 10⁻⁶
      relative).

## Detailed results

**Status.** Run on 2026-12-21; 27,000 datasets. Every fit, native sandwich, scoring step,
diagnostic and link error was recorded, and the validator found no problems.
- **Pairing.** Every dataset's AdamW phase has the epochs and best epoch of the main simulation's
  pilot of the same dataset (`link_norefine_pairing.py`: 27,000 of 27,000).
- **One exception.** One dataset (Cox linear n = 500, seed 277) was refit from a new
  initialization by the frozen correction's safeguard in the main tables, so its AdamW fit there
  differs from this run's.
- **Engine.** The run used the engine of the original main fits, before the safeguards. The fits here skip the
  frozen correction, so the safeguards would not have changed them.

**Methods and quantities.** As in the [main README](../../main/README.md); the frozen sandwich is
the package's own (`native_frozen`), computed at the uncorrected fit. A failed interval counts as
not covered, as in the main tables.
