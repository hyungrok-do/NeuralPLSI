# NHANES with the scale-adjusted sandwich in place of the bootstrap

The NHANES application (n = 800, 8 exposures, 6 covariates, outcome log triglyceride) with NeuralPLSI's
intervals from the package's scale-adjusted sandwich, `NeuralPLSI.inference_sandwich`, in place of the
1,000-replicate bootstrap. Rerun on 2026-12-21, locally, with `python reproduce/nhanes_scale_adjusted.py`
(seconds), after the exposures were corrected to retinyl palmitate (`a3`), as in Wang et al. (2020);
the 2026-12-19 run used retinyl stearate (`a4`) by mistake.

| | |
|---|---|
| Fits | the analysis fit (full-batch L-BFGS with an intercept, training seed 0, which reproduces `results/nhanes/nhanes_nplsi_results.csv`), and for reference the AdamW + frozen-correction fit of [checks/nhanes](../../checks/nhanes/README.md) (training seed 0, route A's primary fit) |
| Intervals | `adjust='spline'`, the package default (output and input scale, 6 cubic B-splines of the index and g′(u) times each), and for reference `adjust='scale'` (the two scales only); estimate ± 1.96 SE |
| Compared with | the stored bootstrap of both models (`results/nhanes/nhanes_comparison.csv`: B = 1,000 cold-start pairs refits, percentile intervals) |

## Findings

1. **The package reproduces the research scoring step:** `adjust='spline'` and `adjust='scale'` give
   estimates within 5e-7 and SEs within 4e-6 (relative) of `checks/nhanes/tables/nhanes_inference.csv`
   (arms `both_full6` and `both`), on both fits.
2. **On the analysis fit the `adjust='spline'` SEs are 0.88–1.01 times the bootstrap's** (median 0.95;
   0.92 for the exposures). The 14 reported estimates move by at most 0.018 (0.23 SE) from the fit.
   `adjust='scale'` gives 0.85–1.00 (median 0.93).
3. **On the analysis fit no interval changes side of zero.** Sex (Female) includes zero under all
   three: −0.084 (−0.176, 0.009) with `adjust='spline'`, −0.079 (−0.171, 0.014) with the bootstrap and
   −0.075 (−0.167, 0.016) with `adjust='scale'`. Every other coefficient excludes zero under all three.
   (With retinyl stearate, Sex's `adjust='spline'` interval had just excluded zero.) PCB 126 excludes
   zero under NeuralPLSI's intervals, 0.092 (0.021, 0.164) with `adjust='spline'`, but not under
   PLSI's bootstrap (−0.012, 0.159).
4. **The intercept has no interval.** With an intercept, the spline terms also carry the link's level, so
   `adjust='spline'` does not report the intercept.
5. **The information is close to the conditioning limit on this fit:** a scaled condition number of
   1.6 × 10¹¹ against the limit of 10¹², above which the step fails. It is 7.8 × 10² with
   `adjust='scale'`, and 3.7 × 10⁸ for `adjust='spline'` on the AdamW fit.
6. **On the AdamW fit the `adjust='spline'` SEs are 0.41–1.13 times the bootstrap's** (median 0.56), and
   its estimates move by up to 0.123 (2.5 SE). This fit, seed 0, is not a typical AdamW fit: it has the
   largest scale step and the smallest `adjust='spline'` SEs of route A's 20 fits (median 0.55 times
   route L's full-sandwich SEs, against 0.96 over all 20; [checks/nhanes](../../checks/nhanes/README.md)).

## Files

| File | Contents |
|---|---|
| `tables/nhanes_scale_adjusted.csv` | per fit, adjustment and coefficient: the fitted and updated estimates, SE, interval, condition number, step size, and the stored bootstrap estimates, SEs and intervals of NeuralPLSI and PLSI |
| `figures/nhanes_forest_scale_adjusted.pdf` (and `.png`) | NeuralPLSI's `adjust='spline'` intervals on the analysis fit and PLSI's bootstrap intervals, sorted by the size of the estimate, in `results/nhanes`'s colours (`STYLE` in the script) |
