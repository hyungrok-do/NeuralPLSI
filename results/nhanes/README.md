# NHANES: NeuralPLSI vs SplinePLSI

Model: `g(X'beta) + Z'gamma`, `||beta|| = 1`, `beta[0] >= 0`. n = 800 complete
observations, p = 8 exposures (log-transformed except retinol, then z-scored),
q = 6 covariates (age, sex, four race indicators) plus an intercept. Outcome:
z-scored log triglyceride, so coefficients are in SD units. Unweighted. The retinyl
ester is retinyl palmitate (`a3`), as in Wang et al. (2020); results before
2026-12-21 used retinyl stearate (`a4`) by mistake.

| Setting | NeuralPLSI | SplinePLSI |
|---|---|---|
| Fit | full-batch L-BFGS on all rows, 2x32 ELU network, L2 penalty 1e-3, exact gamma | 5 knots, cubic B-spline, ridge 1e-6 |
| Bootstrap | B = 1000 cold-start pairs refits, 95% percentile intervals | B = 1000, same procedure |
| Run | 2026-12-21, locally | same run |
| Time (local, 10 threads, other jobs running) | fit 2.0 s; bootstrap 237 s | fit 0.09 s; bootstrap 19 s |

## Findings

- The index directions agree: cos(beta_NN, beta_spline) = 0.999 (2.6 degrees).
- All 8 exposure loadings exclude 0 under NeuralPLSI, and 7 under SplinePLSI.
  The exception is PCB 126 (`a20`, 3,3',4,4',5-pncb): +0.083 (-0.012, 0.159).
  alpha-tocopherol (+0.61), gamma-tocopherol (+0.41) and retinyl palmitate (+0.39)
  load positively, trans-beta-carotene (-0.38), HxCDF (-0.27) and PCB 194 (-0.26)
  negatively.
- NeuralPLSI's beta intervals are a little narrower on average (mean width 0.169 vs
  0.178), most for gamma-tocopherol (bootstrap SE 0.036 vs 0.043). Covariate intervals
  are the same width (0.289 vs 0.287); 5 of 6 exclude 0 for both, all but sex.
- Both links rise monotonically and almost linearly over the bulk of the index,
  with mild convexity. The spline turns up at the lower edge and its band widens
  sharply above index 3, where data are sparse; the neural curve stays smooth.

The g-function plots show the bootstrap mean of g plus the intercept, with its
joint 95% band, over partial residuals. The forest plot sorts coefficients by
the size of the NeuralPLSI estimate.

## Files

- `nhanes_comparison.csv`: both models' estimates, SEs and 95% intervals for beta and gamma.
- `nhanes_nplsi_results.csv`: NeuralPLSI only, including the intercept.
- `nhanes_g_curves.csv`: the plotted curves on a 200-point index grid: bootstrap mean and 95% band of g
  for both models (NeuralPLSI's includes the intercept).
- `nhanes_g_function_neural.png`, `nhanes_g_function_plsi.png`, `nhanes_forest_plot.png`.

Regenerate (needs `NHANES/12940_2020_644_MOESM2_ESM.csv`):

```bash
python reproduce/nhanes_comparison.py   # comparison CSV and figures in output/nhanes
python reproduce/nhanes.py              # NeuralPLSI-only CSV in output/
```
