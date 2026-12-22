# Fitted link curves at n = 2,000

The estimated link g of NeuralPLSI and PLSI on the main simulation's datasets, drawn like arXiv v1's
Figure 2: the true link, the mean fitted curve, and a shaded pointwise 95% band. Run on 2026-12-19 on
BigPurple (job 31153362, about 35 seconds on 40 CPUs). There was no separate plan:
the curves had not been saved, so the job evaluates the saved fits on a grid.

| | |
|---|---|
| Datasets | the main simulation's independent cells at n = 2,000: 3 outcomes × 3 links (linear, sigmoid, threshold), seeds 0–499 |
| NeuralPLSI | each dataset's saved AdamW + frozen-correction fit (the fit every interval method in [main/](../../main/README.md) starts from), loaded and evaluated, no refit |
| NeuralPLSI, full batch | the saved L-BFGS fit of the same dataset (the main simulation's full-batch run); in the tables, not in the figures |
| PLSI | SplinePLSI with the package defaults, refitted with the data seed. Every refit equals the stored PLSI fit of the full-batch run exactly (largest difference 0.0 in all 4,500 datasets). |
| Grid | index −3 to 3 in steps of 0.01 |
| Band | at each index value, the 2.5% and 97.5% quantiles of the 500 fitted curves: the spread of the estimate across simulated datasets, not a confidence band computed from one fit. This is the band of the v1-era plotting code (`np.percentile(G, [2.5, 97.5], axis=0)` over replicate curves in the initial commit's `reproduce/visualize_simulation.py`). |

The truth and both estimators are pinned at g(0) = 0 for Cox outcomes, where the level of g is not
identified. Continuous and binary fits have no separate intercept, so g carries the level (the truth has
none).

## Findings

1. **Complete.** All 3 methods have a curve for all 500 datasets in all 9 cells, and every pilot's data
   fingerprint matches the regenerated data.
2. **Both estimators track the true link** in the bulk of the index (|u| ≤ 2). The pointwise RMSE there is
   0.05–0.09 for continuous outcomes, 0.12–0.18 for binary outcomes and 0.08–0.11 for Cox outcomes with the
   linear and sigmoid links.
3. **In the bulk the bands are not narrower for NeuralPLSI with continuous or Cox outcomes.** The mean
   band width for |u| ≤ 2 is 0.20–0.26 for NeuralPLSI against 0.20 for PLSI (continuous), and 0.29–0.38
   against 0.29–0.33 (Cox).
4. **In the tails (2 < |u| ≤ 3) PLSI's bands are wider for binary outcomes and the Cox linear link,
   similar elsewhere.** Binary: 1.9–3.0 for PLSI against 1.2–1.6 for NeuralPLSI (in the bulk 0.55–0.60
   against 0.40–0.53). Cox linear: 0.89 against 0.75. Continuous: 0.49–0.50 against 0.49–0.55; Cox sigmoid
   and threshold: 0.81 against 0.81 and 0.66 against 0.66. arXiv v1 described a tail advantage for
   NeuralPLSI; on these datasets it holds only in those cells.
5. **Cox, threshold link: both mean curves sit below the truth,** by 0.29 (NeuralPLSI) and 0.23 (PLSI) on
   average over |u| ≤ 2. Both estimators agree with each other. A likely reading, not tested: the threshold
   link has its kink at 0, a smooth fit rounds the kink, and pinning every curve at g(0) = 0, exactly at
   the kink, shifts the whole curve down. The other eight cells show no such offset (mean bias within
   ±0.05).
6. **The full-batch L-BFGS fit** has the narrowest bands in 6 of 9 cells (bulk width 0.15–0.48); PLSI's are narrower for the continuous threshold and the Cox sigmoid and threshold cells.

## Files

| File | Contents |
|---|---|
| `figures/link_curves_{continuous,binary,cox}_n2000.pdf` (and `.png`) | three panels (linear, sigmoid, threshold): true link, NeuralPLSI and PLSI mean curves with their bands, in colours read off arXiv v1's Figure 2 (seaborn's pastel blue and orange) |
| `tables/link_curves.csv` | per outcome, link, method and index value: truth, mean, median, 2.5% and 97.5% quantiles, RMSE, number of datasets |
| `tables/report.json` | the run's checks: curves per method, the PLSI refit against the stored fit, problems (none) |

Every fitted curve is saved with the run's records (`<cell>.npz`, 500 × 601 per method, not in git;
see Reproduce), so the figure can be redrawn with another band or other colours without a new job.

## Reproduce

Run id `curves_v1`; records under `output/sandwich/link_update/curves_v1/` (not in git).

```bash
sbatch reproduce/sandwich/link_curves.slurm     # run + summarize on the cluster (needs the saved pilots)
python reproduce/sandwich/link_curves.py summarize --run-id curves_v1   # redraw locally from the .npz files
```

The colours are set in `STYLE` in `reproduce/sandwich/link_curves.py`.
