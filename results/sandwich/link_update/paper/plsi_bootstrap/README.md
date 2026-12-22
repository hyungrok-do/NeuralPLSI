# PLSI (SplinePLSI) bootstrap at n = 2,000

The pairs bootstrap of the spline comparator on the main simulation's n = 2,000 datasets: the SE and
coverage of PLSI's intervals, next to NeuralPLSI's in [main](../../main/README.md). Run on
BigPurple on 2026-12-19 (jobs 31153420 setup, 31153421 array, 31153422 summary; nine 40-CPU tasks of
0.4–1.4 hours, 8.1 hours in all).
The plan was written before the launch. It left B, the seeds and the interval type to a separate
README; that is closed: no such README is used, and the table reports everything run
(B = 1,000, all 500 seeds, both interval types), with nothing selected.

| | |
|---|---|
| Cells | the 9 independent-design cells of the main simulation at n = 2,000: continuous, binary, Cox × linear, sigmoid, threshold |
| Datasets | seeds 0–499 per cell, the same datasets as the main simulation and its full-batch run |
| Fit | `SplinePLSI(family).fit(..., random_state=seed)`, identical to the full-batch run's stored PLSI fit (max difference 0.0 on all 4,500) |
| Bootstrap | the package's `inference_bootstrap`, B = 1,000 pairs resamples, `random_state=seed`; draws are prefix-stable, so any smaller B is the first B draws |
| Intervals | percentile (2.5%, 97.5%) and bootstrap Wald (estimate ± 1.96 × bootstrap SD) |
| SE | mean over datasets of the bootstrap SD; compared with the SD of the estimates over datasets |

## Findings

1. **Complete:** 500 of 500 datasets in every cell, no failed fits or replicates. Coverage MCSE is
   0.003–0.012.
2. **Continuous outcomes cover at the nominal level:** percentile coverage 0.934–0.974 for β and 0.938–0.956
   for γ. SE/SD is 0.97–1.11.
3. **Binary and Cox γ percentile intervals run slightly low:** 0.924–0.954 (binary) and 0.916–0.966 (Cox).
   The lowest is Cox linear's γ component parallel to the index, at 0.916. The bootstrap Wald intervals
   on the same draws give 0.938–0.966. The SEs are close to the SD (0.93–1.06), so the shortfall is in
   the shape of the percentile interval, not its width.
4. **Binary threshold β is conservative:** the bootstrap SE is 1.28–1.82 times the SD, with percentile
   coverage 0.964–0.98 and Wald coverage up to 0.996. The other binary links have SE/SD of 1.03–1.27.
5. **Cox β covers at the nominal level:** percentile 0.940–0.972, with SE/SD of 0.96–1.13.

## Files

| File | Contents |
|---|---|
| `tables/plsi_bootstrap_b1000.csv` | per cell and target (β₁–β₈, γ₁–γ₃, block and contrast targets): R, B, failures, mean SE, SD, SE/SD, percentile and Wald coverage with MCSE, mean lengths |
| `tables/validation_b1000.json` | completeness, the exact match with the stored PLSI fits, problems (none) |

The per-dataset draws (`boot.npz`, `boot.json`) are on BigPurple with the run's records (see Reproduce).

## Reproduce

Run id `plsi_boot_v1`; records under `output/sandwich/link_update/plsi_boot_v1/` (not in git).

```bash
sbatch reproduce/sandwich/plsi_bootstrap.slurm setup     # smoke run, checks, manifest
sbatch --array=0-8 reproduce/sandwich/plsi_bootstrap.slurm run
sbatch reproduce/sandwich/plsi_bootstrap.slurm finish    # validate and summarize; add B values for smaller B
```
