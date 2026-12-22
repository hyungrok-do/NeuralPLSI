# Check: exposures that are not normally distributed

Do the main simulation's results hold when the exposures are heavy-tailed (t with 5 degrees of
freedom), bounded (uniform) or skewed (standardized lognormal)? Run on 2026-12-17 on BigPurple,
complete and validated. Its plan was written before the run.

| | |
|---|---|
| Exposure laws | t₅, uniform, skewed, each with the main simulation's correlation (a Gaussian copula) |
| Outcomes and links | continuous, binary, Cox; sigmoid and threshold links |
| Design | independent; n = 2,000 and 100,000 |
| Datasets | 200 per cell, 7,200 in all. One seed gives the same underlying draws under all three laws, so the laws are not independent replications. |

## Findings

Coverages are out of 200 datasets (Monte Carlo SE about 0.015 at 0.95).

1. **Failures: none that matter.** No fit failed. One interval computation of 7,200 failed (the
   10-knot Spline variant, binary sigmoid, t exposures, n = 2,000, "ill-conditioned information").
2. **γ behaves as with normal exposures.** At n = 100,000 Scale covers γ∥ at 0.905–0.975 and γ⊥
   at 0.935–0.965, and Spline is within 0.01 of it. Naive loses γ∥ as before (Cox 0.52–0.70,
   binary 0.71–0.89).
3. **β: the expected shortfall of Scale did not appear.** Scale and Spline differ by at
   most 0.015 on any β quantity (Σβ under Scale: 0.920–0.980 at n = 100,000), with equal
   interval lengths. The [population calculation](../population/README.md) predicts only a small gap
   (Scale leaves 2.8–4.7% of the β overlap under skewed exposures), too small to see with 200
   datasets.
4. **Small samples:** binary outcomes with the threshold link at n = 2,000 are short on β in every
   method (Σβ 0.85–0.91), as with normal exposures.
5. **Deviation:** the run started before the population calculation's validation had passed. That
   validation later passed (see the population check's follow-up).

## Files

| File | Contents |
|---|---|
| `figures/exposures.pdf` | Σβ and β coverage by exposure law and method; one panel per outcome |
| `figures/cost.pdf` | interval length of each method relative to Scale |
| `figures/scale_steps.pdf` | how far the scale step moves the estimates, in SE units |
| `tables/summary.md` | the main tables |
| `tables/coverage.csv`, `tables/length.csv` | coverage, Monte Carlo SE, SE/SD and interval length per cell, method and quantity |
| `tables/diagnostics.csv`, `tables/selection.csv`, `tables/scale_steps.csv` | diagnostics, the automatic rule's choices, the scale steps |
| `tables/failures.csv`, `tables/decomposition.csv` | failures; the link part of each method's error (computed with the truth) |

## Reproduce

Run id `xdist_v1` (records under `output/sandwich/link_update/xdist_v1/`, not in git). Fits:
`reproduce/sandwich/link_x_setup.slurm`, then `link_experiment.slurm X xdist_v1`. Tables and figures:
`PYTHONPATH=python:reproduce/sandwich python reproduce/sandwich/summarize_proj.py --run-id xdist_v1`.

## Detailed results

*Written after the run, in the run's own terms: method and target codes are explained in the [glossary](../../README.md#methods), and file names refer to `tables/`, `figures/` and `posthoc/`.*

**Status.** Run on 2026-12-17 on BigPurple: 36 cells × 200 seeds = 7,200 datasets, complete and
validated (`summarize_proj.py` wrote the tables and figures in this folder; see Reproduce).
- **Started before test 6 passed (deviation).** Acceptance test 6 of the plan asks for the population Monte Carlo to
  match `rank.csv` before this study starts; in the population calculation four `input`/sigmoid checks failed. The
  study was started at the user's request with that open: the fits and scores do not use the population
  Monte Carlo, which only gives expectation 2 its population size. A post hoc recheck afterwards
  (`../population/README.md`, follow-up) passed all four with 20 seeds.
- **Resources.** The n = 100,000 array was requested with 32 GB and 1.5 h (the plan said 3 h); every
  task finished in minutes.

### Failures

- None of the 7,200 fits, native sandwiches or scoring steps failed.
- One arm failure: `both_full10`, binary sigmoid, t exposures, n = 2,000 (1 of 200,
  "ill-conditioned information"). No arm dropped a column under the rank policy.

### Expectations

Coverages are out of 200 datasets (MCSE about 0.015 at 0.95). One seed gives the same underlying
Gaussian draws, Z and noise under all three exposure laws (X is a transform of the same U), so cells that
differ only in the law are not independent replications.

1. **γ behaves as with Gaussian exposures: met.**
   - n = 100,000, `both`: `gamma_par` 0.905–0.975, `gamma_perp` 0.935–0.965, `gamma_block` 0.935–0.960.
     `both_full6` and `both_dspline6` are within 0.01 of `both` for every γ target.
   - The lowest are Cox `gamma_par` 0.905–0.930 in all six Cox cells, as with normal exposures
     (main simulation, `both`, n = 100,000: 0.918–0.932); they share seeds.
   - `fixed` loses `gamma_par` as with normal exposures: n = 100,000, Cox 0.52–0.70 and binary
     0.71–0.89; `gamma_perp` holds in every arm (0.935–0.965).
2. **β: the predicted shortfall of `both` did not appear.**
   - n = 100,000: `beta_sum` under `both` 0.920–0.980; `both_full6` and `both_dspline6` differ from
     `both` by at most 0.010 for `beta_sum`, 0.003 for the β block and 0.015 for any β coordinate
     (3 datasets in 200), with equal lengths (ratio 1.000–1.004).
   - 9 of 144 coordinate values under `both` are more than 2 MCSE below 0.95. Seven are as low in every
     arm, `fixed` included: β₆ in all six continuous cells (0.905–0.915, one seed-set event seen six
     times) and β₃ for Cox threshold uniform (0.910). The other two (binary threshold, t β₄ 0.915 and
     uniform β₃ 0.915) are 0.005–0.010 higher under `both_full6`.
   - This is consistent with the population answer, not a test of it: the population calculation puts the overlap
     `both` leaves on the tangent target at 2.8–4.7% under skewed exposures, at most 1.3% under uniform
     and 0.3% under t, which 200 seeds cannot resolve in coverage.
   - n = 2,000, binary threshold: β short in every arm, as with normal exposures (`beta_sum` 0.85–0.91,
     β block 0.90–0.93).
