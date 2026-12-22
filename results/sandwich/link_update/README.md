# Link-update study: valid intervals after an AdamW fit of NeuralPLSI

**Question.** NeuralPLSI fitted by minibatch AdamW with the frozen correction estimates well, but its
usual sandwich treats the fitted link g as known. For binary and Cox outcomes its intervals for the
covariate effects γ and for the sum of the exposure weights Σβ then cover less and less as n grows.
Does one scoring step on all rows, which also re-estimates a few directions of the link, give valid
intervals?

**Answer.**
- **Naive fails as n grows.** It holds the link fixed: Cox γ∥ coverage is 0.62–0.73 at n = 100,000.
- **Scale restores coverage when exposures and covariates are independent, from n = 2,000.** It
  re-estimates the link's output and input scale (the package's `inference_sandwich(adjust='scale')`).
- **Spline is needed when the exposures depend on the covariates.** It adds spline directions that
  let the scale adjustment vary along the index (the package default, `adjust='spline'`). It comes within 0.016 of an oracle that knows the dependence shape, with γ⊥ intervals up
  to 25% longer than Scale's.
- **No method is fully calibrated at n ≤ 1,000 with binary or Cox outcomes.** The bootstrap does
  better at n = 500, with longer intervals.
- **The checks agree.** The results hold for non-normal exposures and on matched datasets against
  other sandwich estimators. In the NHANES application, converged AdamW fits are close to the
  full-batch fit, and the scale step narrows their spread over training seeds.

![Coverage of the 95% intervals, independent design](main/figures/coverage_independent.png)

## Folders

| Folder | Question | Data | Answer |
|---|---|---|---|
| [main/](main/README.md) | Which interval method is valid, by outcome, link, dependence design and n? | 135,000 simulated datasets, n = 500 to 100,000, plus full-batch and bootstrap checks | Naive fails; Scale suffices when independent; Spline is needed under dependence; small n remains hard |
| [checks/nonnormal_exposures/](checks/nonnormal_exposures/README.md) | Do the results hold for t, uniform and skewed exposures? | 7,200 datasets | Yes for γ. No visible β difference between Scale and Spline. |
| [checks/matched_sandwiches/](checks/matched_sandwiches/README.md) | On identical datasets, how do frozen, scale-step, spline, full and SplinePLSI sandwiches compare? | 3,200 datasets, AdamW and L-BFGS fits | The scale step repairs γ on both kinds of fit; with the threshold link at n ≤ 2,000 only the full and SplinePLSI sandwiches stay calibrated on L-BFGS fits (except binary at n = 800) |
| [checks/population/](checks/population/README.md) | At the truth, how much of the link's overlap does each method remove? | Monte Carlo (n = 10⁶) and quadrature, no fitting | Explains the main results: Scale removes it under independence, not under dependence |
| [checks/population_sweep/](checks/population_sweep/README.md) | For which amplitudes, effect sizes, prevalences and censoring rates does that hold? | Quadrature | The designs are in the safe region; binary data far from prevalence 0.5 need a constant added |
| [checks/no_refinement/](checks/no_refinement/README.md) | What do the intervals lose without the frozen correction after AdamW? | the main simulation's 27,000 independent datasets | Little for Naive, Scale and Spline from n = 1,000 (their own scoring step does the work), up to 6.7 points at n = 500; the package's frozen sandwich needs it at every n (β 0.46–0.78 at n = 100,000) |
| [checks/index_term/](checks/index_term/README.md) | Does an index term in the scoring step (`both_index`) fix γ when the covariates depend on the exposures? | the main simulation's 135,000 saved fits, 18,000 new fits with directly correlated covariates, NHANES | Yes under `linear_dep` and `joint_dep` (γ 0.918–0.970 from n = 2,000), at no cost under independence; not under the even, kink and step designs |
| [checks/nhanes/](checks/nhanes/README.md) | What do the methods give in the NHANES application? | 40 fits over training seeds | Converged AdamW fits are close to the L-BFGS fit; the scale step narrows their seed-to-seed spread (SD/SE 0.50 → 0.40) |
| [paper/link_curves/](paper/link_curves/README.md) | What do the fitted links look like at n = 2,000? | the main simulation's 4,500 independent datasets at n = 2,000 | Both estimators track the truth; PLSI's tail bands are wider for binary outcomes and the Cox linear link, similar elsewhere |
| [paper/plsi_bootstrap/](paper/plsi_bootstrap/README.md) | Does PLSI's bootstrap cover at n = 2,000? | the main simulation's 4,500 independent datasets, B = 1,000 | Yes for continuous outcomes and Cox β; binary and Cox γ percentile intervals 0.916–0.966 (Wald 0.938–0.966); binary threshold β conservative |
| [paper/timing/](paper/timing/README.md) | How long do NeuralPLSI with the scale-adjusted sandwich and PLSI with its 1,000-refit bootstrap take on one thread? | 81 datasets of the main design, n = 2,000 to 100,000, on an Apple M4 | 0.12–0.17 s against 1.1–3.5 min at n = 2,000; 2.1–2.9 s against 1.2–2.3 h at n = 100,000 |
| [paper/nhanes/](paper/nhanes/README.md) | NHANES with the scale-adjusted sandwich (`adjust='spline'`) in place of the bootstrap | the analysis fit, n = 800 | SEs 0.88–1.01 of the bootstrap's; no interval changes side of zero; no intercept interval |

Each folder holds `README.md` (the findings first, then the detailed results), `tables/` and
`figures/` (paper/timing, paper/plsi_bootstrap and checks/no_refinement have no figures).

## Methods

Every method except the full-batch fit and the bootstrap starts from the same AdamW +
frozen-correction fit. They differ only in how the interval is computed. The tables use the codes.
Scale and Spline are the Python package's scale-adjusted sandwich, `NeuralPLSI.inference_sandwich`
with `adjust='scale'` and `adjust='spline'` (its default); its `adjust='none'` is the package's own
sandwich at the fit (`native_frozen` below for these fits), not Naive.

| Name | Code in the tables | What it does |
|---|---|---|
| **Naive** | `fixed` | the sandwich for β and γ with the fitted link held fixed |
| **Scale** | `both` | the scale-adjusted sandwich with the scale terms: one scoring step that also re-estimates the link's output scale v = g(u) and input scale j = u·g′(u) |
| **Spline** | `both_full6` | the scale-adjusted sandwich with the spline terms: Scale plus 6 cubic B-spline directions S₆(u) of the link and their derivative versions g′(u)·S₆(u) |
| Output scale / input scale only | `output`, `input` | the scale step with v alone or j alone |
| Other spline variants | `both_spline4/6/10`, `both_dspline6`, `both_full10` | Scale with other spline bases; in the tables, not in the headline results |
| Automatic | `auto` | picks one of Scale and three spline variants per dataset by a Hausman rule |
| Package frozen sandwich | `native_frozen` | the package's own frozen sandwich |
| Scale + true shape | `both_shape` | Scale plus the true dependence shape: an oracle, for comparison only |
| Full-batch fit | `lbfgs_full` | a separate full-batch L-BFGS fit with the full sandwich over every network weight |
| SplinePLSI | `plsi` | the spline-based estimator (estimates only in the main simulation) |
| Bootstrap | `bootstrap_percentile`, `bootstrap_boot_wald` | the cold-start pairs bootstrap, 500 refits |

**Quantities covered.** The model is g(Xᵀβ) + Zᵀγ with ‖β‖ = 1.

| Name | Code | Meaning |
|---|---|---|
| β | `beta_block` | the 8 exposure weights, with coverage averaged over them |
| Σβ | `beta_sum` | the sum of the exposure weights |
| γ∥ | `gamma_par` | the covariate effect along the true γ direction |
| γ⊥ | `gamma_perp` | a contrast of covariate effects orthogonal to it |
| γ | `gamma_block` | the 3 covariate effects, with coverage averaged over them |
| single coordinates | `coord0`–`coord10` | β₁…β₈, then γ₁…γ₃ |

## Reproduce

- **Code.** The code is in `reproduce/sandwich/`; `results_layout.py` maps each run id to its folder.
  The tests run with `PYTHONPATH=python:reproduce/sandwich python -m pytest reproduce/tests`.
- **Records.** The fits' records are under `output/sandwich/link_update/<run id>/` (not in git). Each
  folder's README gives its run id and commands.
- **Earlier runs.** Their results were superseded by the main simulation and removed on 2026-12-18:
  width 512 (`main_v1`), the scale grid (`grid_v1`, `cfresh_v1`), truth-only calibrations
  (`truthcal_v1`, `truthcal_v2`), the first population check, rescoring (`proj_v1`), dependence
  (`dep_v1`) and small samples (`smalln_v1`, `boot800_v1`). The main simulation reuses their
  datasets and fits from `output/`. Their plotting scripts (`plot_link.py`, `plot_grid.py`) read the
  removed tables and no longer run.
- **Quadratic link.** A quadratic link g(u) = u² was also run and dropped: with Cox outcomes many
  AdamW fits ended far from the true link.
