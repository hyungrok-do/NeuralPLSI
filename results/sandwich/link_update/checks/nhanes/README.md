# Application: NHANES with the new intervals

The interval methods applied to the NHANES data of the main application: n = 800, 8 exposures, 6
covariates, outcome log triglyceride (the model is described in [results/nhanes](../../../../nhanes/README.md)).
There are 20 full-batch L-BFGS fits ("route L") and 20 AdamW + frozen-correction fits ("route A"),
at training seeds 0–19; seed 0 is each route's primary fit. Run on 2026-12-21, locally. Its plan was written before the
first NHANES run of this check (2026-12-17).

**What changed from the earlier runs.** This run uses retinyl palmitate (`a3`), as Wang et al.
(2020) did. The two earlier runs (2026-12-17 and 2026-12-21) used retinyl stearate (`a4`) by
mistake, so every number below changed. The second had already moved route A to the
safeguarded frozen correction (damped Newton steps, a convergence test and restarts: see
NeuralPLSI's docstring) and to seeds 0–19 in place of seed 1337 plus 0–19; this run keeps both. The
primary AdamW fit, seed 0, is not typical: it has the largest scale step and is the second
farthest from route L. So route A is described below across its 20 fits rather than through its
primary.

## Findings

1. **Route L reproduces the stored NHANES fit** (largest relative difference 3.9 × 10⁻⁸).
2. **A planned check failed, as specified:** Naive does not reproduce the package's frozen sandwich.
   The SEs differ by 3.4–9.0% on route L and by 2–70% on route A. Post hoc, the cause is the
   "bread": Gauss–Newton information against the observed Hessian. Rebuilt with the observed
   Hessian they agree within 0.24% on route L and 5.6% on route A.
3. **On the L-BFGS fit the methods barely move the estimates:** by at most 0.28 of the frozen SE at
   the primary fit. Their β SEs there are a median 0.96–0.97 of the full sandwich's (scale and
   spline methods), against 0.95 for the package's frozen sandwich and 0.92 for Naive.
4. **Converged AdamW fits are close to the L-BFGS fit, and the scale step brings most of them a
   little closer.** Across the 20 route A fits the frozen estimates lie a median 0.13 route-L SEs
   from route L's (0.11 after the scale step), and the step brings 12 of 20 fits closer. The
   farthest fit, seed 6, goes from a median 1.26 SE (largest 3.25) to 1.14 (largest 1.76).
5. **Across AdamW training seeds the estimates vary less after the scale step:** SD over SE 0.50
   for the frozen sandwich, 0.40 for Scale and 0.37–0.38 for the spline methods. Route L varies
   little (0.03–0.08).

## Files

| File | Contents |
|---|---|
| `figures/nhanes_forest.pdf` | estimates and intervals by method and route |
| `tables/nhanes_inference.csv` | estimates and SEs per pilot, method and coefficient |
| `tables/nhanes_diagnostics.csv` | per-pilot diagnostics |
| `tables/nhanes_seed_sensitivity.csv` | variation across training seeds |
| `tables/nhanes_checks.json` | the acceptance checks |
| `tables/nhanes_posthoc.csv` | post hoc: conditioning, link shape, Hausman statistics |

## Reproduce

Run id `inference_v4`: `python reproduce/nhanes_inference.py` (a few minutes). It first checks that
route L's primary fit reproduces `results/nhanes/nhanes_nplsi_results.csv`, so
`reproduce/nhanes.py` and `reproduce/nhanes_comparison.py` must have been rerun on the same data.

## Detailed results

*Written after the run, in the run's own terms: method and target codes are explained in the [glossary](../../README.md#methods), and file names refer to `tables/`, `figures/` and `posthoc/`.*

**Run.** 2026-12-21, locally (macOS, numpy and torch of the workstation), with the safeguarded
engine.
- `python reproduce/nhanes_inference.py`: 2.6 minutes for 40 pilots, on a machine busy with other
  jobs.
- Every number below comes from `nhanes_inference.csv`, `nhanes_diagnostics.csv`,
  `nhanes_seed_sensitivity.csv`, `nhanes_checks.json` or `nhanes_posthoc.csv`.
- **Post hoc outputs.** `nhanes_posthoc.csv` and the post hoc columns of
  `nhanes_seed_sensitivity.csv` were added during the second run, after its first results:
  - per arm, the conditioning;
  - per pilot, the link's shape;
  - per pair, H on γ without the intercept;
  - seed sensitivity without unconverged pilots and over a common SE.
- **Route A's correction.** Every route A fit passes the correction's test on its first attempt
  (`refinement` per pilot and `route_A_refinement` in `nhanes_checks.json`): 3–17 Newton steps,
  damped steps at seeds 0 (1) and 6 (1), largest remaining step 7e-7 SE. No fit is unconverged
  (`unconverged`).

### Checks (acceptance test 7)

1. **Route L reproduces the stored fit. Passed.** The largest relative difference from
   `results/nhanes/nhanes_nplsi_results.csv` is 3.9e-8.
2. **`fixed` reproduces the native frozen sandwich. Failed as specified, in all 40 pilots.**
   - Route L:
     - Estimates differ by 0.08–0.36 SE. That is the remaining Newton step the native sandwich
       itself reports at each L-BFGS pilot (`newton_beta` 0.079–0.369): `fixed` takes it.
     - SEs differ by 3.4–9.0%.
   - Route A:
     - Estimates agree to within 1.5e-3 SE in all 20 pilots: each pilot is at its frozen root.
     - SEs differ by 2–70% (more than 50% at seeds 0 and 6).
3. **Why the SEs differ (post hoc diagnosis, `observed_bread_vs_native_frozen` in `nhanes_checks.json`).**
   - The scoring arms use the Gauss–Newton information D'D as the bread. The native frozen
     sandwich uses the observed Hessian.
   - For a continuous outcome these differ by the link-curvature term −Σ e·ĝ″(u)·x̃x̃′ and by
     the sphere-retraction term (Σ e·r·u)·I in the tangent block. Σ e·r·u is the score of the
     input scale j.
   - Rebuilt with the observed Hessian, `fixed`'s SEs match the native frozen ones:
     - route L: within 0.24% in all 20 pilots;
     - route A: within 2.4% in 17 of 20 pilots, and within 2.8%, 5.3% and 5.6% at seeds 6, 16
       and 0.
   - So the scoring design is right, including the intercept in the base design and v without the
     intercept. The check fails only through the choice of bread.
   - The bread gap tracks the input-scale score:
     - At the L-BFGS joint root, Σ e·r·u is between −1.5 and 1.9.
     - At AdamW pilots it is between −126 and 24, because AdamW leaves the input scale unsolved.
   - **The simulations show the same kind of gap** (post hoc, from the earlier small-sample study's records):
     - There the native correction reached its root in every seed (median `newton_beta` 0).
     - Even so, `fixed`'s β SEs differ from the native frozen ones in every cell. Per-seed ratio
       ranges at n = 800, continuous outcome:
       - sigmoid link: 0.86–1.11;
       - threshold link: 0.36–1.41.
     - So "fixed = native frozen to 1%" fails there as well.
   - **How NHANES compares with those ranges.**
     - Route L's ratios (0.91–1.03) lie inside the sigmoid range.
     - Route A's (0.30–1.21 over its 20 pilots) lie outside the sigmoid range and mostly inside
       the threshold-link range.
   - **The bread explanation is tested only here.** In the simulations it is a hypothesis, not a
     finding.
   - **A rival explanation for a skipped test.** The container test skipped in stage 2
     (`test_grid_study_runs_continuous_and_fixed_matches_native`, n = 400) makes the same
     comparison. Its failure in the container, where the platform gives different data, was put
     down to the platform. The bread difference is a rival explanation. Neither is confirmed.

### Results

**Route L (L-BFGS, joint root).**
- **The scale steps are small, as expected.** Median Δ/SE is −0.12 for the output scale and 0.12
  for the input scale; the largest is |0.86|. At the primary fit they are −0.25 and 0.26.
- **The arms barely move the estimates:** at the primary fit by at most 0.28 of the native frozen
  SE, and in any route L fit `both` moves an estimate by at most 0.39 of it.
- **SEs relative to the native full sandwich at the primary fit:**

  | Method | β coordinates (median, range) |
  |---|---|
  | native frozen | 0.95 (0.86–1.00) |
  | `fixed` | 0.92 (0.83–0.96) |
  | `both` | 0.96 (0.88–0.97) |
  | `both_spline6` | 0.96 (0.88–0.99) |
  | `both_full6` | 0.97 (0.89–0.99) |
  | stored bootstrap | 1.04 (0.99–1.09) |

  The scale and basis arms sit between the frozen and full sandwiches, closer to the frozen one.
  For the γ coordinates every method is within 0.82–1.05 of the full sandwich.
- **The full sandwich itself.** At this fit it reports a Hessian eigenvalue of −1.4e-5 and a
  remaining Newton step of 0.24 SE. It is not a clean reference.

**Route A (AdamW + frozen), across its 20 fits.**
- **The AdamW fits scatter around route L's, and the scale step narrows the scatter a little.**
  - Distance of each estimate from route L's primary fit, in route-L full-sandwich SEs, over the
    14 coefficients:

    | Method | Median per fit: median (range) over fits | Largest per fit: median (range) |
    |---|---|---|
    | native frozen | 0.13 (0.05–1.26) | 0.53 (0.27–3.25) |
    | `both` | 0.11 (0.07–1.14) | 0.43 (0.23–2.41) |

  - The scale step brings 12 of the 20 fits closer (by the median distance). The two farthest
    fits are seed 6 (median 1.26, largest 3.25 SE; `both` brings it to 1.14 and 1.76) and seed 0,
    the primary (1.12 and 2.95; `both` 1.00 and 2.41). The next is seed 16, at 0.33.
  - Medians over the 20 fits are already near route L's:

    | Coefficient | Frozen | `both` | Route L |
    |---|---|---|---|
    | α-tocopherol | 0.618 | 0.618 | 0.606 |
    | HxCDF | −0.262 | −0.263 | −0.266 |
    | retinyl palmitate | 0.387 | 0.387 | 0.389 |

- **Scale steps.** Median Δ/SE is −0.65 for the output scale (interquartile range −1.39 to 0.11)
  and 0.33 for the input scale (−0.26 to 0.95). The output step exceeds 1 SE in 10 of the 20 fits
  and the input step in 8. The largest is the output scale at seed 0, −3.00 (−2.93 at seed 16).
- **SEs.** `both`'s β SEs are a median 1.00 times the native frozen ones (0.30–1.24), and a median
  0.95 times route L's full-sandwich SEs (0.43–1.09).

**Seed sensitivity (expectation 2). Confirmed, more weakly than before.** SD of a point estimate
across training seeds, divided by its median SE, as a median over the 14 coordinates:

| Route | native frozen | `fixed` | `output` | `input` | `both` | `both_spline6` | `both_full6` |
|---|---|---|---|---|---|---|---|
| A (20 pilots) | 0.50 | 0.51 | 0.41 | 0.40 | 0.40 | 0.38 | 0.37 |
| L (20 pilots) | 0.08 | 0.04 | 0.03 | 0.03 | 0.03 | 0.03 | 0.07 |

- **No pilot is dropped.**
- **Post hoc, with one common SE per parameter** (route L's primary `fixed` SE) for every method
  and route:

  | Route | native frozen | `fixed` | `output` | `input` | `both` | `both_spline6` | `both_full6` |
  |---|---|---|---|---|---|---|---|
  | A (20 pilots), median over the 14 coordinates | 0.51 | 0.51 | 0.42 | 0.40 | 0.41 | 0.40 | 0.40 |
  | A (20 pilots), largest coordinate | 1.07 | 1.07 | 0.87 | 0.85 | 0.83 | 0.69 | 0.71 |
  | L (20 pilots), median over the 14 coordinates | 0.08 | 0.04 | 0.03 | 0.03 | 0.03 | 0.04 | 0.07 |

- **AdamW pilots.**
  - The fixed-link estimates move by a median 0.51 SE (at most 1.07, HxCDF). Any scale step cuts
    this to 0.40–0.42 (at most 0.69–0.87).
  - Contrasts (fixed → `both`): the micronutrient class moves by 1.08 → 0.93 and the difference
    of the classes by 0.81 → 0.52, but the pollutant class by 0.39 → 0.45.
- L-BFGS fits are stable across seeds under every method (0.03–0.08).

**Diagnostics (expectation 4).**
- **Route L.**
  - H rejects only through `full6`'s γ-block statistic with the intercept, in 5 of 20 pilots.
    That statistic is degenerate (below); without the intercept, and for every other pair, H never
    rejects.
  - The median VI is 0.009 (S₆ and r⊙S₆) and 0.016 (`full6`). `auto` keeps `both` in all 20 pilots.
- **What the block statistics test here.**
  - For spline6 and dspline6, H on the γ block and H on the tangent block are the same statistic
    (2.9113 against 2.9108 at route L's primary fit). Each block's difference covariance has
    rank 5, equal to the number of added columns, so each block carries the joint test of those
    5 columns.
  - So these statistics do not single out covariates in this application.
  - **`full6`'s γ-block H, as planned, includes the intercept.** In the basis arms the intercept's
    variance explodes (Caveats). The relative rank tolerance then discards real directions: df 1–6
    on route L and 1–7 on route A, where it should be 7. That statistic is degenerate.
  - Post hoc, without the intercept (`H_gamma_no_intercept` in `nhanes_posthoc.csv`), df is 5 for
    spline6 and dspline6 and 6 for `full6`, in every pilot.
- **Route A.**
  - spline6 rejects in 4 of 20 pilots, dspline6 in 3, and `full6`'s tangent block in 1 (df 7):
    4 pilots in all (seeds 0, 3, 6 and 16).
  - `full6`'s γ block without the intercept rejects in 2 of 20.
  - `auto` keeps `both` in 16 pilots, picks `both_full6` in 3 and `both_spline6` in 1.
- **Route A's primary fit, seed 0, rejects in most blocks:** spline6 (H 21.2, p = 0.001), dspline6
  (17.5, p = 0.004) and `full6`'s γ block (13.5, p = 0.036; 14.9 without the intercept,
  p = 0.021), but not `full6`'s tangent block (9.6, p = 0.21).
- **Interpretation.** At this n the simulations reject in a few percent of independent datasets,
  so route A's rejections (up to 4 of 20 pilots per pair) more likely reflect AdamW's link misfit
  than dependence.
  Route L's clean diagnostics on the same data agree.
- **Flagged contrasts.**
  - Contrast H > 3.84 (excluding the intercept): in 1 route L pilot (seed 13, dspline6, Other
    Hispanic, 7.6); in 11 route A pilots for spline6, 10 for dspline6 and 11 for `full6` (14 in
    all). Seed 0 flags 3 contrasts under spline6: PCB 126 (5.3), HxCDF (5.5) and the micronutrient
    class (4.6); and 9 under dspline6.
  - VI of every reported coordinate and class contrast is at most 0.050 on route L and 0.073 on
    route A.

**Intervals (expectation 3).**
- At route L's primary fit every exposure and every race indicator excludes 0 under every method.
  Across all 20 route L fits, 7 of 2,940 such intervals include 0, all from the full sandwich at
  seeds 7 and 8.
- On route A they depend on the fit: 16 of 2,880 include 0, all at seeds 0 and 6 (10 at seed 0),
  mostly under the native frozen sandwich (8) and `fixed` (5).
- The class contrasts exclude 0 under every arm with a joint covariance, in every fit:
  micronutrients 1.17 ± 0.14, pollutants −0.44 ± 0.13 and their difference 1.61 ± 0.17 under
  route L `both`.
- **Sex (female) includes 0.**
  - Route L: in every fit, under every method. At the primary fit the upper limit is +0.009 to
    +0.016 across methods.
  - Route A: the interval excludes 0 in 1 of 20 fits under native frozen, 2 under `fixed`, and none
    under `both` or `both_full6`.
  - With retinyl stearate (the earlier runs) this coefficient sat at the boundary, and its
    significance depended on the method.

**Caveats.**
- **`both_full10` failed as ill-conditioned** (scaled condition number > 1e12) in 15 of 20
  route-L pilots. No other arm failed, on either route.
- **The cause is not the column count** (post hoc, `nhanes_posthoc.csv`). The earlier small-sample study had no
  `both_full10` failure at n = 500 or 800.
- **It is route L's link.** On the data, route L's ĝ is almost exactly a cubic spline. The
  relative residual of the centred v outside span(S₁₀) is:

  | Route | Range | Median |
  |---|---|---|
  | L | 8e-5 to 7e-4 | 2.2e-4 |
  | A | 2.5e-4 to 3.2e-2 | 2.3e-3 |

  - The S_m columns are nearly collinear with v there.
  - `both_full10`'s scaled condition number is 2.6e10–8.4e12 on route L (median 1.7e12), against
    5e7–5.6e11 on route A (median 2.7e10).
  - So the policy limit falls inside route L's spread, which is why some L pilots fail and others
    do not. Within route L the residual does not separate the failed pilots from the rest.
- **The spread of r does not explain it.** Its coefficient of variation is 0.14–0.22 on route L,
  against a median 0.16 on route A. j lies inside span(S_m, r⊙S_m) to 2e-15 on both routes: that
  is the redundancy removed by construction.
- **In the basis arms the intercept is not separately meaningful.**
  - With the last S_m member removed, it becomes that boundary member's coefficient.
  - With v nearly inside span(S_m), its SE explodes. Median over pilots for `both_full6`:
    2,317 (route L) and 266 (route A). For `both_spline6`: 45 and 10.
  - The γ-block H issue this causes is under Diagnostics. `auto` uses the spline6 pair, whose df
    (5) is unaffected.
- The native sandwiches give marginal SEs only, so their class contrasts have no interval in
  `nhanes_inference.csv`. `fixed` stands in for the frozen contrasts.
- The exposure classes still need the authors' confirmation.

**Frozen against scale-step intervals.**
- Frozen and scale-step intervals differ little on the L-BFGS route: at the primary fit `both`'s β
  SEs are 0.97–1.10 times the frozen ones, and `both` moves no estimate by more than 0.39 frozen
  SE in any route L fit.
- On the AdamW route the scale step moves single coefficients by up to 1.5 route-L SEs (seed 6;
  1.4 at seed 0), toward the L-BFGS fit in 58% of the coefficient moves, and cuts the spread
  across seeds from 0.51 to about 0.41 common SEs.
- **Flags.**
  - On route L one contrast is flagged, in one pilot, and blocks only through the degenerate
    statistic.
  - Route A flags contrasts in 10–11 of 20 pilots, depending on the pair, and blocks in 4. Seed 0
    is flagged in every pair (in `full6` through its γ block only).
  - Route A's flags are consistent with link misfit.
- **Seed sensitivity.**
  - Across training seeds, with a common SE, AdamW's fixed-link estimates move by a median
    0.51 SE (at most 1.07).
  - The scale step reduces this to about 0.41 (at most 0.83; the spline methods 0.69–0.71), and
    L-BFGS to 0.03–0.08.
