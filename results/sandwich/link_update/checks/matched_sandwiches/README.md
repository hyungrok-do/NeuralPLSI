# Check: sandwich estimators compared on the same datasets

On identical datasets, how do sandwiches that account for more or less of the link compare? These are
the frozen sandwich (none of it), Scale, Spline, the full sandwich over every network weight
and SplinePLSI's own sandwich, on AdamW fits and on full-batch L-BFGS fits. Run on 2026-12-17 on
BigPurple, complete and validated. Its plan was written before the run.

| | |
|---|---|
| Design | independent, normal exposures |
| Cells | n = 800 and 2,000 × continuous, binary, Cox × sigmoid, threshold; n = 20,000 × continuous, binary × sigmoid, threshold |
| Datasets | 200 per cell, 3,200 in all. SplinePLSI has no sandwich for Cox. |

## Findings

1. **Failures:** none of the 3,200 datasets failed. Five SplinePLSI fits (binary threshold,
   n = 800) were not at a root, three of them diverged; a post hoc row leaves them out.
2. **Sigmoid link:** every fit and sandwich covers β at 0.923–0.962 and γ at 0.910–0.962. Where
   the frozen sandwiches under-cover γ (Cox, and binary at n = 20,000), the scale step restores
   coverage on both kinds of fit.
3. **Threshold link, n ≤ 2,000:** on the L-BFGS fit, the scoring methods and the frozen sandwich
   under-cover β by 5–17 points at n = 800 and 1–4 points at n = 2,000. The full sandwich and
   SplinePLSI's stay calibrated (0.937–0.953) except binary at n = 800. The AdamW route gives
   0.924–0.958, except binary at n = 800 (0.893–0.916).
4. **Spline** changes block coverage by at most 0.02 against Scale on these
   independent-design datasets.
5. **The scale step moves the estimate** a median 0.01–0.34 SE at L-BFGS fits and 0.06–0.58 SE at
   AdamW fits (90th percentile up to 1.27 SE).
6. **No single sandwich is shortest and calibrated everywhere.** Binary threshold at n = 800 has no
   calibrated sandwich.

## Files

| File | Contents |
|---|---|
| `figures/spectrum.pdf` | coverage by fit and sandwich, ordered by how much of the link each includes |
| `tables/summary.md` | the main tables |
| `tables/spectrum.csv` | coverage and SE/SD of the β block, γ block and contrasts, per cell, fit and sandwich |
| `tables/se_ratio.csv` | each sandwich's SE relative to the full sandwich on the same L-BFGS fit |
| `tables/scale_steps.csv`, `tables/lbfgs_fits.csv` | scale steps in SE units; the L-BFGS fits' convergence |
| `tables/failures.csv` | failures |
| `tables/spline_flags.csv`, `tables/estimator.csv`, `tables/full_tail.csv` | post hoc: SplinePLSI fits not at a root, estimator accuracy, the full sandwich's tail |
| `tables/input_bootstrap_n800.csv` | input: the bootstrap rows at n = 800 from the small-sample run, shown in the spectrum |

## Reproduce

Run id `matched_v1` (records under `output/sandwich/link_update/matched_v1/`, not in git). Fits:
`reproduce/sandwich/link_m_setup.slurm`, then `link_matched.slurm` per cell.
Tables and figures:
`PYTHONPATH=python:reproduce/sandwich python reproduce/sandwich/summarize_matched.py --run-id matched_v1`.

## Detailed results

*Written after the run, in the run's own terms: method and target codes are explained in the [glossary](../../README.md#methods), and file names refer to `tables/`, `figures/` and `posthoc/`.*

Written 2026-12-17 after the run. Every number below comes from the files of this folder, all
written by `reproduce/sandwich/summarize_matched.py` (see Reproduce).
- **Planned:** `spectrum.csv`, `se_ratio.csv`, `scale_steps.csv`, `lbfgs_fits.csv`,
  `failures.csv`, `summary.md`, `spectrum.pdf`.
- **Post hoc** (added after the run and labelled as such below): `spline_flags.csv`,
  `estimator.csv`, `full_tail.csv`, and the `SplinePLSI:fixed_knot_at_root` rows of
  `spectrum.csv`.
- Block coverage is the per-dataset share of covered coordinates, averaged over datasets. Its
  MCSE is 0.005–0.014; for the contrasts it is 0.007–0.029 (`coverage_mcse`).

### Run and validation

- Jobs: setup 31041993 (container tests 64 passed, 4 skipped; two-seed smoke on cells 15, 13, 11,
  5 passed its gate), arrays 31041994 (cells 0–11) and 31041995 (cells 12–15), validation 31041996.
- **3,200 of 3,200 datasets ok.** Validation complete, no problems, one code version.
  - Every dataset's fingerprint matched its AdamW pilot (200 of 200 per cell).
  - Every engine full, engine frozen and scoring sandwich returned ok.
  - SplinePLSI is unavailable for Cox (800 datasets) as planned.
- **Runtime and memory** (`sacct` MaxRSS of each batch step; 40 workers per task):
  - n ≤ 2,000 cells: 30–76 s per task, MaxRSS up to 30.8 GB against the 32 GB request.
    - That is 96% of the request: the margin was thin.
    - Peak worker RSS was 0.17–0.81 GB.
  - n = 20,000 cells: 10.7–11.5 min per task, MaxRSS 38.9–40.5 GB, peak worker RSS 1.67–1.68 GB.
  - **Deviation from the plan.** The plan said 48 GB for these cells. After the smoke measured
    1.6 GB per worker, I raised the request to 80 GB before they started. 48 GB would have been
    enough.
- **Summary code fix before reporting.** The first summary joined AdamW records from both source
  runs for the n ≤ 2,000 cells. That gave 400 AdamW rows per cell where 200 were expected.
  `summarize_matched.py` now takes the earlier small-sample study's records for n ≤ 2,000 and the grid-completion records for
  n = 20,000, and raises an error on a duplicate. Every AdamW column now has 200 fits per cell.

### Failures

- **SplinePLSI, binary threshold, n = 800: five fits not at a root** (`spline_flags.csv`).
  - Three fits diverged (seeds 47, 115, 182): |γ̂| up to 4.75 × 10⁸, gradient norm after the
    Newton polish 4.7 × 10⁸ to 2.3 × 10¹¹. The fitter nevertheless reported them converged.
  - Two more (seeds 102, 105) stopped with polished gradient norms 0.11 and 0.76.
  - The driver recorded all five as ok, so they are in the planned `SplinePLSI:fixed_knot`
    column. They make its γ SE/SD meaningless in that cell (printed 0.00). Their SEs are huge,
    so they count as covered.
  - **Post hoc flag rule**, set from the fitter's own tolerance and not from coverage: a fit is
    not at a root when its polished gradient norm exceeds `link_matched.SPLINE['tol']` = 10⁻⁶.
    - It flags these five and no other fit of the 2,400 (a cutoff of 10⁻³ flags the same five).
    - The post hoc row `SplinePLSI:fixed_knot_at_root` drops them.
    - In that cell: β block 0.907 (0.902 with them), γ block 0.961 (0.947), β SE/SD 0.77, γ
      SE/SD 1.02.
- No other failures.

### Coverage spectrum

β-block coverage (200 fits per cell; MCSE about 0.015 at 0.95; full table in `summary.md`):

| Cell | L-BFGS engine frozen | L-BFGS `fixed` … `both_full6` | L-BFGS engine full | AdamW native frozen | AdamW `fixed` … `both_full6` | SplinePLSI | Bootstrap percentile |
|---|---|---|---|---|---|---|---|
| continuous sigmoid 800 | .933 | .936–.938 | .952 | .941 | .938–.941 | .946 | .945 |
| continuous threshold 800 | .878 | .886–.887 | .939 | .935 | .924–.930 | .949 | — |
| continuous threshold 2,000 | .929 | .919–.921 | .953 | .945 | .942–.944 | .950 | — |
| binary sigmoid 800 | .929 | .934–.938 | .949 | .941 | .945–.949 | .944 | .951 |
| binary threshold 800 | .781 | .822–.826 | .859 | .916 | .893–.899 | .902 | — |
| binary threshold 2,000 | .929 | .908–.909 | .950 | .934 | .928–.929 | .951 | — |
| Cox sigmoid 800 | .923 | .926–.928 | .938 | .935 | .941–.942 | — | .949 |
| Cox threshold 800 | .883 | .901–.903 | .937 | .924 | .946–.950 | — | — |
| Cox threshold 2,000 | .928 | .934–.938 | .946 | .936 | .953–.957 | — | — |

- **β block.**
  - The other sigmoid cells, and every n = 20,000 cell, lie within 0.929–0.961 for every
    sandwich.
  - On the L-BFGS fits with the threshold link, every sandwich but the engine full one
    under-covers β at n = 800: 0.781–0.903, MCSE 0.008–0.014.
  - At n = 2,000:
    - binary 0.908–0.929 and continuous 0.919–0.929, MCSE 0.007–0.008;
    - Cox 0.928–0.938, MCSE 0.007, which is 1.7–3.1 MCSE below 0.95.
- **γ block.**
  - L-BFGS engine frozen: Cox 0.933–0.942. AdamW native frozen on the same datasets:
    0.910–0.932.
  - With the two scale columns (`both`), Cox reaches 0.938–0.952 on L-BFGS and 0.940–0.955 on
    AdamW.
  - Binary at n = 20,000: frozen 0.928 and 0.943 (L-BFGS), 0.910 and 0.922 (AdamW); `both`
    0.943–0.948 on both routes.
  - Continuous: 0.927–0.955 for every sandwich.
- **Contrasts.**
  - γ∥ under `fixed` falls to 0.840 (AdamW, binary sigmoid n = 20,000) and 0.850–0.915 (AdamW
    Cox). `both` gives 0.945 and 0.935–0.955.
  - On L-BFGS, `fixed` γ∥ is 0.910–0.965 and `both` 0.920–0.975.
  - 1ᵀβ: L-BFGS binary threshold n = 20,000 is 0.905 under `fixed` and 0.965 under `both`;
    AdamW continuous sigmoid n = 20,000 is 0.880 and 0.950.
  - Binary threshold n = 800 is short on every route: 0.795 (L-BFGS), 0.860–0.880 (AdamW),
    0.885 (SplinePLSI).

**Post hoc: the threshold shortfall on L-BFGS fits comes from the SEs, not the estimator**
(`estimator.csv`).
- β root-mean-square error is within 7% between the two networks on the same datasets in every
  cell. With the threshold link at n = 800:
  - binary: L-BFGS 0.275, AdamW 0.292;
  - continuous: 0.098 and 0.096;
  - Cox: 0.119 and 0.121.
- β-block SE/SD under `fixed` is lower on L-BFGS:
  - binary 0.67 against 0.81;
  - continuous 0.82 against 0.93;
  - Cox 0.85 against 1.02.
- A possible reason, not tested: L-BFGS fits a sharper threshold than AdamW. That raises ĝ′ near
  the jump, and with it the β information.

### Expectation 1: scale steps

**At L-BFGS fits, partly as expected.**

Median |step| in SE units (`output` / `input`), with the share above 1 SE where it is not 0:

| Outcome | n = 800 sigmoid / threshold | n = 2,000 sigmoid / threshold | n = 20,000 sigmoid / threshold |
|---|---|---|---|
| continuous | .05/.07, .11/.23 | .07/.10, .23/.36 | .21/.31, .82/1.17 (share .18/.88) |
| binary | .20/.32 (share .00/.01), .21/.61 (.02/.12) | .39/.53 (.02/.04), .61/1.11 (.18/.64) | 1.30/1.66 (.81/.99), 2.59/3.98 (1.00/1.00) |
| Cox | .05/.12, .08/.29 | .09/.19, .18/.51 | — |

- **Continuous and Cox, n ≤ 2,000: as expected.** Steps are well under 1 SE.
- **Elsewhere the plan did not predict this:**
  - Binary at n = 20,000: both steps exceed 1 SE in most fits (shares 0.81–1.00).
  - Continuous threshold at n = 20,000 and binary threshold at n = 2,000: the `input` step
    exceeds 1 SE in most fits (0.88 and 0.64), the `output` step in 0.18.
  - Continuous sigmoid at n = 20,000 stays well under 1 SE (0.21/0.31).
  - So in those cells the L-BFGS fit is not at a root in the scale directions.
  - Within an outcome and link the steps grow with n. That fits a fixed bias measured in SEs
    that shrink like 1/√n. One candidate is the 10⁻³ weight decay shrinking the link. Not
    tested.
- **AdamW pilots:** medians 0.35–1.54 (`output`) and 0.32–1.58 (`input`) in every cell, as in
  the earlier small-sample study.

**How far the step moves the estimate.** The measure is the largest |`both` − `fixed`| over the
β and γ coordinates, in `fixed` SEs.
- L-BFGS: median 0.01–0.34, 90th percentile at most 0.50.
- AdamW: median 0.06–0.58, 90th percentile 0.14–1.27. The largest is binary sigmoid at
  n = 20,000.
- So even where the L-BFGS scale steps exceed 1 SE, the estimates move by about a third of an SE.
- **Not separated:** the coverage gains above for binary at n = 20,000 could come from the
  moved estimate or from the wider SE. On L-BFGS binary sigmoid, `both` also raises γ SE/SD from
  0.97 to 1.01.

### Expectation 2: order of the SEs on the L-BFGS fit

Per fit, take the median over β coordinates of each SE divided by the engine full SE; the table
below gives the median of that over fits (`se_ratio.csv`).

- **`fixed` ≤ `output` ≤ `input` ≤ `both` ≤ `both_full6` < full holds in every cell**, to within
  0.001.
  - One exception: binary sigmoid n = 20,000, where every scoring arm is 0.7–0.9% wider than the
    full sandwich (1.007–1.009).
  - On β the scale columns add at most 0.4% to `fixed`. The largest is continuous sigmoid
    n = 800: 0.972 against 0.976.
  - On all coordinates they add more for binary and Cox γ, for example Cox sigmoid n = 800:
    `fixed` 0.961, `both` 0.989.
- **Engine frozen against `fixed`:**
  - Narrower or equal in the sigmoid cells, at n = 800, and for Cox. The largest gaps are binary
    threshold n = 800 (0.848 against 0.888) and Cox threshold n = 2,000 (0.957 against 0.990).
  - Wider for continuous and binary with the threshold link at n ≥ 2,000. Binary: 0.930 against
    0.870 at n = 2,000, 0.991 against 0.964 at n = 20,000. Continuous: 0.938 against 0.901, and
    0.993 against 0.965.
  - This is the bread difference expected from NHANES. Its direction depends on the cell.
- **The full sandwich has a heavy tail.**
  - Its median per-coordinate SE is 1.00–1.11 times the engine frozen SE.
  - **Post hoc** (`full_tail.csv`): in 0–13% of fits per cell, some coordinate's full SE is over
    3 times its frozen SE (largest ratio 194, Cox sigmoid n = 2,000).
  - So mean interval lengths of the full sandwich are dominated by a few fits. The comparisons
    here use per-fit medians.

| Cell | engine frozen | `fixed` | `both` | `both_full6` | AdamW `both` | SplinePLSI |
|---|---|---|---|---|---|---|
| binary sigmoid 800 | .949 | .961 | .964 | .970 | 1.016 | 1.044 |
| binary threshold 800 | .848 | .888 | .887 | .895 | 1.056 | 1.219 |
| continuous threshold 800 | .850 | .850 | .851 | .852 | .935 | 1.052 |
| continuous threshold 2,000 | .938 | .901 | .903 | .907 | .941 | 1.040 |
| Cox threshold 800 | .882 | .902 | .905 | .915 | 1.050 | — |
| Cox threshold 2,000 | .957 | .990 | .992 | .995 | 1.090 | — |

The AdamW and SplinePLSI columns compare different fits of the same dataset with the L-BFGS
full SE (`same_fit` false in `se_ratio.csv`).

### Expectation 3: coverage

- **Cox γ:** the frozen under-coverage is smaller on L-BFGS: 0.933–0.942 against AdamW's
  0.910–0.932. On both routes `both` removes it.
- **Engine full sandwich:**
  - Close to nominal in 15 of 16 cells: β 0.937–0.961, γ 0.933–0.963.
  - The exception is binary threshold n = 800: β 0.859, SE/SD 0.79.
  - The remaining Newton step does not explain it. Coverage is 0.856 among the 97% of fits
    whose Newton step for β is at most 0.5.
  - Over all cells, the median Newton step is 0.04–0.15 and the 90th percentile 0.16–0.54. The
    share of fits above 0.5 is 0.5–13%, largest for Cox threshold n = 2,000.
  - The smallest Hessian eigenvalue is negative in 41–56% of fits.
- **SplinePLSI fixed-knot sandwich:**
  - β block 0.944–0.960 with the sigmoid link. With the threshold link 0.940–0.951, except
    binary at n = 800 (0.902).
  - γ block 0.927–0.953.
  - With the threshold link at n ≤ 2,000 it is calibrated where the L-BFGS scoring arms are not.
    Its β SEs are then 4–22% wider than the L-BFGS full SEs.
  - The planned "hard case" (threshold link) did not break it, except at binary n = 800.
    There five fits failed, and without them β still covers 0.907 with SE/SD 0.77.
- **Bootstrap** (n = 800, sigmoid): β block 0.945–0.951, γ block 0.930–0.958.

### Answer

**How do the sandwiches compare on matched datasets?**
- **Sigmoid link:** every route and sandwich covers β within 0.923–0.962 and γ within
  0.910–0.962. They differ mainly where the frozen sandwiches under-cover γ: Cox, and binary at
  n = 20,000. There the scale step (`both`) restores coverage on both networks.
- **Threshold link, n ≤ 2,000:** the L-BFGS fit's own scoring arms and engine frozen sandwich
  under-cover β by 5–17 points at n = 800, and by 1–4 points at n = 2,000.
  - The engine full sandwich and SplinePLSI's sandwich stay calibrated (0.937–0.953), except
    binary at n = 800.
  - The AdamW route's sandwiches give 0.924–0.958, except binary at n = 800 (0.893–0.916).
- **Spline columns (`both_full6`)** change block coverage by at most 0.02 against `both`. The
  largest change is AdamW Cox sigmoid n = 800, γ block 0.955 against 0.937.

**How far does the scale step move the estimate?** At L-BFGS fits, a median of 0.01–0.34 SE.
At AdamW pilots, a median of 0.06–0.58 SE, 90th percentile up to 1.27.
- The L-BFGS scale gradient is not near zero in three places:
  - binary at n = 20,000, in both directions;
  - continuous threshold at n = 20,000, in the `input` direction;
  - binary threshold at n = 2,000, in the `input` direction.
- So the "joint root" premise of this study holds for L-BFGS elsewhere:
  - continuous and Cox at n ≤ 2,000;
  - binary sigmoid at n ≤ 2,000;
  - binary threshold at n = 800;
  - continuous sigmoid at n = 20,000.

**No single route gives the shortest calibrated interval** (expectation 4 made no prediction).
- **Sigmoid link.** The sandwiches' median β SEs are within 10% of each other at n = 800: for
  binary, from the engine frozen SE (0.949 of the full SE) to SplinePLSI (1.044). From
  n = 2,000 they are within 4%.
- **Threshold link.** The calibrated ones are the L-BFGS full sandwich, SplinePLSI's (4–22%
  wider than it) and the AdamW `both` arm (0.91–1.09 times it).
- **Binary threshold at n = 800.** No sandwich is calibrated there.
