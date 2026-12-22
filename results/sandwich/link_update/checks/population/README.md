# Check: the population calculation behind the methods

At the true parameters, with no fitting: how much of the link's overlap with β and γ does each method
remove? A fixed-link sandwich misses this overlap. The calculation explains why Scale suffices
with independent normal exposures and where the spline directions are needed. It uses Monte Carlo at
n = 10⁶ (3 seeds, and 20 seeds in a post hoc recheck) and exact quadrature. Run on 2026-12-16 on
BigPurple, with the recheck on 2026-12-17. Its plan was written before the run.

## Findings

1. **Validation.** 126 of 168 planned checks passed. 38 of the 42 failures are of the plug-in
   estimator, which has an O(K/n) bias; the jackknife is the primary estimator. The other 4 compare
   the Monte Carlo with the quadrature (binary and Cox, sigmoid link, `input` arm). They passed in a
   post hoc recheck with 20 seeds: the 3-seed Monte Carlo SE had been too small (between-seed SD
   0.0003–0.0006 from 3 seeds, against 0.0010–0.0017 from 20).
2. **Independent design, normal exposures:** for binary and Cox outcomes Scale removes the γ
   overlap entirely (at least 0.9996 of it), so its intervals should be valid there. The same holds
   under t, uniform and skewed exposures.
3. **Dependent exposures:** Scale leaves overlap under the even, kink and step shapes (binary
   and Cox: it removes 0.37–0.84). The spline directions remove the even overlap completely, and the
   kink and step overlap partly, more with more knots. Not expected: under linear dependence with
   the threshold link Scale removes only 0.52–0.84, while every spline variant removes it fully.
4. **Non-normal exposures, β:** Scale removes at least 0.9975 under t, 0.989–0.998 under
   uniform and 0.953–0.972 under skewed exposures. Adding the derivative spline directions (as
   Spline does) removes at least 0.9987.
5. **Continuous outcomes under dependence** also have overlap (variance inflation of γ⊥ 0.56 for
   Scale under the even and kink shapes), so a fixed-link sandwich can fail there too.

## Files

| File | Contents |
|---|---|
| `tables/summary.md` | the main tables, both estimators and both K |
| `tables/population_mc.csv`, `tables/population_mc_summary.csv` | per-seed Monte Carlo values; means and Monte Carlo SEs |
| `tables/slopes.csv`, `tables/slope_fixtures.json` | the perpendicular slopes and their test fixtures |
| `tables/validation.json` | the planned checks and code hashes |
| `tables/quadrature/` | the exact quadrature (`rank.csv` is the reference the Monte Carlo is checked against) |
| `posthoc/posthoc_input_seeds20.csv` | the 20-seed recheck |

## Reproduce

Run id `population_v2`. On the cluster: `sbatch reproduce/sandwich/link_population.slurm population_v2`
(Monte Carlo and quadrature). The recheck: `reproduce/sandwich/posthoc_population_seeds.py`.

## Detailed results

*Written after the run, in the run's own terms: method and target codes are explained in the [glossary](../../README.md#methods), and file names refer to `tables/`, `figures/` and `posthoc/`.*

**Run.**
- Job 31017155 on `gl40s-8009`, 2026-12-16 19:30–19:37 EST (7 min), peak RSS 50 GB, in the container: Python 3.11.13, NumPy 2.1.2.
- Code hashes are in `validation.json` (`info.code`).
- Each value is a mean over seeds 0–2 at n = 10⁶. Unless a row says otherwise, values use the delete-half jackknife at K = 60.
- Full tables: `summary.md`, with both estimators and both K. Per-seed values: `population_mc.csv`. Means and MCSEs: `population_mc_summary.csv`.

### 11.3: quadrature rerun

`link_population.py` was rerun unchanged in the container (`quadrature_rerun/`).
- Against `population/rank.csv`, which was computed on a Mac, the eigenvalues and traces agree to 1e-16 absolute (6.7e-10 relative or better).
- `trace_fraction_removed` differs only in the three continuous/sigmoid rows (`output`, `input`, `both`). There the trace of K_fixed is 1.5e-33, so the population K is exactly 0 and the fraction is 0/0 roundoff (old 0.009/0.0002/0.026, new 0.0002/0.0007/0.0008).
- Every row whose trace is above roundoff reproduces.

### Validation: 126 of 168 checks passed

| check | estimator | K = 60 | K = 120 |
|---|---|---|---|
| (a) γ-target fraction within 3 MCSE of `rank.csv` (12 per K) | jackknife | 10 | 10 |
| | plug-in | 3 | 3 |
| (b) tangent target, `both` removes ≥ 99% (30 per K) | jackknife | 30 | 30 |
| | plug-in | 25 | 15 |

**(a), jackknife.**
- All eight `output` and `both` checks pass at each K, with |z| ≤ 2.8.
- `input` with the sigmoid link fails at both K: binary 0.77805 vs 0.77716 (z = 4.9 and 5.5), Cox 0.64139 vs 0.63891 (z = 13.7 and 7.7). `input` with the threshold link passes, but its deviations have the same sign (+0.0006 and +0.0018).
- **This failure is open.** The offset does not depend on K: K = 60 and K = 120 agree to 4e-5. Extrapolating the plug-in linearly in K to K = 0 gives the same value as the jackknife. So it is not the O(K/n) projection bias that the jackknife removes.
- **Things checked post hoc that do not explain it.**
  - The quadrature's own resolution check: halving every node moves the fraction by 5e-12.
  - The population definitions. The quadrature and `simulate_data` use the same normalized β, Σ = 0.7I + 0.3, Z₁, Z₂ ~ N(0, 1), Z₃ = ±1, and the same censoring rule. Binary outcomes, which have no censoring, also deviate.
- **The passing checks are near-degenerate.**
  - The fraction is 1 − tr K_L / tr K_fixed. For `output` and `both`, K_L ≈ 0, so their fraction is ≈ 1 whatever error tr K_fixed carries.
  - `input` is the only arm whose fraction is far from 1, which makes it the only check that tests the Monte Carlo against the quadrature. It shows a sub-percent offset of the same sign in all four cells: K_input/K_fixed is 0.2–0.7% of itself below the quadrature.
- **Absolute traces (jackknife; same normalization, per observation).** Against `rank.csv`:
  - Binary: tr K_fixed is 0.4–0.6% high (z = 2.1 and 3.1), and tr K_input agrees (sigmoid 1.0002, threshold 1.004).
  - Cox: tr K_fixed agrees (1.0009), and tr K_input is 0.2–0.6% low (z = −1.2 and −2.3).
  - With three seeds the MCSE has 2 df, so the 5% critical value is t = 4.3. Taken one at a time these deviations are not resolved; only the ratio, whose seed noise largely cancels, resolves the offset.
  - The offset is not confined to one arm, and its cause is open.
- **Consequences.**
  - Every fraction in these tables that is not near 1 (`input`, `both_dspline6`, and the kink and step rows) may carry an offset of the same sub-percent size. No conclusion below depends on that resolution.
  - Acceptance test 6 of the plan asks for this validation to pass before the non-normal exposure run starts. As specified it does not pass (the four `input`/sigmoid checks), and that is open for stage 3.

**(a), plug-in.** It fails every `output` and `both` check (z = −16 to −38), as the plan predicted from its O(K/n) bias.

**(b).** The jackknife passes all 60 checks. The plug-in falls to 0.973–0.989 in the Cox and threshold cells, especially at K = 120.

**K stability (jackknife).**
- Largest |K = 60 − K = 120| difference in the γ-target fraction: 2e-4 or less in every design except `step_dep`, where it reaches 0.010 (`both_full10`, continuous). The cubic basis of 60 functions of U has not converged for the step design, so its γ fractions carry roughly ±0.01.
- Tangent target: 0.0035 or less, within its MCSE (up to 0.011).
- **Noise floor.** Jackknifed fractions can exceed 1 by up to about 0.003 (Cox, tangent target), because negative eigenvalues of K are reported unclipped.

### γ target, normal exposures, by design (fraction of trace(K_fixed) removed)

| design | outcome | link | output | input | both | both_spline4 | both_spline6 | both_spline10 | both_dspline6 | both_full6 | both_full10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| independent | binary | sigmoid | 0.9994 | 0.7781 | 1.0001 | 1.0001 | 1.0001 | 1.0001 | 1.0001 | 1.0001 | 1.0001 |
| independent | binary | threshold | 0.9997 | 0.7088 | 1.0000 | 1.0000 | 1.0000 | 0.9999 | 1.0000 | 1.0000 | 0.9998 |
| independent | cox | sigmoid | 0.9997 | 0.6414 | 1.0000 | 1.0001 | 1.0001 | 1.0001 | 1.0001 | 1.0001 | 1.0001 |
| independent | cox | threshold | 0.9997 | 0.4751 | 1.0000 | 1.0000 | 0.9999 | 1.0000 | 1.0000 | 0.9999 | 0.9999 |
| linear_dep | binary | sigmoid | 0.9510 | 0.6140 | 0.9906 | 1.0000 | 1.0000 | 1.0000 | 0.9997 | 1.0000 | 1.0000 |
| linear_dep | binary | threshold | 0.5227 | 0.3632 | 0.5228 | 1.0000 | 1.0000 | 1.0000 | 0.9769 | 1.0000 | 1.0000 |
| linear_dep | cox | sigmoid | 0.9347 | 0.4637 | 0.9868 | 1.0000 | 1.0000 | 1.0000 | 0.9997 | 1.0000 | 1.0000 |
| linear_dep | cox | threshold | 0.8430 | 0.3616 | 0.8445 | 1.0000 | 1.0000 | 1.0000 | 0.9917 | 1.0000 | 1.0000 |
| even_dep | binary | sigmoid | 0.4043 | 0.3148 | 0.4046 | 1.0000 | 1.0000 | 1.0000 | 0.8401 | 1.0000 | 1.0000 |
| even_dep | binary | threshold | 0.2089 | 0.2017 | 0.4647 | 1.0000 | 1.0000 | 1.0000 | 0.8959 | 1.0000 | 1.0000 |
| even_dep | cox | sigmoid | 0.4118 | 0.2506 | 0.4962 | 1.0000 | 1.0000 | 1.0000 | 0.9924 | 1.0000 | 1.0000 |
| even_dep | cox | threshold | 0.2663 | 0.1650 | 0.5514 | 1.0000 | 1.0000 | 1.0000 | 0.9882 | 1.0000 | 1.0000 |
| kink_dep | binary | sigmoid | 0.3684 | 0.2868 | 0.3686 | 0.9191 | 0.9735 | 0.9986 | 0.9341 | 0.9980 | 0.9998 |
| kink_dep | binary | threshold | 0.2065 | 0.1950 | 0.5213 | 0.9940 | 0.9998 | 1.0000 | 0.8342 | 1.0000 | 1.0000 |
| kink_dep | cox | sigmoid | 0.4199 | 0.2463 | 0.4876 | 0.9311 | 0.9777 | 0.9989 | 0.9970 | 0.9983 | 0.9999 |
| kink_dep | cox | threshold | 0.3074 | 0.1594 | 0.6400 | 0.9907 | 0.9997 | 1.0000 | 0.9763 | 1.0000 | 1.0000 |
| step_dep | binary | sigmoid | 0.5844 | 0.3601 | 0.6891 | 0.8525 | 0.9026 | 0.9413 | 0.9325 | 0.9539 | 0.9774 |
| step_dep | binary | threshold | 0.4110 | 0.1789 | 0.6997 | 0.8722 | 0.8843 | 0.9353 | 0.8977 | 0.9501 | 0.9656 |
| step_dep | cox | sigmoid | 0.5381 | 0.2230 | 0.7375 | 0.8475 | 0.8866 | 0.9291 | 0.9120 | 0.9410 | 0.9732 |
| step_dep | cox | threshold | 0.5444 | 0.0969 | 0.8448 | 0.8595 | 0.8674 | 0.9237 | 0.9169 | 0.9415 | 0.9590 |

### γ target, independent design, by exposure law

| x_dist | outcome | link | output | input | both | both_spline6 | both_full6 |
|---|---|---|---|---|---|---|---|
| normal | binary | sigmoid | 0.9994 | 0.7781 | 1.0001 | 1.0001 | 1.0001 |
| normal | binary | threshold | 0.9997 | 0.7088 | 1.0000 | 1.0000 | 1.0000 |
| normal | cox | sigmoid | 0.9997 | 0.6414 | 1.0000 | 1.0001 | 1.0001 |
| normal | cox | threshold | 0.9997 | 0.4751 | 1.0000 | 0.9999 | 0.9999 |
| skewed | binary | sigmoid | 0.9993 | 0.8044 | 0.9999 | 0.9999 | 0.9999 |
| skewed | binary | threshold | 0.9996 | 0.6874 | 1.0001 | 0.9999 | 0.9999 |
| skewed | cox | sigmoid | 0.9995 | 0.6578 | 0.9999 | 0.9999 | 1.0000 |
| skewed | cox | threshold | 0.9995 | 0.4907 | 0.9999 | 0.9999 | 0.9999 |
| t | binary | sigmoid | 0.9995 | 0.7006 | 1.0002 | 1.0002 | 1.0003 |
| t | binary | threshold | 1.0001 | 0.6753 | 1.0005 | 1.0005 | 1.0004 |
| t | cox | sigmoid | 0.9997 | 0.5218 | 1.0000 | 1.0001 | 1.0002 |
| t | cox | threshold | 1.0000 | 0.4437 | 1.0002 | 1.0003 | 1.0003 |
| uniform | binary | sigmoid | 0.9993 | 0.6286 | 0.9999 | 0.9999 | 0.9999 |
| uniform | binary | threshold | 0.9996 | 0.6223 | 0.9999 | 0.9999 | 0.9999 |
| uniform | cox | sigmoid | 0.9994 | 0.4184 | 0.9996 | 0.9999 | 1.0000 |
| uniform | cox | threshold | 0.9999 | 0.4137 | 1.0000 | 1.0001 | 1.0001 |

Continuous outcomes are left out under independence, because the population K is 0 there.

### Tangent target, independent design, by exposure law

| x_dist | outcome | link | output | input | both | both_spline6 | both_dspline6 | both_full6 |
|---|---|---|---|---|---|---|---|---|
| normal | binary | sigmoid | 0.7169 | 0.9999 | 0.9999 | 1.0000 | 1.0001 | 1.0002 |
| normal | binary | threshold | 0.6736 | 0.9993 | 0.9994 | 0.9996 | 0.9999 | 1.0002 |
| normal | cox | sigmoid | 0.5558 | 1.0010 | 1.0010 | 1.0011 | 1.0013 | 1.0013 |
| normal | cox | threshold | 0.4255 | 0.9996 | 0.9998 | 1.0002 | 1.0008 | 1.0022 |
| skewed | binary | sigmoid | 0.6891 | 0.9513 | 0.9531 | 0.9982 | 0.9997 | 0.9998 |
| skewed | binary | threshold | 0.6094 | 0.9477 | 0.9578 | 0.9799 | 0.9999 | 1.0010 |
| skewed | cox | sigmoid | 0.5431 | 0.9705 | 0.9719 | 0.9985 | 1.0004 | 1.0005 |
| skewed | cox | threshold | 0.4018 | 0.9452 | 0.9631 | 0.9811 | 1.0015 | 1.0028 |
| t | binary | sigmoid | 0.6224 | 0.9997 | 0.9999 | 1.0000 | 1.0001 | 1.0001 |
| t | binary | threshold | 0.6374 | 0.9972 | 0.9975 | 0.9996 | 1.0000 | 1.0005 |
| t | cox | sigmoid | 0.4292 | 1.0003 | 1.0004 | 1.0004 | 1.0006 | 1.0006 |
| t | cox | threshold | 0.3953 | 0.9979 | 0.9986 | 1.0013 | 1.0015 | 1.0009 |
| uniform | binary | sigmoid | 0.5280 | 0.9974 | 0.9984 | 0.9992 | 0.9993 | 0.9993 |
| uniform | binary | threshold | 0.5637 | 0.9873 | 0.9886 | 0.9978 | 0.9988 | 1.0002 |
| uniform | cox | sigmoid | 0.3278 | 0.9969 | 0.9980 | 0.9988 | 0.9988 | 0.9987 |
| uniform | cox | threshold | 0.3512 | 0.9876 | 0.9916 | 1.0007 | 1.0013 | 1.0017 |

### Variance inflation of γ⊥ at the truth (VI = c'I_F⁻¹c / c'I_L⁻¹c − 1), sigmoid link, normal exposures

| design | outcome | both | both_spline4 | both_spline6 | both_spline10 | both_dspline6 | both_full6 | both_full10 |
|---|---|---|---|---|---|---|---|---|
| independent | binary | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| independent | continuous | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| independent | cox | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| linear_dep | binary | 0.0065 | 0.0000 | 0.0000 | 0.0000 | 0.0002 | 0.0000 | 0.0000 |
| linear_dep | continuous | 0.0091 | 0.0000 | 0.0000 | 0.0000 | 0.0003 | 0.0000 | 0.0000 |
| linear_dep | cox | 0.0085 | 0.0000 | 0.0000 | 0.0000 | 0.0002 | 0.0000 | 0.0000 |
| even_dep | binary | 0.4296 | 0.0000 | 0.0000 | 0.0000 | 0.1154 | 0.0000 | 0.0000 |
| even_dep | continuous | 0.5631 | 0.0000 | 0.0000 | 0.0000 | 0.1743 | 0.0000 | 0.0000 |
| even_dep | cox | 0.4147 | 0.0000 | 0.0000 | 0.0000 | 0.0063 | 0.0000 | 0.0000 |
| kink_dep | binary | 0.5001 | 0.0641 | 0.0210 | 0.0011 | 0.0522 | 0.0016 | 0.0001 |
| kink_dep | continuous | 0.5624 | 0.0692 | 0.0208 | 0.0009 | 0.0751 | 0.0015 | 0.0001 |
| kink_dep | cox | 0.4247 | 0.0570 | 0.0185 | 0.0009 | 0.0025 | 0.0014 | 0.0001 |
| step_dep | binary | 0.2205 | 0.1046 | 0.0691 | 0.0416 | 0.0479 | 0.0327 | 0.0160 |
| step_dep | continuous | 0.2620 | 0.1327 | 0.0843 | 0.0486 | 0.0602 | 0.0406 | 0.0185 |
| step_dep | cox | 0.2439 | 0.1417 | 0.1054 | 0.0659 | 0.0817 | 0.0548 | 0.0249 |

Values below 5e-5 in absolute value are shown as 0.

### Perpendicular slopes d'L_γ(h), sigmoid link, mean of seeds 0–2

See the table in `summary.md`. In short:
- **`even_dep`.** Every `both_spline` arm and both `both_full` arms have slope 0 to within 4e-12 (`both_spline*` within 4e-14), against −0.49 to −0.60 for `both`. `both_dspline6` is not zero: −0.17 (binary), −0.25 (continuous), −0.011 (Cox).
- **`kink_dep`.** The slope shrinks with m: binary −0.101, −0.034 and −0.0019 for m = 4, 6 and 10, and `both_full10` gives −0.0002.
- **`step_dep`.** The slope shrinks more slowly: binary −0.17, −0.12 and −0.078, and `both_full10` gives −0.038.
- **`linear_dep`.** `both` gives −0.011 to −0.015, and every spline arm 0.
- **Fixtures.** The acceptance-test-3 fixtures (`slope_fixtures.json`: seed 0, n = 100,000, binary) were recorded in the container. The `test_truth_slopes_of_the_spline_arms` test passed against them in the same job.

### Expectations against results

1. **Non-Gaussian exposures, γ target: as expected.** `output` removes 0.9993–1.0001 and `both` 0.9996–1.0005 for binary and Cox under t₅, uniform and skewed exposures, as under normal exposures. `input` depends strongly on the exposure law (0.41–0.80).
2. **Non-Gaussian exposures, tangent target: as expected.**
   - `both` removes at least 0.9993 under normal exposures and at least 0.9975 under t₅.
   - Under uniform exposures it removes 0.989–0.998, and under skewed exposures 0.953–0.972.
   - Adding r⊙S₆ (`both_dspline6`, `both_full6`) restores at least 0.9987 everywhere, and at least 0.9997 under skewed exposures.
3. **Dependence, γ target: mostly as expected, with one exception.**
   - `both` leaves overlap under `even_dep`, `kink_dep` and `step_dep` (binary and Cox: it removes 0.40–0.55, 0.37–0.64 and 0.69–0.84).
   - Every `both_spline` arm removes the even overlap to Monte Carlo noise (0.99996 or more).
   - Kink overlap is removed partly, more as m grows (binary sigmoid 0.919, 0.974, 0.9986). Step overlap is removed partly (binary and Cox: 0.85–0.87 for m = 4, up to 0.96–0.98 for `both_full10`; continuous sigmoid from 0.76), with the K caveat above.
   - **Not expected:** under `linear_dep`, `both` removes 0.98–0.99 with the sigmoid link but only 0.52–0.84 with the threshold link. Every spline arm removes it fully.
4. **Slopes: as expected.** They are zero under `even_dep` for the spline arms, and nonzero but shrinking with m under `kink_dep` and `step_dep`.
5. **Continuous outcomes under dependence: as expected.** K is not 0, for example VI(γ⊥) for `both` is 0.56 under `even_dep` and `kink_dep`, so a fixed-link sandwich can lose γ⊥ coverage there.

### Follow-up (post hoc, 2026-12-17): the four failed test-6 checks with 20 seeds

The failed checks rested on a Monte Carlo SE from three seeds (2 degrees of freedom). Rule fixed before
the rerun: a check passes if the jackknife `input` fraction is within 3 MCSE of `rank.csv` with the MCSE
from 20 seeds. `reproduce/sandwich/posthoc_population_seeds.py` (the unchanged `overlap_unit`, seeds
0–19, n = 10⁶, run locally on a Mac, so the datasets differ from the container's seeds 0–2), output
`posthoc_input_seeds20.csv`:

| cell | K = 60: difference (z) | K = 120: difference (z) |
|---|---|---|
| binary sigmoid | +0.00023 (+1.0) | +0.00025 (+1.1) |
| binary threshold | +0.00056 (+1.2) | +0.00061 (+1.4) |
| Cox sigmoid | −0.00023 (−0.6) | −0.00021 (−0.5) |
| Cox threshold | −0.00006 (−0.1) | +0.00001 (0.0) |

All eight pass. The between-seed SD with 20 seeds is 0.0010 (binary sigmoid) and 0.0017 (Cox sigmoid),
against 0.0003–0.0006 from three seeds, so the original failures came from an
underestimated MCSE, not from an offset between the Monte Carlo and the quadrature.
