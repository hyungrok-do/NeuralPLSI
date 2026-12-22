# Check: where the scale step's population result holds

The population calculation says the output scale removes over 99.9% of the overlap in the simulation
designs. Does that hold for other link amplitudes, covariate effect sizes, binary prevalences and Cox
censoring rates? This is exact quadrature with no random numbers. Run on 2026-12-17, locally in about
40 seconds. Its plan was written before the run.

## Findings

1. **Checks:** all planned checks passed.
2. **Where the output scale removes at least 99%:** for Cox outcomes, link amplitude ≤ 1 with
   covariate effects at least the design's at every censoring rate tried, and some other
   configurations. For binary outcomes, prevalence 0.5, except amplitude 2 with covariate effects no
   larger than the design's.
3. **The simulation designs are inside that region.** Binary prevalence is 0.50 (sigmoid) and 0.62
   (threshold), where 0.9994 and 0.9996 is removed.
4. **Binary outcomes away from prevalence 0.5 need a constant added** to the scoring step before
   the result holds. That is a population result; no simulation has tested it.

## Files

| File | Contents |
|---|---|
| `tables/summary.md`, `tables/checks.json` | the main tables and the checks |
| `tables/popsweep.csv` | the fraction removed over the grid of amplitudes, effect sizes, prevalences and censoring |
| `tables/resolution.csv` | quadrature resolution checks |
| `tables/intercept_posthoc.csv` | post hoc: the same with a constant added |

## Reproduce

Run id `popsweep_v1`: `PYTHONPATH=python:reproduce/sandwich python reproduce/sandwich/link_popsweep.py --run-id popsweep_v1`.

## Detailed results

*Written after the run, in the run's own terms: method and target codes are explained in the [glossary](../../README.md#methods), and file names refer to `tables/`, `figures/` and `posthoc/`.*

Written 2026-12-17. Every number below is in `popsweep.csv`, `resolution.csv`,
`intercept_posthoc.csv`, `checks.json` or `summary.md`, all written by
`reproduce/sandwich/link_popsweep.py` (see Reproduce). The run is exact quadrature
with no random numbers. It ran locally (macOS) in 40 s.

### Checks (all passed)

- `link_population.py` with the new parameters reproduces `population/rank.csv` and
  `b3_scaling.csv` byte for byte.
- The design's own configurations match the `rank.csv` fractions to 3.8 × 10⁻¹¹.
- Continuous: trace(K_fixed) is at most 1.5 × 10⁻³³ in all nine configurations.
- Halving the quadrature nodes changes no fraction by more than 6.0 × 10⁻⁷.

### Fractions removed

**Cox** (27 configurations, censored share 0.27–0.71):
- `output` removes 0.952–0.999997, and at least 0.99 in 20 of 27 configurations.
- Below 0.99:
  - amplitude 2 with c_γ = 0.5: 0.974, 0.962, 0.952 at censoring rates 0.3, 1, 3;
  - amplitude 2 with c_γ = 1: 0.987 at rate 1, 0.981 at rate 3;
  - amplitude 1 with c_γ = 0.5: 0.988 at rate 1, 0.968 at rate 3.
- `both` adds at most 0.010 to `output`.

**Binary, b0 = 0** (prevalence 0.5, 9 configurations):
- `output` removes 0.961–0.999998, and at least 0.99 in 7 of 9.
- Below 0.99: amplitude 2 with c_γ = 0.5 (0.961) and with c_γ = 1 (0.990, just under).
- `both` removes 0.996–1.

**Binary, b0 = −2 or −4** (prevalence 0.03–0.34, 18 configurations): **`output` removes only
0.0001–0.56, and `both` 0.0005–0.62. The plan did not predict this.**

**Post hoc: the missing direction is the constant** (`intercept_posthoc.csv`). The plan did not
include this analysis; it was added after seeing the binary b0 ≠ 0 rows.
- The fitted link's level is a link direction that every arm holds fixed. With b0 = 0 the design
  is symmetric, so the weight p(1 − p) is even in f0 and the constant is orthogonal to Z: adding
  it changes nothing (difference 0.0).
- With b0 ≠ 0 the constant alone removes 0.00002–0.997.
- **`output` plus the constant removes 0.932–0.99998, and at least 0.99 in 13 of 18
  configurations.** `both` plus the constant removes 0.958–0.99998.
- Below 0.99 with the constant:
  - amplitude 2 with c_γ ≤ 1: 0.932–0.982;
  - amplitude 1 with c_γ = 0.5, b0 = −2: 0.970.
- In the Cox metric constants have zero norm, so Cox has no such gap.

### Expectations

- **Larger amplitude lowers the fraction:** yes, for Cox and for binary with b0 = 0.
- **Rarer outcomes lower it:** not in the expected way.
  - In binary, the large drop at b0 ≠ 0 comes from the constant, not from the scale.
  - With the constant added, b0 = −4 is not uniformly worse than b0 = 0.
- **Little change with c_γ:** wrong. A smaller c_γ lowers the fraction, for example Cox at
  amplitude 2: 0.952–0.974 at c_γ = 0.5 against 0.9986–0.9997 at c_γ = 2.
- **`both` at or above `output` everywhere:** yes.

### Answer

**Where `output` removes at least 99% of the overlap:**
- **Cox:** amplitude ≤ 1 with c_γ ≥ 1 at any of the three censoring rates, plus some other
  configurations.
- **Binary:** prevalence 0.5 except at amplitude 2 with c_γ ≤ 1.
- So the 99.9% figure holds near the design's own values. It does not carry over to stronger
  links with weaker covariate effects (all outcomes), or to heavier censoring (Cox).
- **For binary data away from prevalence 0.5, `output` alone is not enough.** The constant must
  be added before the figure holds.

**Consequences:**
- The simulation designs are in the safe region: binary prevalence is 0.50 (sigmoid) and 0.62
  (threshold), where `rank.csv` gives 0.9994 and 0.9996.
- The scoring arms of the simulation studies have no constant column.
- `score_from_grid`'s `intercept=` option (added for NHANES) supplies the constant. This
  sweep says binary applications away from prevalence 0.5 need it. That is a population result;
  no simulation has tested it.
