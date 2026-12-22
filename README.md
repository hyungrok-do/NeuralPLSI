# NeuralPLSI

This repository contains the Python and R packages for the paper [Neural Network-based Partial-Linear Single-Index Models for Environmental Mixtures Analysis](https://arxiv.org/abs/2512.11593). NeuralPLSI estimates the joint effect of multiple exposures on a health outcome and the relative contribution of each exposure to that effect. It supports continuous, binary, and time-to-event outcomes.

You may also try the [web demo](https://hyungrok-do.github.io/NeuralPLSI/), which runs in the browser without any installation.

## Model

For exposures $X$ and covariates $Z$, the model is

```math
g(\beta^{T} X) + \gamma^{T} Z, \quad \lVert \beta \rVert = 1
```

- $\beta$ is the set of exposure weights. The single index $\beta^{T} X$ summarizes the mixture into one number, and each weight is the relative contribution of the corresponding exposure.
- $g$ describes how the outcome changes with the index. It is estimated with a small neural network, so the relationship can be nonlinear.
- $\gamma$ is the set of covariate effects, which are interpreted as in a usual regression model.

The model describes the mean of a continuous outcome, the log odds of a binary outcome, and the log relative hazard of a time-to-event outcome (Cox model).

## Installation

Both packages are compiled during installation and require a C++17 compiler.

### Python

Python 3.10 or later and CMake 3.16 or later are required, on Linux or macOS.

```bash
pip install "git+https://github.com/hyungrok-do/NeuralPLSI.git"
```

### R

```r
# install.packages("remotes")
remotes::install_github("hyungrok-do/NeuralPLSI", subdir = "r")
```

## Quick Start

The examples below fit the model to simulated data and summarize the estimates with standard errors and 95% confidence intervals.

### Python

```python
import numpy as np
from neuralplsi import NeuralPLSI, simulate_data

# X: exposures, Z: covariates, y: binary outcome
X, Z, y, *_ = simulate_data(2000, outcome='binary', g_type='sigmoid', seed=0)

model = NeuralPLSI(family='binary', add_intercept=True)
model.fit(X, Z, y)
model.inference_sandwich(X, Z, y)
print(model.summary())

# estimated g over a range of index values
index = np.linspace(-2, 2, 101)
g = model.g_function(index)

# predicted probabilities
prob = model.predict_proba(X, Z)
```

The [tutorial notebook](python/examples/tutorial.ipynb) walks through a complete example with plots.

### R

```r
library(neuralplsi)

# x: exposures, z: covariates, y: continuous outcome
set.seed(1)
n <- 1000
x <- matrix(rnorm(6 * n), n, 6) * sqrt(0.7) + rnorm(n) * sqrt(0.3)
colnames(x) <- c("lead", "cadmium", "mercury", "arsenic", "pfoa", "bpa")
z <- cbind(age = rnorm(n), sex = rbinom(n, 1, 0.5))
index <- drop(x %*% c(0.5, 0.5, -0.5, 0.4, 0.3, 0))
y <- 5 * (plogis(2 * index) - 0.5) + 0.5 * z[, "age"] - 0.3 * z[, "sex"] + rnorm(n)

fit <- neuralplsi(x, z, y, add_intercept = TRUE)
fit <- plsi_sandwich(fit)
summary(fit)
plot(fit)
```

## Using Your Own Data

`X` and `Z` are numeric, with one row per observation and one column per variable. The outcome is given as follows.

| Outcome | `family` | Python | R |
|---|---|---|---|
| Continuous | `"continuous"` | numeric vector | numeric vector |
| Binary | `"binary"` | 0/1 vector | 0/1 vector |
| Time-to-event | `"cox"` | two columns, time and event (0/1) | `Surv(time, event)` or the same two columns |

Please prepare the data as follows before fitting the model.

- Remove or impute missing values.
- Standardize the exposures so that their weights are comparable. Skewed exposures, such as chemical concentrations, are usually log-transformed first.
- Convert categorical covariates into indicator variables.
- Include an intercept (`add_intercept=True`) for continuous and binary outcomes, as in the examples above. Cox models do not have an intercept.

The weight of the first exposure is always nonnegative, which fixes the sign of the index. The other weights are read relative to it and together with the direction of $g$.

## Standard Errors and Confidence Intervals

| | Python | R | Provides |
|---|---|---|---|
| Sandwich | `inference_sandwich()` | `plsi_sandwich()` | standard errors and Wald intervals for $\beta$ and $\gamma$ |
| Bootstrap | `inference_bootstrap()` | `plsi_bootstrap()` | standard errors and percentile intervals for $\beta$ and $\gamma$, and pointwise bands for $g$ |

The sandwich estimator accounts for the estimation of $g$ and requires only a single fit, so it is fast even for large data. The bootstrap refits the model on every resample and takes longer. We recommend the bootstrap when intervals for $g$ are needed, or when the sample is small (around 500) and the outcome is binary or time-to-event.

```python
boot = model.inference_bootstrap(X, Z, y, n_samples=1000, g_grid=index)
lower, upper = boot['g_lb'], boot['g_ub']
```

```r
fit <- plsi_bootstrap(fit, B = 1000)
plot(fit)
```

## Spline-based PLSI

Both packages also include the spline-based PLSI of [Wang et al. (2020)](https://doi.org/10.1186/s12940-020-00644-4), which we compare with in the paper. It is available as `SplinePLSI` in Python and `splineplsi()` in R, and takes the same data.

## Documentation

- [`python/`](python/README.md) and [`r/`](r/README.md) describe all options of the packages, prediction, and saving models. A model saved in one language can be loaded in the other.
- [`web/`](web/README.md) contains the web demo. It runs on your own CSV file, the NHANES example, or simulated data, and the data stay on your computer.
- [`core/`](core/README.md) contains the C++ implementation shared by the packages and the web demo, and describes the optimization in detail. It can also be used directly from C or C++.

## Reproducing the Paper Results

[`reproduce/`](reproduce/README.md) contains the code for the simulation studies and the NHANES analysis, and [`results/`](results/README.md) contains the summarized results. The NHANES data in [`NHANES/`](NHANES) are from the supplementary material of [Wang et al. (2020)](https://doi.org/10.1186/s12940-020-00644-4), distributed under CC BY 4.0.

## Citation

Please cite as:

```bibtex
@article{do2025neural,
  title={Neural Network-based Partial-Linear Single-Index Models for Environmental Mixtures Analysis},
  author={Do, Hyungrok and Wang, Yuyan and Liu, Mengling and Lee, Myeonggyun},
  journal={arXiv preprint arXiv:2512.11593},
  year={2025}
}
```

If you use the spline-based PLSI or the NHANES data, please also cite:

```bibtex
@article{wang2020family,
  title={A family of partial-linear single-index models for analyzing complex environmental exposures with continuous, categorical, time-to-event, and longitudinal health outcomes},
  author={Wang, Yuyan and Wu, Yinxiang and Jacobson, Melanie H and Lee, Myeonggyun and Jin, Peng and Trasande, Leonardo and Liu, Mengling},
  journal={Environmental Health},
  volume={19},
  pages={96},
  year={2020},
  doi={10.1186/s12940-020-00644-4}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
