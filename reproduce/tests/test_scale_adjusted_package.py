"""The package's scale-adjusted sandwich reproduces the research scoring step
(reproduce/sandwich/link_update.py) live, on models fitted here: NeuralPLSI.inference_sandwich
with adjust='scale' and 'spline' against arms both and both_full6, and scale_adjusted_sandwich
with adjust='none' (the step with the link held fixed) against arm fixed.
python/tests/test_scale_adjusted.py checks the same against stored reference values.

Synthetic data drawn here (no LAPACK-dependent generator), so the check runs anywhere.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'sandwich'))

import link_experiment as le  # noqa: E402
import link_update as lu  # noqa: E402

from neuralplsi import NeuralPLSI, scale_adjusted_sandwich  # noqa: E402


def data(family, n=600, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(n, 4))
    Z = np.column_stack([rng.normal(size=n), rng.choice([0., 1.], size=n)])
    beta = np.array([0.7, 0.5, -0.4, 0.3])
    beta /= np.linalg.norm(beta)
    f = 2.5*np.tanh(X @ beta)+Z @ np.array([0.8, -0.4])
    if family == 'continuous':
        y = f+rng.normal(size=n)
    elif family == 'binary':
        y = (rng.uniform(size=n) < 1/(1+np.exp(-f))).astype(float)
    else:
        t = rng.exponential(np.exp(-f))
        c = rng.exponential(np.median(t)*2, size=n)
        y = np.column_stack([np.minimum(t, c), (t <= c).astype(float)])
    return X, Z, y


def fitted(family, intercept=False):
    X, Z, y = data(family)
    model = NeuralPLSI(family=family, optimizer='adam_frozen', hidden_units=16, max_iter=60,
                       add_intercept=intercept).fit(X, Z, y, random_state=3)
    return model, X, Z, y


ARMS = {'none': 'fixed', 'scale': 'both', 'spline': 'both_full6'}


@pytest.mark.parametrize('family,intercept', [('continuous', False), ('binary', False), ('cox', False),
                                              ('continuous', True), ('binary', True)])
@pytest.mark.parametrize('adjust', list(ARMS))
def test_package_matches_research_scoring(family, intercept, adjust):
    model, X, Z, y = fitted(family, intercept)
    arm = ARMS[adjust]
    _, grid = le.make_grid(model, X)
    ref = lu.score_from_grid(X, Z, y, family, model.beta, model.gamma, grid, le.link_values(model, grid),
                             arms=[arm], intercept=model.intercept_val if intercept else None)['arms'][arm]
    assert ref['status'] in ('ok', 'reduced_rank')
    if adjust == 'none':     # inference_sandwich(adjust='none') is the package's own sandwich instead
        out = scale_adjusted_sandwich(X, Z, y, family, model.beta, model.gamma, grid, le.link_values(model, grid),
                                      adjust='none', intercept=model.intercept_val)
    else:
        out = model.inference_sandwich(X, Z, y, adjust=adjust, m=6)
    p, q = X.shape[1], Z.shape[1]
    # With an intercept, adjust='spline' does not report it (the spline terms carry the link's level).
    shown = p+q+(1 if intercept and adjust != 'spline' else 0)
    assert ('intercept_se' in out) == (shown > p+q)
    est = np.r_[out['beta_hat'], out['gamma_hat'], [out['intercept_hat']] if shown > p+q else []]
    se = np.r_[out['beta_se'], out['gamma_se'], [out['intercept_se']] if shown > p+q else []]
    assert np.allclose(est, np.r_[ref['beta'], ref['gamma']][:shown], rtol=0, atol=1e-9)
    assert np.allclose(se, np.asarray(ref['se'])[:shown], rtol=1e-8, atol=0)
    if adjust == 'none':
        return
    table = model.summary()
    assert np.allclose(table['Coefficient'].to_numpy(), est[:p+q])
    assert np.allclose(table['CI Lower'].to_numpy(), np.r_[out['beta_lb'], out['gamma_lb']])
