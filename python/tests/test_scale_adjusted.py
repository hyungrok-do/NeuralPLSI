"""The scale-adjusted sandwich: the spline basis, the family terms, the step
itself, NeuralPLSI.inference_sandwich, and agreement with the reference
implementation used for the simulations in results/sandwich/link_update
(python/tests/data)."""
import json
from pathlib import Path

import numpy as np
import pytest

from neuralplsi import NeuralPLSI, scale_adjusted, scale_adjusted_sandwich
from neuralplsi.simulation import simulate_data

REFERENCE = Path(__file__).resolve().parent/'data'/'scale_adjusted_reference.json'
FAMILIES = ('continuous', 'binary', 'cox')
# (family, pilot intercept) of the reference fixture; each is scored with every adjustment
REFERENCE_CASES = [('continuous', None), ('continuous', 0.1), ('binary', None), ('binary', -0.2), ('cox', None)]
REFERENCE_ADJUSTMENTS = [('none', 6), ('scale', 6), ('spline', 6), ('spline', 10)]


def plsi_data(family, n=400, seed=0, link=lambda u: 2.5*np.tanh(u), ties=False):
    """A PLSI sample with four exposures and two covariates (Cox: (time, event) rows)."""
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(n, 4))
    Z = np.column_stack([rng.normal(size=n), rng.choice([-1., 1.], size=n)])
    beta = np.array([0.7, 0.5, -0.4, 0.3])
    beta /= np.linalg.norm(beta)
    gamma = np.array([0.8, -0.4])
    f = link(X @ beta)+Z @ gamma
    if family == 'continuous':
        y = f+rng.normal(size=n)
    elif family == 'binary':
        y = (rng.uniform(size=n) < 1/(1+np.exp(-f))).astype(float)
    else:
        T = rng.exponential(1/np.exp(f))
        C = rng.exponential(np.median(1/np.exp(f))/0.3, size=n)
        time = np.minimum(T, C)
        if ties:
            time = np.round(time, 1)+0.1
        y = np.column_stack([time, (T <= C).astype(float)])
    return X, Z, y, beta, gamma


def pilot_link(scale=1.1, shift=0.05):
    """A fitted link that differs from the true 2.5 tanh(u) in scale, level and slope."""
    grid = np.linspace(-10, 10, 4001)
    return grid, scale*2.5*np.tanh(grid)+shift+0.02*grid


def pilot_fit(family, n=500, seed=11):
    """Data and a pilot fit near the truth, as scored by the reference fixture."""
    X, Z, y, beta, gamma = plsi_data(family, n=n, seed=seed)
    return X, Z, y, beta+np.array([0.03, -0.02, 0.01, 0.02]), gamma+np.array([0.05, -0.03])


# ------------------------------------------------------------------ log-likelihoods

def cox_loglik(F, eta, y, theta):
    """Breslow log partial likelihood by a direct loop (ties share the full risk set)."""
    time, event = y[:, 0], y[:, 1]
    lin = eta+F @ theta
    return sum(lin[i]-np.log(np.sum(np.exp(lin[time >= time[i]]))) for i in np.flatnonzero(event))


def cox_score_weighted(F, eta, y, weights):
    """Score of the case-weighted Breslow partial likelihood, by a direct loop."""
    time, event = y[:, 0], y[:, 1]
    r = weights*np.exp(eta)
    S = np.zeros(F.shape[1])
    for i in np.flatnonzero(event):
        risk = time >= time[i]
        S += weights[i]*(F[i]-r[risk] @ F[risk]/r[risk].sum())
    return S


def binary_loglik(F, eta, y, theta):
    lin = eta+F @ theta
    return np.sum(y*lin-np.logaddexp(0, lin))


def continuous_loglik(F, eta, y, theta):
    """Gaussian log-likelihood with unit variance, up to a constant."""
    return -0.5*np.sum((y-eta-F @ theta)**2)


LOGLIK = dict(continuous=continuous_loglik, binary=binary_loglik, cox=cox_loglik)


def finite_gradient(fun, k, h=1e-6):
    return np.array([(fun(h*np.eye(k)[i])-fun(-h*np.eye(k)[i]))/(2*h) for i in range(k)])


# ------------------------------------------------------------------ the spline basis

@pytest.mark.parametrize('m', [4, 6, 10])
def test_basis_sums_to_one_reproduces_cubics_and_puts_knots_at_quantiles(m):
    u = np.r_[np.random.RandomState(m).normal(scale=1.3, size=3000), -4.2, 3.9]
    S = scale_adjusted.spline_basis(u, m)
    assert S.shape == (len(u), m)
    assert np.abs(S.sum(axis=1)-1).max() <= 1e-12
    for power in range(4):
        coef = np.linalg.lstsq(S, u**power, rcond=None)[0]
        assert np.abs(S @ coef-u**power).max() <= 1e-10
    np.testing.assert_allclose(S @ scale_adjusted.greville(u, m), u, rtol=0, atol=1e-12)
    knots = scale_adjusted.spline_knots(u, m)
    assert len(knots) == m+4
    np.testing.assert_array_equal(knots[:4], u.min())
    np.testing.assert_array_equal(knots[-4:], u.max())
    np.testing.assert_allclose(knots[4:-4], np.quantile(u, np.arange(1, m-3)/(m-3)))


def test_six_functions_have_interior_knots_at_the_terciles():
    u = np.random.RandomState(0).standard_t(5, size=2000)
    np.testing.assert_allclose(scale_adjusted.spline_knots(u, 6)[4:6], np.quantile(u, [1/3, 2/3]))
    with pytest.raises(ValueError):
        scale_adjusted.spline_knots(u, 3)
    with pytest.raises(scale_adjusted.ScaleAdjustedError):
        scale_adjusted.spline_knots(np.ones(10), 6)


@pytest.mark.parametrize('m', [6, 10])
def test_slope_weighted_basis_spans_the_input_scale(m):
    """j = u g'(u) = sum_k greville_k g'(u) S_k(u): the reason the last r S_m is removed."""
    u = np.random.RandomState(1).normal(size=800)
    grid, values = pilot_link()
    _, r = scale_adjusted.link_at(u, grid, values)
    dS = r[:, None]*scale_adjusted.spline_basis(u, m)
    np.testing.assert_allclose(dS @ scale_adjusted.greville(u, m), u*r, rtol=0, atol=1e-12*np.abs(u*r).max())


def test_tangent_basis_is_orthonormal_and_orthogonal_to_beta():
    b = np.array([0.7, 0.5, -0.4, 0.3])
    b /= np.linalg.norm(b)
    T = scale_adjusted.tangent_basis(b)
    assert T.shape == (4, 3)
    np.testing.assert_allclose(T.T @ T, np.eye(3), atol=1e-14)
    np.testing.assert_allclose(b @ T, 0, atol=1e-14)


def test_link_grid_covers_the_index_at_float32_abscissae():
    X, *_ = plsi_data('continuous', n=300)
    beta = np.array([3., 2., -1., 0.5])
    grid = scale_adjusted.link_grid(X*4, beta)
    u = (X*4) @ (beta/np.linalg.norm(beta))
    assert len(grid) == scale_adjusted.GRID['points'] and grid[0] < u.min() and grid[-1] > u.max()
    np.testing.assert_array_equal(grid.astype(np.float32).astype(np.float64), grid)
    assert scale_adjusted.link_grid(X[:5]*0.01, beta)[-1] == pytest.approx(10, rel=1e-6)


# ------------------------------------------------------------------ the family terms

@pytest.mark.parametrize('family', FAMILIES)
def test_score_and_information_match_derivatives_of_the_log_likelihood(family):
    X, Z, y, *_ = plsi_data(family, n=60, ties=True)
    rng = np.random.RandomState(1)
    F = np.column_stack([Z, rng.normal(size=(60, 3))])
    eta = 0.3*rng.normal(size=60)
    S, A, C = scale_adjusted.family_terms(family, F, eta, y)
    loglik = lambda t: LOGLIK[family](F, eta, y, t)
    np.testing.assert_allclose(S, finite_gradient(loglik, 5), rtol=1e-6, atol=1e-7)
    hessian = np.array([finite_gradient(lambda t, i=i: finite_gradient(lambda s: loglik(s+t), 5, 1e-4)[i], 5, 1e-4)
                        for i in range(5)])
    np.testing.assert_allclose(-hessian, A, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(A, A.T, atol=1e-12)
    assert np.linalg.eigvalsh(C).min() > -1e-10
    if family != 'cox':          # centered row contributions of the score
        e = y-(eta if family == 'continuous' else 1/(1+np.exp(-eta)))
        G = F*e[:, None]
        G -= G.mean(axis=0)
        np.testing.assert_allclose(C, G.T @ G, rtol=1e-12, atol=1e-14)


def test_cox_score_residuals_are_case_weight_derivatives_of_the_score():
    """Lin and Wei's residual q_i is the derivative of the score in subject i's case
    weight (its event and its place in every risk set), also with tied times."""
    X, Z, y, *_ = plsi_data('cox', n=50, ties=True)
    assert len(np.unique(y[:, 0])) < 50
    rng = np.random.RandomState(2)
    F = np.column_stack([Z, rng.normal(size=(50, 2))])
    eta = 0.5*rng.normal(size=50)
    S, A, C = scale_adjusted.family_terms('cox', F, eta, y)
    np.testing.assert_allclose(cox_score_weighted(F, eta, y, np.ones(50)), S, rtol=1e-10, atol=1e-10)
    h = 1e-6
    Q = np.array([(cox_score_weighted(F, eta, y, 1+h*np.eye(50)[i])-cox_score_weighted(F, eta, y, 1-h*np.eye(50)[i]))
                  /(2*h) for i in range(50)])
    np.testing.assert_allclose(Q.sum(axis=0), S, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(Q.T @ Q, C, rtol=1e-6, atol=1e-8)


def test_cox_terms_ignore_a_constant_shift_of_the_predictor():
    X, Z, y, *_ = plsi_data('cox', n=200, ties=True)
    F = np.column_stack([Z, X[:, :2]])
    eta = np.sin(X[:, 0])
    for left, right in zip(scale_adjusted.family_terms('cox', F, eta, y), scale_adjusted.family_terms('cox', F, eta+3.7, y)):
        np.testing.assert_allclose(left, right, rtol=1e-10, atol=1e-12)


# ------------------------------------------------------------------ the step

def test_extra_directions_and_the_columns_removed_by_construction():
    assert scale_adjusted.extra_directions('none', 'binary') == ([], [])
    assert scale_adjusted.extra_directions('scale', 'cox') == (['v', 'j'], [])
    names, removed = scale_adjusted.extra_directions('spline', 'continuous', 6)
    assert names == ['v', 'j', 's1', 's2', 's3', 's4', 's5', 's6', 'ds1', 'ds2', 'ds3', 'ds4', 'ds5']
    assert [name for name, _ in removed] == ['ds6']
    for family, intercept in (('cox', False), ('binary', True)):
        names, removed = scale_adjusted.extra_directions('spline', family, 6, intercept)
        assert names == ['v', 'j', 's1', 's2', 's3', 's4', 's5', 'ds1', 'ds2', 'ds3', 'ds4', 'ds5']
        assert [name for name, _ in removed] == ['s6', 'ds6']
    for bad in (3, 6.0, True):
        with pytest.raises(ValueError):
            scale_adjusted.extra_directions('spline', 'continuous', bad)
    with pytest.raises(ValueError):
        scale_adjusted.extra_directions('full', 'continuous')


@pytest.mark.parametrize('family,intercept', [('continuous', None), ('continuous', 0.1), ('binary', None),
                                              ('binary', -0.2), ('cox', None)])
@pytest.mark.parametrize('adjust', scale_adjusted.ADJUSTMENTS)
def test_every_adjustment_scores_every_family(family, intercept, adjust):
    X, Z, y, beta, gamma = pilot_fit(family)
    grid, values = pilot_link()
    out = scale_adjusted_sandwich(X, Z, y, family, beta, gamma, grid, values, adjust=adjust, intercept=intercept)
    p, q = X.shape[1], Z.shape[1]
    np.testing.assert_allclose(out['beta_pilot'], beta/np.linalg.norm(beta))
    assert np.linalg.norm(out['beta_hat']) == pytest.approx(1)
    assert out['beta_hat'].shape == out['beta_se'].shape == (p,) and out['gamma_se'].shape == (q,)
    reported = intercept is not None and adjust != 'spline'
    assert ('intercept_hat' in out) == reported and ('intercept_se' in out) == reported
    assert out['cov'].shape == ((p+q+1,)*2 if reported else (p+q,)*2)
    se = np.r_[out['beta_se'], out['gamma_se']]
    assert np.isfinite(se).all() and (se > 0).all()
    np.testing.assert_allclose(np.sqrt(np.diag(out['cov']))[:p+q], se, rtol=1e-12)
    z = 1.959963984540054
    np.testing.assert_allclose(out['beta_lb'], out['beta_hat']-z*out['beta_se'], rtol=1e-12)
    np.testing.assert_allclose(out['gamma_ub'], out['gamma_hat']+z*out['gamma_se'], rtol=1e-12)
    # the covariance of the unit vector beta has no radial component
    np.testing.assert_allclose(out['cov'][:p, :p] @ out['beta_hat'], 0, atol=1e-12*np.abs(out['cov']).max())
    expected = {'none': [], 'scale': ['v', 'j']}.get(adjust)
    if expected is not None:
        assert out['directions'] == expected
    else:
        assert out['directions'][:2] == ['v', 'j'] and len(out['directions']) == 12+(intercept is None and family != 'cox')
        assert out['m'] == 6
    if adjust != 'none':
        assert out['output_scale'] == pytest.approx(1+out['direction_coef']['v'])
    assert out['large_step'] == (out['step_se_max'] > scale_adjusted.RANK_POLICY['large_step_se'])
    assert not out['sign_flag']


@pytest.mark.parametrize('family', FAMILIES)
def test_step_is_invariant_to_rotating_the_tangent_basis(family, monkeypatch):
    X, Z, y, beta, gamma = pilot_fit(family, n=400, seed=3)
    grid, values = pilot_link()
    base = {adjust: scale_adjusted_sandwich(X, Z, y, family, beta, gamma, grid, values, adjust=adjust) for adjust in scale_adjusted.ADJUSTMENTS}
    R = np.linalg.qr(np.random.RandomState(4).normal(size=(3, 3)))[0]
    original = scale_adjusted.tangent_basis
    monkeypatch.setattr(scale_adjusted, 'tangent_basis', lambda b: original(b) @ R)
    for adjust in scale_adjusted.ADJUSTMENTS:
        rotated = scale_adjusted_sandwich(X, Z, y, family, beta, gamma, grid, values, adjust=adjust)
        for key in ('beta_hat', 'gamma_hat'):
            np.testing.assert_allclose(rotated[key], base[adjust][key], rtol=1e-8, atol=1e-11)
        scale = np.abs(base[adjust]['cov']).max()
        np.testing.assert_allclose(rotated['cov'], base[adjust]['cov'], rtol=1e-5, atol=1e-7*scale)


def test_linear_link_drops_the_duplicate_scale_direction():
    """With g(u) = u, the input scale u g'(u) equals the output scale g(u)."""
    X, Z, y, beta, gamma = plsi_data('binary', n=500, link=lambda u: u)
    grid = np.linspace(-10, 10, 4001)
    out = scale_adjusted_sandwich(X, Z, y, 'binary', beta, gamma, grid, grid.copy(), adjust='scale')
    assert out['directions'] == ['v'] and [d['name'] for d in out['dropped']] == ['j']
    assert out['input_scale'] is None


def test_unadjusted_step_from_the_maximizer_stays_put():
    """At the maximum of the likelihood with the link held fixed, the unadjusted step is zero."""
    X, Z, y, beta, gamma = plsi_data('continuous', n=400, seed=5)
    grid, values = pilot_link(scale=1.0, shift=0.0)
    b, g = beta.copy(), gamma.copy()
    for _ in range(25):
        out = scale_adjusted_sandwich(X, Z, y, 'continuous', b, g, grid, values, adjust='none')
        b, g = out['beta_hat'], out['gamma_hat']
    again = scale_adjusted_sandwich(X, Z, y, 'continuous', b, g, grid, values, adjust='none')
    np.testing.assert_allclose(again['beta_hat'], b, atol=1e-9)
    np.testing.assert_allclose(again['gamma_hat'], g, atol=1e-9)


def test_invalid_inputs_are_rejected():
    X, Z, y, beta, gamma = plsi_data('binary', n=200)
    grid, values = pilot_link()
    with pytest.raises(scale_adjusted.ScaleAdjustedError):
        scale_adjusted_sandwich(X, Z, y, 'binary', beta, gamma, grid[::-1], values)
    with pytest.raises(scale_adjusted.ScaleAdjustedError, match='outside the link grid'):
        scale_adjusted_sandwich(X*10, Z, y, 'binary', beta, gamma, grid[1500:2500], values[1500:2500])
    with pytest.raises(scale_adjusted.ScaleAdjustedError, match='both classes'):
        scale_adjusted_sandwich(X, Z, np.zeros(200), 'binary', beta, gamma, grid, values)
    with pytest.raises(scale_adjusted.ScaleAdjustedError, match='singular'):
        scale_adjusted_sandwich(X, np.column_stack([Z[:, 0], Z[:, 0]]), y, 'binary', beta, gamma, grid, values)
    with pytest.raises(scale_adjusted.ScaleAdjustedError):
        scale_adjusted_sandwich(X, Z, y, 'binary', beta[:3], gamma, grid, values)
    with pytest.raises(ValueError):
        scale_adjusted_sandwich(X, Z, y, 'binary', beta, gamma, grid, values, ci=1.0)
    with pytest.raises(ValueError):
        scale_adjusted_sandwich(X, Z, y, 'binary', beta, gamma, grid, values, adjust='bootstrap')
    Xc, Zc, yc, *_ = plsi_data('cox', n=200)
    with pytest.raises(scale_adjusted.ScaleAdjustedError, match='at least one event'):
        scale_adjusted_sandwich(Xc, Zc, np.column_stack([yc[:, 0], np.zeros(200)]), 'cox', beta, gamma, grid, values)
    with pytest.raises(scale_adjusted.ScaleAdjustedError, match='no intercept'):
        scale_adjusted_sandwich(Xc, Zc, yc, 'cox', beta, gamma, grid, values, intercept=0.)


# ------------------------------------------------------------------ the reference implementation

def reference_cases():
    if not REFERENCE.exists():
        return []
    return json.loads(REFERENCE.read_text())['cases']


@pytest.mark.parametrize('case', reference_cases(), ids=lambda c: c['id'])
def test_matches_the_reference_implementation(case):
    """The scale-adjusted sandwich as scored in the simulations (reproduce/sandwich/link_update.py,
    arms fixed, both, both_full6 and both_full10), on data regenerated here."""
    X, Z, y, beta, gamma = pilot_fit(case['family'], n=case['n'], seed=case['seed'])
    grid, values = pilot_link()
    out = scale_adjusted_sandwich(X, Z, y, case['family'], beta, gamma, grid, values, adjust=case['adjust'],
                                  m=case['m'], intercept=case['intercept'])
    ref = case['reference']
    # The spline steps' information has a scaled condition number of 1e9-1e11 on this smooth
    # link, so a perturbation of 1e-15 in A (another BLAS) moves their SEs by up to ~4e-7.
    rtol = 1e-4 if case['adjust'] == 'spline' else 1e-9
    tol = dict(rtol=rtol, atol=1e-12)
    np.testing.assert_allclose(out['beta_hat'], ref['beta'], **tol)
    np.testing.assert_allclose(out['gamma_hat'], ref['gamma'], **tol)
    np.testing.assert_allclose(out['beta_se'], ref['beta_se'], **tol)
    np.testing.assert_allclose(out['gamma_se'], ref['gamma_se'], **tol)
    np.testing.assert_allclose(out['cov'], ref['cov'], rtol=rtol, atol=rtol*1e-3*np.abs(ref['cov']).max())
    if 'intercept' in ref:
        assert out['intercept_hat'] == pytest.approx(ref['intercept'], rel=rtol, abs=1e-12)
        assert out['intercept_se'] == pytest.approx(ref['intercept_se'], rel=rtol)
    assert out['directions'] == ref['directions']
    assert [d['name'] for d in out['dropped']] == ref['dropped']
    assert out['cond_scaled'] == pytest.approx(ref['cond_scaled'], rel=1e-2)


def test_reference_fixture_covers_every_case():
    cases = reference_cases()
    if not cases:
        pytest.skip('the reference fixture is not present')
    expected = {(family, intercept, adjust, m) for family, intercept in REFERENCE_CASES
                for adjust, m in REFERENCE_ADJUSTMENTS}
    assert {(c['family'], c['intercept'], c['adjust'], c['m']) for c in cases} == expected


# ------------------------------------------------------------------ the estimator

@pytest.mark.parametrize('family,add_intercept', [('continuous', True), ('binary', False), ('cox', False)])
def test_estimator_scores_the_fitted_link(family, add_intercept):
    X, Z, y, *_ = simulate_data(400, outcome=family, g_type='sigmoid', seed=1)
    model = NeuralPLSI(family=family, hidden_units=8, max_iter=200, add_intercept=add_intercept)
    model.fit(X, Z, y, random_state=0)
    fitted_beta, fitted_gamma = model.beta.copy(), model.gamma.copy()
    out = model.inference_sandwich(X, Z, y)
    grid = scale_adjusted.link_grid(np.asarray(X, dtype=np.float64), fitted_beta)
    values = np.asarray(model.g_function(grid), dtype=np.float32).astype(np.float64)
    direct = scale_adjusted_sandwich(X, Z, y, family, fitted_beta, fitted_gamma, grid, values, intercept=model.intercept_val)
    for key in ('beta_hat', 'gamma_hat', 'beta_se', 'gamma_se'):
        np.testing.assert_array_equal(out[key], direct[key])
    np.testing.assert_array_equal(model.beta, fitted_beta)      # the network is not changed
    np.testing.assert_array_equal(model.beta_se, out['beta_se'])
    assert not hasattr(model, 'intercept_se')                   # not identified with the spline terms
    table = model.summary()
    rows = table['Parameter'].str.startswith('beta')
    np.testing.assert_array_equal(table.loc[rows, 'Coefficient'].to_numpy(dtype=float), out['beta_hat'])
    np.testing.assert_array_equal(table.loc[rows, 'CI Lower'].to_numpy(dtype=float), out['beta_lb'])
    scale = model.inference_sandwich(X, Z, y, adjust='scale')
    assert hasattr(model, 'intercept_se') == add_intercept
    np.testing.assert_array_equal(model.gamma_se, scale['gamma_se'])
    model.fit(X, Z, y, random_state=1)                           # a new fit clears the step
    assert not hasattr(model, 'beta_se') and not hasattr(model, '_inference_estimates')


def test_unadjusted_is_the_package_sandwich():
    """adjust='none' is the sandwich at the fit (method 'auto', 'full' or 'frozen'), unchanged."""
    X, Z, y, *_ = simulate_data(300, outcome='binary', g_type='sigmoid', seed=2)
    model = NeuralPLSI(family='binary', hidden_units=8, max_iter=200)
    model.fit(X, Z, y, random_state=0)
    for method in ('auto', 'full', 'frozen'):
        out = model.inference_sandwich(X, Z, y, adjust='none', method=method, n_jobs=1)
        se, _ = model.net.sandwich(np.asarray(X, dtype=np.float32), np.asarray(Z, dtype=np.float32),
                                   np.asarray(y, dtype=np.float32), method='full' if method == 'auto' else method,
                                   n_jobs=1)
        np.testing.assert_array_equal(np.r_[out['beta_se'], out['gamma_se']], se[:len(out['beta_se'])+len(out['gamma_se'])])
        np.testing.assert_array_equal(out['beta_hat'], model.beta)
        assert out['adjust'] == 'none' and out['method'] == ('full' if method == 'auto' else method)
    adjusted = model.inference_sandwich(X, Z, y)
    assert adjusted['adjust'] == 'spline' and adjusted['m'] == 6


def test_method_applies_only_without_adjustment():
    X, Z, y, *_ = simulate_data(200, outcome='continuous', g_type='sigmoid', seed=3)
    model = NeuralPLSI(family='continuous', hidden_units=8, max_iter=100)
    model.fit(X, Z, y, random_state=0)
    for method in ('full', 'frozen'):
        with pytest.raises(ValueError, match="adjust='none'"):
            model.inference_sandwich(X, Z, y, method=method)
        with pytest.raises(ValueError, match="adjust='none'"):
            model.inference_sandwich(X, Z, y, adjust='scale', method=method)
    with pytest.raises(ValueError, match='adjust must be one of'):
        model.inference_sandwich(X, Z, y, adjust='one')
