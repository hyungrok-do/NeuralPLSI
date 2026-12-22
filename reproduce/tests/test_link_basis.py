"""Score version 2: index bases, the arm-comparison diagnostics, the new shapes and
exposures (on synthetic data where possible)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import bernoulli, expon, multivariate_normal, norm, t

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'sandwich'))

import link_basis as lb  # noqa: E402
import link_design as ld  # noqa: E402
import link_update as lu  # noqa: E402
from neuralplsi.simulation import simulate_data  # noqa: E402
from test_link_update import pilot_link, plsi_data  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NEW = ('both_spline4', 'both_spline6', 'both_spline10', 'both_dspline6', 'both_full6', 'both_full10')
FAMILIES = ['continuous', 'binary', 'cox']


# ------------------------------------------------------------------------ bases

@pytest.mark.parametrize('m', [4, 6, 10])
def test_basis_sums_to_one_and_reproduces_cubics(m):
    u = np.r_[np.random.RandomState(m).normal(scale=1.3, size=3000), -4.2, 3.9]
    S = lb.index_basis(u, m)
    assert S.shape == (len(u), m)
    assert np.abs(S.sum(axis=1)-1).max() <= 1e-12
    for power in range(4):
        coef = np.linalg.lstsq(S, u**power, rcond=None)[0]
        assert np.abs(S @ coef-u**power).max() <= 1e-10
    np.testing.assert_allclose(S @ lb.greville(u, m), u, rtol=0, atol=1e-12)
    inner = lb.knots(u, m)[4:-4]
    np.testing.assert_allclose(inner, np.quantile(u, np.arange(1, m-3)/(m-3)))


@pytest.mark.parametrize('family', FAMILIES)
def test_derivative_basis_spans_j_and_exact_redundancies_are_removed(family):
    X, Z, y, beta, gamma = plsi_data(family, n=600, seed=2)
    grid, values = pilot_link()
    pilot = beta+np.array([0.03, -0.02, 0.01, 0.02])
    res = lu.score_from_grid(X, Z, y, family, pilot, gamma, grid, values, arms=('both',)+NEW)
    b = pilot/np.linalg.norm(pilot)
    u = X @ b
    _, r = lu.link_at(u, grid, values)
    for m in (6, 10):
        dS = r[:, None]*lb.index_basis(u, m)
        np.testing.assert_allclose(dS @ lb.greville(u, m), u*r, rtol=0, atol=1e-12*np.abs(u*r).max())
    for arm in NEW:
        out = res['arms'][arm]
        assert out['status'] in ('ok', 'reduced_rank'), (arm, out.get('reason'))
        by_construction = [d['name'] for d in out['dropped_by_construction']]
        m = int(''.join(ch for ch in arm if ch.isdigit()))
        expected = []
        if ('spline' in arm and 'dspline' not in arm) or 'full' in arm:
            expected += [f's{m}_{m}'] if family == 'cox' else []
        if 'dspline' in arm or 'full' in arm:
            expected += [f'ds{m}_{m}']
        assert by_construction == expected, (arm, by_construction)
        if 'full' in arm or 'dspline' in arm:      # exactly one column removed for j
            assert sum(name.startswith('ds') for name in by_construction) == 1
        assert out['requested'][:2] == ['v', 'j']
    if family == 'cox':                             # the removed member: a constant, zero after centring
        S6 = lb.index_basis(u, 6)
        F = np.column_stack([Z, S6.sum(axis=1)])
        A = lu.family_terms('cox', F, np.zeros(len(u)), y)[1]
        # zero to roundoff only (the rows sum to one to roundoff): hence removal by construction
        assert abs(A[-1, -1]) <= 1e-20*np.abs(np.diag(A)[:-1]).max()


@pytest.mark.parametrize('family', FAMILIES)
def test_version_one_arms_are_unchanged_by_the_new_arms(family):
    """Acceptance test 1 on synthetic data: the version-1 arms of a study (with both_shape
    for B, as in version 1) come from the version-1 design whatever else is scored, bit for bit."""
    X, Z, y, beta, gamma = plsi_data(family, n=500, seed=6)
    grid, values = pilot_link()
    pilot = beta+np.array([0.02, 0.01, -0.03, 0.01])
    shape = np.sin(X @ beta)
    v1_arms = ('fixed', 'output', 'input', 'both')
    for extra in ((), ('both_shape',)):
        alone = lu.score_from_grid(X, Z, y, family, pilot, gamma, grid, values, arms=v1_arms+extra, shape=shape)
        together = lu.score_from_grid(X, Z, y, family, pilot, gamma, grid, values, arms=lu.ARMS2+extra, shape=shape)
        for arm in v1_arms+extra:
            for key in ('beta', 'gamma', 'se', 'cov', 'cov_full', 'delta', 'retained'):
                assert alone['arms'][arm][key] == together['arms'][arm][key], (arm, key)
        diff = together['common']['both_reference_max_diff']
        assert diff['estimate'] < 1e-10 and diff['se'] < 1e-10


@pytest.mark.parametrize('family', FAMILIES)
def test_new_arms_are_invariant_to_rotating_the_tangent_basis(family, monkeypatch):
    X, Z, y, beta, gamma = plsi_data(family, n=500, seed=3)
    grid, values = pilot_link()
    pilot = beta+np.array([0.03, -0.02, 0.01, 0.02])
    arms = lu.ARMS2
    base = lu.score_from_grid(X, Z, y, family, pilot, gamma, grid, values, arms=arms)
    R = np.linalg.qr(np.random.RandomState(4).normal(size=(3, 3)))[0]
    original = lu.tangent_basis
    monkeypatch.setattr(lu, 'tangent_basis', lambda bb: original(bb) @ R)
    rotated = lu.score_from_grid(X, Z, y, family, pilot, gamma, grid, values, arms=arms)
    for arm in arms:
        if base['arms'][arm]['status'] == 'failed':
            assert rotated['arms'][arm]['status'] == 'failed'
            continue
        for key in ('beta', 'gamma'):
            # invariant in exact arithmetic; the solves' roundoff differs between BLAS builds (2.5e-8 relative
            # with pip's numpy on macOS), so the tolerance is 1e-7
            np.testing.assert_allclose(rotated['arms'][arm][key], base['arms'][arm][key], rtol=1e-7, atol=1e-11)
        for key in ('cov', 'cov_model'):
            scale = np.abs(base['arms'][arm][key]).max()
            np.testing.assert_allclose(rotated['arms'][arm][key], base['arms'][arm][key], rtol=1e-5, atol=1e-6*scale)
    assert rotated['arms']['auto']['selected'] == base['arms']['auto']['selected']


# ------------------------------------------------------------------ diagnostics

@pytest.mark.parametrize('family', FAMILIES)
def test_variance_inflation_is_nonnegative_and_the_difference_psd(family):
    for seed in range(3):
        X, Z, y, beta, gamma = plsi_data(family, n=500, seed=10+seed)
        grid, values = pilot_link()
        res = lu.score_from_grid(X, Z, y, family, beta+0.02, gamma, grid, values, arms=lu.ARMS2,
                                 contrasts={'sum': np.r_[np.ones(4), 0., 0.]})
        for key, pair in res['common']['diagnostics'].items():
            assert pair['status'] == 'ok', key
            scale = pair['max_eigenvalue_difference']
            assert pair['min_eigenvalue_difference'] >= -1e-9*max(scale, 1e-300), key
            assert min(v for v in pair['vi'].values() if v is not None) >= -1e-9, key
            assert set(pair['vi']) >= {'coord0', 'coord5', 'sum'}


@pytest.mark.parametrize('family', FAMILIES)
def test_variance_inflation_vanishes_for_a_combination_of_the_scales(family):
    X, Z, y, beta, gamma = plsi_data(family, n=500, seed=21)
    grid, values = pilot_link()
    pilot = beta+0.01
    b = pilot/np.linalg.norm(pilot)
    u = X @ b
    v, r = lu.link_at(u, grid, values)
    res = lu.score_from_grid(X, Z, y, family, pilot, gamma, grid, values, arms=('both', 'both_shape'),
                             shape=0.3*v-0.7*u*r)['arms']
    assert [d['name'] for d in res['both_shape']['dropped']] == ['shape']
    pair = lb.compare(res['both'], res['both_shape'], 4, 2)
    assert max(abs(x) for x in pair['vi'].values()) <= 1e-12


def test_block_and_contrast_hausman_agree_in_one_dimension():
    rng = np.random.RandomState(0)
    A = rng.normal(size=(5, 5))
    M_small = A @ A.T+np.eye(5)
    e = rng.normal(size=5)
    e /= np.linalg.norm(e)
    M_big = M_small+0.7*np.outer(e, e)
    delta = rng.normal(size=5)
    block = lb.block_hausman(delta, M_small, M_big)
    assert block['df'] == 1
    small = dict(status='ok', beta=[0.]*3, gamma=[0.]*2, cov_model=M_small.tolist())
    big = dict(status='ok', beta=delta[:3].tolist(), gamma=delta[3:].tolist(), cov_model=M_big.tolist())
    pair = lb.compare(small, big, 3, 2, contrasts={'e': e})
    np.testing.assert_allclose(pair['H_contrast']['e'], block['H'], rtol=1e-10)
    np.testing.assert_allclose(pair['H_contrast']['e'], (e @ delta)**2/0.7, rtol=1e-10)


def test_auto_rule():
    reject = lambda flag: dict(status='ok', H_gamma=dict(reject=flag), H_tangent=dict(reject=flag))
    assert lb.auto_choice({'spline6': reject(False), 'dspline6': reject(False)})[0] == 'both'
    assert lb.auto_choice({'spline6': reject(True), 'dspline6': reject(False)})[0] == 'both_spline6'
    assert lb.auto_choice({'spline6': reject(False), 'dspline6': reject(True)})[0] == 'both_dspline6'
    assert lb.auto_choice({'spline6': reject(True), 'dspline6': reject(True)})[0] == 'both_full6'
    assert lb.auto_choice({'spline6': dict(status='unavailable'), 'dspline6': reject(True)})[0] == 'both_dspline6'


# --------------------------------------------------------------- generator, shapes

def historical_simulate_data(n, outcome='continuous', g_type='sigmoid', censoring_rate=0.3, seed=0, x_dist='normal'):
    """simulate_data before the second round of studies (commit b4365c3), verbatim apart from this docstring."""
    beta = np.array([1, 0.7, -0.5, 0.5, 0.3, -0.1, 0, 0])
    beta = beta / np.linalg.norm(beta)
    gamma = np.array([1, -0.5, 0.5])
    rng = np.random.RandomState(seed)
    g_dict = {
        'linear': lambda x, a=1: a * x,
        'sigmoid': lambda x, a=2: (1 / (1 + np.exp(-a * x)) - 0.5) * 5,
        'threshold': lambda x: 2 * np.tanh(1.5 * np.maximum(x, 0)) + 0.1 * x,
    }
    g_fn = g_dict[g_type]
    p = len(beta)
    Sigma = np.full((p, p), 0.3)
    np.fill_diagonal(Sigma, 1)
    U = multivariate_normal.rvs(mean=np.zeros(p), cov=Sigma, size=n, random_state=rng)
    if U.ndim == 1:
        U = U.reshape(-1, p)
    V = np.clip(norm.cdf(U), 1e-12, 1 - 1e-12)
    if x_dist == 'normal':
        X = U
    elif x_dist == 'uniform':
        X = 5 * V - 2.5
    elif x_dist == 't':
        X = t.ppf(V, df=5)
    else:
        raise ValueError(x_dist)
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    z3 = rng.binomial(1, 0.5, size=n) * 2 - 1
    Z = np.column_stack([z1, z2, z3])
    xb = X @ beta
    gxb = g_fn(xb)
    if outcome == 'continuous':
        y = gxb + Z @ gamma + rng.normal(size=n)
    elif outcome == 'binary':
        prob = 1 / (1 + np.exp(-(gxb + Z @ gamma)))
        y = bernoulli.rvs(prob, random_state=rng)
    else:
        true_lambda = np.exp(gxb + Z @ gamma)
        T = expon.rvs(scale=1 / true_lambda, random_state=rng)
        C = expon.rvs(scale=np.median(1 / true_lambda) / censoring_rate, size=n, random_state=rng)
        y = np.column_stack([np.minimum(T, C), (T <= C).astype(int)])
    return X, Z, y, xb, gxb


@pytest.mark.parametrize('outcome', FAMILIES)
def test_skewed_exposures_leave_the_other_generators_bitwise_unchanged(outcome):
    for seed in range(5):
        for x_dist in ('normal', 'uniform', 't'):
            new = simulate_data(1000, outcome=outcome, seed=seed, x_dist=x_dist)[:5]
            old = historical_simulate_data(1000, outcome=outcome, seed=seed, x_dist=x_dist)
            for a, b in zip(new, old):
                assert np.array_equal(a, b), (seed, x_dist)
        X, Z, y, *_ = simulate_data(1000, outcome=outcome, seed=seed, x_dist='skewed')
        U, Zn, *_ = simulate_data(1000, outcome=outcome, seed=seed, x_dist='normal')
        assert np.array_equal(Z, Zn)                        # the same random stream
        s = 0.5
        assert np.array_equal(X, (np.exp(s*U)-np.exp(s**2/2))/np.sqrt((np.exp(s**2)-1)*np.exp(s**2)))


def shape_moments(design):
    """E h(W) and E h(W)^2, W ~ N(0, 1): Gauss-Hermite for the smooth shapes; for the kink
    and the jump, Gauss-Legendre panels split at the break point (a Gauss-Hermite rule
    across a kink or a jump does not reach 1e-10)."""
    h = ld.shape_function(design)
    if design in ('linear_dep', 'even_dep'):
        x, w = np.polynomial.hermite_e.hermegauss(60)
        w = w/w.sum()
        return float(w @ h(x)), float(w @ h(x)**2)
    cut = {'kink_dep': 0.0, 'step_dep': 1.0}[design]
    x, w = np.polynomial.legendre.leggauss(200)
    m1 = m2 = 0.
    for lo, hi in ((cut-14, cut), (cut, cut+14)):
        nodes = (x+1)/2*(hi-lo)+lo
        weights = w/2*(hi-lo)*norm.pdf(nodes)
        values = h(nodes+(1e-300 if lo == cut else -1e-300))
        m1 += weights @ values
        m2 += weights @ values**2
    return float(m1), float(m2)


@pytest.mark.parametrize('design', ld.DESIGNS[1:])
def test_shapes_have_mean_zero_and_unit_variance_and_keep_z_gamma(design):
    mean, second = shape_moments(design)
    assert abs(mean) <= 1e-10 and abs(second-1) <= 1e-10, (mean, second)
    rng = np.random.RandomState(0)
    Z = np.column_stack([rng.normal(size=500), rng.normal(size=500), rng.choice([-1., 1.], size=500)])
    Zs = ld.stress_covariates(Z, rng.normal(scale=ld.INDEX_SD, size=500), design, 0.6)
    np.testing.assert_allclose(Zs @ ld.GAMMA0, Z @ ld.GAMMA0, rtol=0, atol=1e-12)


def test_cell_ids_and_pilot_keys_of_earlier_runs_are_unchanged():
    cell = ld.cell_dict('A', 0)
    assert cell['cell_id'] == 'n2000_w512_binary_sigmoid_independent'
    assert ld.key_fields(cell) == {k: cell[k] for k in ld.CELL_FIELDS}
    other = dict(cell, x_dist='skewed')
    assert ld.cell_id(other).endswith('_skewed') and ld.key_fields(other)['x_dist'] == 'skewed'
    assert ld.cell_id(dict(cell, x_dist='normal')) == cell['cell_id']


# ------------------------------------------------------------------ truth fixtures

FIXTURE = ROOT/'results'/'sandwich'/'link_update'/'population_v2'/'slope_fixtures.json'


def test_truth_slopes_of_the_spline_arms():
    """Acceptance test 3 (seed 0, n = 100,000, binary, sigmoid): even_dep is inside every
    cubic spline span, kink_dep is not. The kink values are recorded by
    link_population_mc.py in the container; they are compared here only in that
    environment (the generator's X depends on the LAPACK build)."""
    arms = ['both', 'both_spline4', 'both_spline6', 'both_spline10']
    slopes = {}
    for design in ('even_dep', 'kink_dep'):
        cell = dict(n=100_000, outcome='binary', link='sigmoid', design=design)
        X, Z, y, _ = ld.make_data(cell, 0, 0.6)
        slopes[design] = ld.perpendicular_slope(X, Z, y, 'binary', 'sigmoid', design, arms)
    for arm in arms[1:]:
        assert abs(slopes['even_dep'][arm]) < 1e-10, (arm, slopes['even_dep'][arm])
        assert abs(slopes['kink_dep'][arm]) > 1e-6, (arm, slopes['kink_dep'][arm])
    assert abs(slopes['even_dep']['both']) > 1e-3
    if os.environ.get('LINK_REFERENCE_ENV') and FIXTURE.exists():
        stored = json.loads(FIXTURE.read_text())['kink_dep']
        for arm in arms[1:]:
            np.testing.assert_allclose(slopes['kink_dep'][arm], stored[arm], rtol=1e-10)


def test_intercept_joins_the_base_design():
    """intercept=c puts the constant column after Z and the intercept after
    gamma; the result equals scoring with that column added to Z by hand, and the last S_m member
    is removed by construction (sum_k S_k = 1 is the intercept column)."""
    rng = np.random.default_rng(3)
    n, p = 1500, 4
    X = rng.normal(size=(n, p))
    Z = rng.normal(size=(n, 2))
    b = np.array([0.6, 0.5, -0.4, 0.48])
    b /= np.linalg.norm(b)
    y = np.tanh(X @ b)+Z @ np.array([0.5, -0.3])+0.4+rng.normal(scale=0.5, size=n)
    grid = np.linspace(-8, 8, 4001)
    values = np.tanh(grid)
    gamma = np.array([0.45, -0.25])
    arms = ['fixed', 'both', 'both_spline6', 'both_full6']
    res = lu.score_from_grid(X, Z, y, 'continuous', b, gamma, grid, values, arms=arms, intercept=0.35)
    hand = lu.score_from_grid(X, np.column_stack([Z, np.ones(n)]), y, 'continuous', b, np.r_[gamma, 0.35], grid,
                              values, arms=['fixed', 'both'])
    for arm in ('fixed', 'both'):
        assert len(res['arms'][arm]['gamma']) == 3
        np.testing.assert_allclose(res['arms'][arm]['gamma'], hand['arms'][arm]['gamma'], rtol=0, atol=1e-12)
        np.testing.assert_allclose(res['arms'][arm]['se'], hand['arms'][arm]['se'], rtol=0, atol=1e-12)
    constructed = [c['name'] for c in res['arms']['both_spline6']['dropped_by_construction']]
    assert constructed == ['s6_6'] and not res['arms']['both_spline6']['dropped']
    assert res['arms']['both_full6']['status'] == 'ok' and res['common']['intercept'] is True
    with pytest.raises(lu.ScoreError):
        lu.score_from_grid(X, Z, np.column_stack([np.abs(y)+1, np.ones(n)]), 'cox', b, gamma, grid, values,
                           arms=['fixed'], intercept=0.1)
