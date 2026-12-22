"""Deterministic checks of the scoring step.

Synthetic data only, except where a test says otherwise: the historical
generator draws X through an SVD of an equicorrelated covariance, whose repeated
eigenvalue makes X depend on the LAPACK build, so seed-specific reference
values are checked only in the reference environment.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'sandwich'))

import link_design as ld  # noqa: E402
import link_update as lu  # noqa: E402

REF = os.environ.get('NEURALPLSI_INFERENCE_REF')


def plsi_data(family, n=400, seed=0, link=lambda u: 2.5*np.tanh(u), ties=False):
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
    grid = np.linspace(-10, 10, 4001)
    return grid, scale*2.5*np.tanh(grid)+shift+0.02*grid


def cox_loglik(F, eta, y, theta, weights=None):
    """Breslow log partial likelihood by a direct loop (optionally case-weighted)."""
    time, event = y[:, 0], y[:, 1]
    w = np.ones(len(time)) if weights is None else weights
    lin = eta+F @ theta
    total = 0.
    for i in np.flatnonzero(event):
        risk = time >= time[i]
        total += w[i]*(lin[i]-np.log(np.sum(w[risk]*np.exp(lin[risk]))))
    return total


def cox_score_weighted(F, eta, y, weights):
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


@pytest.mark.parametrize('family', ['continuous', 'binary', 'cox'])
def test_score_and_information_match_derivatives(family):
    X, Z, y, beta, gamma = plsi_data(family, n=60, ties=True)
    rng = np.random.RandomState(1)
    F = np.column_stack([Z, rng.normal(size=(60, 3))])
    eta = 0.3*rng.normal(size=60)
    S, A, C, info = lu.family_terms(family, F, eta, y)
    loglik = lambda t: LOGLIK[family](F, eta, y, t)
    np.testing.assert_allclose(S, finite_gradient(loglik, F.shape[1]), rtol=1e-6, atol=1e-7)
    hessian = np.array([finite_gradient(lambda t, i=i: finite_gradient(lambda s: loglik(s+t), 5, 1e-4)[i], 5, 1e-4)
                        for i in range(5)])
    np.testing.assert_allclose(-hessian, A, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(A, A.T, atol=1e-12)
    assert np.linalg.eigvalsh(C).min() > -1e-10


def test_cox_residuals_ties_and_case_weights():
    X, Z, y, beta, gamma = plsi_data('cox', n=50, ties=True)
    assert len(np.unique(y[:, 0])) < 50 and np.any(np.bincount(np.unique(y[:, 0], return_inverse=True)[1]
                                                               [y[:, 1] == 1]) > 1)  # simultaneous events
    rng = np.random.RandomState(2)
    F = np.column_stack([Z, rng.normal(size=(50, 2))])
    eta = 0.5*rng.normal(size=50)
    S, A, C, info = lu.cox_terms(F, eta, y, residuals=True)
    q = info['q']
    np.testing.assert_allclose(q.sum(axis=0), S, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(q.T @ q, C, rtol=1e-12)
    np.testing.assert_allclose(cox_score_weighted(F, eta, y, np.ones(50)), S, rtol=1e-10, atol=1e-10)
    # q_i is the derivative of the score in subject i's case weight (event count and risk sets)
    for i in (0, 7, 23, 49):
        h = 1e-6
        up, down = np.ones(50), np.ones(50)
        up[i] += h
        down[i] -= h
        derivative = (cox_score_weighted(F, eta, y, up)-cox_score_weighted(F, eta, y, down))/(2*h)
        np.testing.assert_allclose(derivative, q[i], rtol=1e-5, atol=1e-7)


def test_cox_constant_shift_invariance():
    X, Z, y, *_ = plsi_data('cox', n=200, ties=True)
    F = np.column_stack([Z, X[:, :2]])
    eta = np.sin(X[:, 0])
    a, b = lu.cox_terms(F, eta, y), lu.cox_terms(F, eta+3.7, y)
    for left, right in zip(a[:3], b[:3]):
        np.testing.assert_allclose(left, right, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize('family', ['continuous', 'binary', 'cox'])
def test_block_identity_and_solve(family):
    X, Z, y, beta, gamma = plsi_data(family, n=500)
    grid, values = pilot_link()
    res = lu.score_from_grid(X, Z, y, family, beta+0.02, gamma-0.05, grid, values, arms=('fixed', 'output'))
    out = res['arms']['output']
    assert out['status'] == 'ok' and out['solve_residual'] < 1e-10
    # rebuild the common design and check the closed-form output step
    b = (beta+0.02)/np.linalg.norm(beta+0.02)
    T = lu.tangent_basis(b)
    u = X @ b
    v, r = lu.link_at(u, grid, values)
    D = np.column_stack([Z, r[:, None]*(X @ T)])
    F = np.column_stack([D, v])
    S, A, C, _ = lu.family_terms(family, F, v+Z @ (gamma-0.05), y)
    k = D.shape[1]
    K = A[:k, :k]
    l = np.linalg.solve(K, A[:k, k])
    d_out = (S[k]-l @ S[:k])/(A[k, k]-A[:k, k] @ l)
    d_rest = np.linalg.solve(K, S[:k])-l*d_out
    np.testing.assert_allclose(out['delta'][-1], d_out, rtol=1e-8)
    np.testing.assert_allclose(out['delta'][:-1], d_rest, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(out['alpha'], 1+d_out, rtol=1e-12)
    np.testing.assert_allclose(res['arms']['fixed']['delta'], np.linalg.solve(K, S[:k]), rtol=1e-8, atol=1e-12)
    if family == 'binary':   # the likelihood-metric form of the identity
        p = 1/(1+np.exp(-(v+Z @ (gamma-0.05))))
        W = p*(1-p)
        v_perp = v-D @ np.linalg.solve((D*W[:, None]).T @ D, (D*W[:, None]).T @ v)
        np.testing.assert_allclose(d_out, v_perp @ (y-p)/(v_perp @ (W*v_perp)), rtol=1e-8)
    if family == 'continuous':   # least squares: one step is the exact fit with the link fixed up to scale
        eta = v+Z @ (gamma-0.05)
        np.testing.assert_allclose(out['delta'], np.linalg.lstsq(F, y-eta, rcond=None)[0], rtol=1e-8, atol=1e-12)
        e = y-eta-F @ np.array(out['delta'])
        G = F*(y-eta)[:, None]
        G -= G.mean(axis=0)
        Ainv = np.linalg.inv(F.T @ F)
        np.testing.assert_allclose(out['cov_full'], Ainv @ G.T @ G @ Ainv, rtol=1e-8)
        assert np.abs(F.T @ e).max() < 1e-8*np.abs(F.T @ (y-eta)).max()


@pytest.mark.parametrize('family', ['continuous', 'binary', 'cox'])
def test_geometry_rotation_invariance_and_jacobian(family, monkeypatch):
    X, Z, y, beta, gamma = plsi_data(family, n=500, seed=3)
    grid, values = pilot_link()
    pilot = beta+np.array([0.03, -0.02, 0.01, 0.02])
    base = lu.score_from_grid(X, Z, y, family, pilot, gamma, grid, values, arms=('both',))['arms']['both']
    b = pilot/np.linalg.norm(pilot)
    T = lu.tangent_basis(b)
    np.testing.assert_allclose(T.T @ b, 0, atol=1e-14)
    np.testing.assert_allclose(T.T @ T, np.eye(3), atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(base['beta']), 1, rtol=1e-14)
    R = np.linalg.qr(np.random.RandomState(4).normal(size=(3, 3)))[0]
    original = lu.tangent_basis
    monkeypatch.setattr(lu, 'tangent_basis', lambda bb: original(bb) @ R)
    rotated = lu.score_from_grid(X, Z, y, family, pilot, gamma, grid, values, arms=('both',))['arms']['both']
    np.testing.assert_allclose(rotated['beta'], base['beta'], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(rotated['gamma'], base['gamma'], rtol=1e-9)
    np.testing.assert_allclose(rotated['cov'], base['cov'], rtol=1e-7, atol=1e-14)
    monkeypatch.setattr(lu, 'tangent_basis', original)
    cov = np.array(base['cov'])
    np.testing.assert_allclose(cov, cov.T, atol=1e-16)
    assert np.linalg.eigvalsh(cov).min() > -1e-14*np.abs(cov).max()
    np.testing.assert_allclose(cov[:4, :4] @ np.array(base['beta']), 0, atol=1e-12*np.abs(cov).max())
    # J against finite differences of the retraction d -> (b + T d)/|b + T d|, gamma rows the identity
    q = len(gamma)
    d = np.array(base['delta'][q:q+3])
    retract = lambda dd: (b+T @ dd)/np.linalg.norm(b+T @ dd)
    numeric = np.column_stack([(retract(d+1e-7*e)-retract(d-1e-7*e))/2e-7 for e in np.eye(3)])
    a = b+T @ d
    analytic = (np.eye(4)-np.outer(retract(d), retract(d))) @ T/np.linalg.norm(a)
    np.testing.assert_allclose(numeric, analytic, rtol=1e-6, atol=1e-9)
    V = np.array(base['cov_full'])
    J = np.zeros((4+q, V.shape[0]))
    J[:4, q:q+3] = analytic
    J[4:, :q] = np.eye(q)
    np.testing.assert_allclose(J @ V @ J.T, cov, rtol=1e-8, atol=1e-16)   # including the beta-gamma cross terms


def test_linear_link_drops_the_duplicate_scale_column():
    X, Z, y, beta, gamma = plsi_data('binary', n=500, link=lambda u: u)
    grid = np.linspace(-10, 10, 4001)
    res = lu.score_from_grid(X, Z, y, 'binary', beta, gamma, grid, grid.copy(), arms=('output', 'both'))['arms']
    assert res['both']['status'] == 'reduced_rank'
    assert [d['name'] for d in res['both']['dropped']] == ['j']
    assert res['both']['retained'] == ['v']
    for key in ('beta', 'gamma', 'cov', 'delta'):
        np.testing.assert_allclose(res['both'][key], res['output'][key], rtol=1e-12, atol=1e-15)


def test_cox_constant_direction_has_zero_information():
    X, Z, y, beta, gamma = plsi_data('cox', n=300)
    grid, values = pilot_link()
    res = lu.score_from_grid(X, Z, y, 'cox', beta, gamma, grid, values, arms=('fixed', 'both_shape'),
                             shape=np.full(300, 2.5))['arms']
    dropped = {d['name']: d['reason'] for d in res['both_shape']['dropped']}
    assert dropped.get('shape') in ('zero column', 'redundant')


def test_invalid_inputs_are_rejected_or_recorded():
    X, Z, y, beta, gamma = plsi_data('binary', n=200)
    grid, values = pilot_link()
    with pytest.raises(lu.ScoreError):
        lu.score_from_grid(X, Z, y, 'binary', beta, gamma, grid[::-1], values, arms=('fixed',))
    with pytest.raises(lu.ScoreError):
        lu.score_from_grid(X*10, Z, y, 'binary', beta, gamma, grid[1500:2500], values[1500:2500], arms=('fixed',))
    with pytest.raises(lu.ScoreError):
        lu.score_from_grid(X, Z, np.zeros(200), 'binary', beta, gamma, grid, values, arms=('fixed',))
    Xc, Zc, yc, *_ = plsi_data('cox', n=200)
    with pytest.raises(lu.ScoreError):
        lu.score_from_grid(Xc, Zc, np.column_stack([yc[:, 0], np.zeros(200)]), 'cox', beta, gamma, grid, values,
                           arms=('fixed',))
    singular = lu.score_from_grid(X, np.column_stack([Z[:, 0], Z[:, 0]]), y, 'binary', beta, np.zeros(2), grid,
                                  values, arms=('fixed', 'output'))['arms']
    for arm in singular.values():
        assert arm['status'] == 'failed' and 'not positive definite' in arm['reason']


@pytest.mark.parametrize('family,link', [('binary', 'sigmoid'), ('cox', 'sigmoid'), ('binary', 'threshold')])
def test_output_arm_removes_first_order_shift_from_a_scaled_link(family, link):
    """Acceptance test 5: an error proportional to g0 leaves the true-design output arm unmoved."""
    cell = dict(n=3000, width=32, outcome=family, link=link, design='independent')
    X, Z, y, u0 = ld.make_data(cell, 0, 0.6)
    terms, scale = ld.decompose(X, Z, y, family, link, 'independent', 1.07*ld.g0(link, X @ ld.BETA0),
                                ['fixed', 'output', 'both'])
    assert np.abs(terms['fixed']['L']).max() > 1e-4
    np.testing.assert_allclose(terms['output']['L'], 0, atol=1e-12)
    np.testing.assert_allclose(terms['both']['L'], 0, atol=1e-12)
    np.testing.assert_allclose(scale['scale_sq']/scale['h_sq'], 1, rtol=1e-12)


def test_population_slope_matches_the_note():
    res = ld.population_perpendicular_slope()
    assert abs(res['E_omega']-0.14220330) < 2e-7
    assert abs(res['E_omega_h2']-0.10869352) < 2e-7
    assert abs(res['slope']-(-0.501124)) < 1e-6


def test_stress_design_identity_and_matching_direction():
    cell = dict(n=20000, width=32, outcome='binary', link='sigmoid', design='even_dep')
    X, Zs, y, u0 = ld.make_data(cell, 0, 0.6)
    _, Z, y0, _ = ld.make_data(dict(cell, design='independent'), 0, 0.6)
    np.testing.assert_allclose(Zs @ ld.GAMMA0, Z @ ld.GAMMA0, atol=1e-12)
    assert np.array_equal(y, y0)
    np.testing.assert_allclose(ld.stress_covariates(Z, u0, 'even_dep', 0.0), Z, atol=1e-14)
    slopes = ld.perpendicular_slope(X, Zs, y, 'binary', 'sigmoid', 'even_dep', ['fixed', 'output', 'both', 'both_shape'])
    assert abs(slopes['both_shape']) < 1e-10
    for arm in ('fixed', 'output', 'both'):
        assert abs(slopes[arm]-(-0.501124)) < 0.03


@pytest.mark.skipif(os.environ.get('LINK_REFERENCE_ENV') != '1',
                    reason='seed-0 data depend on the LAPACK build; set LINK_REFERENCE_ENV=1 in the reference environment')
def test_stress_fixture_reference_values():
    cell = dict(n=100000, width=32, outcome='binary', link='sigmoid', design='even_dep')
    X, Z, y, u0 = ld.make_data(cell, 0, 0.6)
    slopes = ld.perpendicular_slope(X, Z, y, 'binary', 'sigmoid', 'even_dep', ['fixed', 'output', 'both', 'both_shape'])
    np.testing.assert_allclose([slopes['fixed'], slopes['output'], slopes['both']], [-0.503600, -0.503584, -0.503578],
                               atol=2e-6)
    assert abs(slopes['both_shape']) < 1e-10


@pytest.mark.skipif(REF is None, reason='needs the unpacked reference archive (NEURALPLSI_INFERENCE_REF)')
def test_single_seed_reference_fixtures():
    for outcome, expected in (('binary', (1.00023317229, 0.00974051998, -0.00324807646)),
                              ('cox', (1.00495688874, 0.00477537700, -0.00328681932))):
        cache = np.load(Path(REF)/'cache'/f'{outcome}_100000_32_0_0.001.npz')
        cell = dict(n=100000, width=32, outcome=outcome, link='sigmoid', design='independent')
        X, Z, y, _ = ld.make_data(cell, 0, 0.6)
        out = lu.score_from_grid(X, Z, y, outcome, cache['b'], cache['yhat'], cache['grid'], cache['g'],
                                 arms=('output',))['arms']['output']
        np.testing.assert_allclose([out['gamma'][0], out['se'][8], out['direction_coef']['v']], expected, rtol=1e-7)


def test_population_rank_and_trace_fractions_match_the_note():
    """In the independent design K_B has rank two for binary and Cox,
    its second eigenvalue vanishes like b3^6, the output scale removes 99.9364%
    (binary) and 99.9637% (Cox) of trace(K_B) for the sigmoid link, and a
    constant-variance continuous outcome has no overlap at all."""
    import link_population as lp
    coarse = dict(u_per_panel=200, p_count=40, t_points=800)
    for outcome, note in (('binary', 0.999364), ('cox', 0.999637)):
        pop = lp.Population(outcome, 'sigmoid', **coarse)
        KB, Kout = pop.K('fixed'), pop.K('output')
        eig = np.linalg.eigvalsh(KB)
        assert eig[0] > 1e-9*eig[1] > 0
        assert abs(1-np.trace(Kout)/np.trace(KB)-note) < 5e-7
        for arm in ('output', 'input', 'both'):
            assert np.linalg.eigvalsh(KB-pop.K(arm)).min() > -1e-12      # L grows, K shrinks
        small = [np.linalg.eigvalsh(lp.Population(outcome, 'sigmoid', b3=b, **coarse).K('fixed'))[0]
                 for b in (0.125, 0.0625)]
        assert abs(np.log(small[0]/small[1])/np.log(2)-6) < 0.1
    flat = lp.Population('continuous', 'sigmoid', **coarse).K('fixed')
    assert np.abs(flat).max() < 1e-14
