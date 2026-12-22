"""One scoring step after a fit with a frozen neural link: estimation only.

Given a frozen pilot (the fitted index weights beta, the linear coefficients
gamma and the fitted link on a grid) and the rows it was fitted on, take one
scoring step in gamma, the tangent coordinates of beta and, depending on the
arm, extra link directions, and return the updated estimates, the sandwich
covariance of (beta, gamma) and diagnostics:

    fixed       no extra direction (the link fixed)
    output      v = g(u), the link's output scale
    input       j = u g'(u), the link's input scale
    both        v and j
    both_shape  v, j and a supplied shape column (a design-informed control)
    cubic       v, v**2, v**3 (reference replay diagnostic)
    both_index  v, j and the index u itself (score version link_update/3; a test arm for
                covariates related to the exposures, not the package default)

and, from score version link_update/2, with S_m the cubic
B-spline basis of link_basis.index_basis on the pilot index and r = g'(u):

    both_spline4/6/10   v, j, S_m
    both_dspline6       v, j, r S_6
    both_full6/10       v, j, S_m, r S_m
    auto                one of both, both_spline6, both_dspline6, both_full6, chosen per
                        dataset by the Hausman rule of link_basis.auto_choice

Two exact redundancies are removed by construction rather than by the rank
policy, whose 1e-12 tolerance is below the roundoff of these columns at large n:
the last member of r S_m (j = sum_k greville_k r S_k exactly, and every arm with
r S_m has j) and, for Cox outcomes, the last member of S_m (sum_k S_k = 1, a
constant, which has zero information after the risk-set centring).

The arms of score version 1 (fixed, output, input, both, both_shape, cubic) are
scored from exactly the version-1 design, so they reproduce stored results; the
new arms, and the reference 'both' of the diagnostics, from the extended design.

With F an arm's design (gamma, the p-1 tangent coordinates d, then the extra
directions), s the score of the summed log-likelihood in the linear predictor
and W its negative derivative (continuous outcomes: least squares, s = y - f and
W = 1, so V does not depend on the error variance),

    S = F's,  A = F'WF,  C = sum_i q_i q_i',  Delta = A^-1 S,  V = A^-1 C A^-1,

all at the unchanged pilot predictor f = g(u) + Z gamma. This module receives no
true parameter, simulation seed or other dataset: truth-based diagnostics are
in link_design.py.
"""
import copy
import re
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit

import link_basis

SCORE_VERSION = 'link_update/3'
Z_CRIT = 1.959964
EXTRAS = {
    'fixed': (),
    'output': ('v',),
    'input': ('j',),
    'both': ('v', 'j'),
    'both_shape': ('v', 'j', 'shape'),
    'cubic': ('v', 'v2', 'v3'),
    'both_index': ('v', 'j', 'index'),
    'both_spline4': ('v', 'j', 'S4'),
    'both_spline6': ('v', 'j', 'S6'),
    'both_spline10': ('v', 'j', 'S10'),
    'both_dspline6': ('v', 'j', 'dS6'),
    'both_full6': ('v', 'j', 'S6', 'dS6'),
    'both_full10': ('v', 'j', 'S10', 'dS10'),
}
COLUMN_ORDER = ('v', 'j', 'shape', 'v2', 'v3', 'index')   # the version-1 design
LEGACY_ARMS = ('fixed', 'output', 'input', 'both', 'both_shape', 'cubic', 'both_index')
AUTO_ARMS = ('both', 'both_spline6', 'both_dspline6', 'both_full6')
ARMS2 = ('fixed', 'output', 'input', 'both', 'both_spline4', 'both_spline6', 'both_spline10',
         'both_dspline6', 'both_full6', 'both_full10', 'auto')
BASIS = dict(kind='cubic B-spline', sizes=[4, 6, 10], interior_knots='empirical quantiles k/(m-3) of the index',
             boundary='min and max of the index, four times each',
             construction='last r S_m member always and, for Cox, last S_m member left out (exact redundancies)')
_BLOCK = re.compile(r'^(dS|S)(\d+)$')
EXTENDED_ORDER = [f'{kind}{m}_{k}' for kind, m in (('s', 4), ('s', 6), ('s', 10), ('ds', 6), ('ds', 10))
                  for k in range(1, m+1)]
# Numerical defaults, fixed before any result.
RANK_POLICY = dict(redundant_relative_information=1e-12, condition_limit=1e12, large_step_se=3.0)


class ScoreError(ValueError):
    """The inputs cannot be scored at all (bad rows, grid or response)."""


def tangent_basis(b):
    """Orthonormal columns spanning the complement of the unit vector b (p x (p-1))."""
    b = np.asarray(b, dtype=np.float64)
    return np.linalg.svd(b[None, :], full_matrices=True)[2][1:].T


def check_rows(X, Z, y, family):
    X = np.asarray(X, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if X.ndim != 2 or Z.ndim != 2 or len(X) != len(Z) or len(y) != len(X):
        raise ScoreError('X, Z and y must have matching row counts')
    if not (np.isfinite(X).all() and np.isfinite(Z).all() and np.isfinite(y).all()):
        raise ScoreError('X, Z and y must be finite')
    if family == 'continuous':
        if y.ndim != 1:
            raise ScoreError('continuous outcomes are a vector')
    elif family == 'binary':
        if y.ndim != 1 or not np.isin(y, (0., 1.)).all():
            raise ScoreError('binary outcomes must be coded 0/1')
        if y.min() == y.max():
            raise ScoreError('binary outcomes need both classes')
    elif family == 'cox':
        if y.ndim != 2 or y.shape[1] != 2:
            raise ScoreError('Cox outcomes are (time, event) rows')
        if not np.isin(y[:, 1], (0., 1.)).all():
            raise ScoreError('Cox events must be coded 0/1')
        if not (y[:, 1] == 1).any():
            raise ScoreError('Cox outcomes need at least one event')
    else:
        raise ScoreError(f'unsupported family {family!r}')
    return X, Z, y


def expand(arm, family, intercept=False):
    """The declared extra columns of an arm, in order, and those removed by construction:
    ([name, ...], [dict(name, reason), ...]). S<m> expands to s<m>_1..s<m>_m and dS<m> to
    ds<m>_1..ds<m>_m. With an intercept in the base design the last
    S_m member is removed as for Cox: sum_k S_k = 1 is the intercept column itself."""
    names, constructed = [], []
    for entry in EXTRAS[arm]:
        match = _BLOCK.match(entry)
        if match is None:
            names.append(entry)
            continue
        kind, m = match.group(1), int(match.group(2))
        block = [f'{kind.lower()}{m}_{k}' for k in range(1, m+1)]
        if kind == 'dS':
            if 'j' not in EXTRAS[arm]:
                raise ScoreError(f'{arm}: r S_m needs the input scale j to remove its redundant member')
            constructed.append(dict(name=block[-1], reason='redundant by construction (j = sum_k greville_k r S_k)'))
            block = block[:-1]
        elif family == 'cox':
            constructed.append(dict(name=block[-1], reason='zero column by construction (sum_k S_k = 1, '
                                                           'a constant: zero after the risk-set centring)'))
            block = block[:-1]
        elif intercept:
            constructed.append(dict(name=block[-1], reason='redundant by construction (sum_k S_k = 1, '
                                                           'the intercept column of the base design)'))
            block = block[:-1]
        names += block
    return names, constructed


def basis_columns(names, u, r):
    """The S_m and r S_m columns named in names (s<m>_<k>, ds<m>_<k>) at the index u."""
    out, bases = {}, {}
    for name in names:
        match = re.match(r'^(ds|s)(\d+)_(\d+)$', name)
        if match is None:
            continue
        kind, m, k = match.group(1), int(match.group(2)), int(match.group(3))
        if m not in bases:
            bases[m] = link_basis.index_basis(u, m)
        out[name] = bases[m][:, k-1]*(r if kind == 'ds' else 1.)
    return out


def link_at(u, grid, values):
    """Fitted link and its slope at u, by linear interpolation of the values and
    of np.gradient(values, grid). Evaluation outside the grid is rejected."""
    grid = np.asarray(grid, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if grid.ndim != 1 or grid.shape != values.shape or len(grid) < 3:
        raise ScoreError('the link grid and its values must be matching vectors of length >= 3')
    if not (np.isfinite(grid).all() and np.isfinite(values).all()):
        raise ScoreError('the link grid and its values must be finite')
    if not (np.diff(grid) > 0).all():
        raise ScoreError('the link grid must be strictly increasing')
    if u.min() < grid[0] or u.max() > grid[-1]:
        raise ScoreError(f'index values [{u.min():.4g}, {u.max():.4g}] fall outside the link grid '
                         f'[{grid[0]:.4g}, {grid[-1]:.4g}]')
    slope = np.gradient(values, grid)
    return np.interp(u, grid, values), np.interp(u, grid, slope)


def continuous_terms(F, eta, y):
    """Least-squares score, information and centred subject contributions.
    A is F'F without the error variance, which cancels in A^-1 C A^-1 (A^-1
    alone is not a covariance here)."""
    e = y-eta
    S = F.T @ e
    A = F.T @ F
    G = F*e[:, None]
    G -= G.mean(axis=0)
    return S, A, G.T @ G, {}


def binary_terms(F, eta, y):
    """Logistic score, information and centred subject contributions."""
    p = expit(eta)
    e = y-p
    S = F.T @ e
    A = (F*(p*(1-p))[:, None]).T @ F
    G = F*e[:, None]
    G -= G.mean(axis=0)
    return S, A, G.T @ G, {}


def cox_terms(F, eta, y, residuals=False):
    """Breslow partial-likelihood score, information and Lin-Wei score residuals.

    Rows are processed together by decreasing time; the risk set at a distinct
    time t is every row with time >= t (ties included). Columns are centred
    first, which leaves every quantity unchanged and keeps the information's
    two terms from cancelling. Memory is O(nk + k^2).
    """
    time_, event = y[:, 0], y[:, 1]
    n, k = F.shape
    order = np.argsort(-time_, kind='stable')
    t, d = time_[order], event[order]
    Fs = F[order]-F.mean(axis=0)
    r = np.exp(eta[order]-eta.max())
    start = np.r_[True, t[1:] != t[:-1]]
    group = np.cumsum(start)-1
    ends = np.r_[np.flatnonzero(start)[1:], n]-1
    S0 = np.cumsum(r)[ends]
    S1 = np.cumsum(r[:, None]*Fs, axis=0)[ends]
    dg = np.bincount(group, weights=d, minlength=len(ends))
    events = dg > 0
    if not (np.isfinite(S0).all() and (S0[events] > 0).all()):
        raise ScoreError('zero or non-finite risk-set denominator')
    mu = S1/S0[:, None]
    S = Fs.T @ d-dg @ mu
    c = np.where(events, dg/S0, 0.)
    cc = np.cumsum(c[::-1])[::-1]                         # sum over event times t <= o_i
    cm = np.cumsum((c[:, None]*mu)[::-1], axis=0)[::-1]
    a = r*cc[group]
    A = (Fs*a[:, None]).T @ Fs-(mu*dg[:, None]).T @ mu
    q = d[:, None]*(Fs-mu[group])-r[:, None]*(Fs*cc[group][:, None]-cm[group])
    C = q.T @ q
    info = dict(residual_sum_error=float(np.linalg.norm(q.sum(axis=0)-S)/max(np.linalg.norm(S), 1e-300)))
    if residuals:
        restore = np.empty(n, dtype=int)
        restore[order] = np.arange(n)
        info['q'] = q[restore]
    return S, A, C, info


def family_terms(family, F, eta, y, residuals=False):
    if family == 'continuous':
        return continuous_terms(F, eta, y)
    if family == 'binary':
        return binary_terms(F, eta, y)
    if family == 'cox':
        return cox_terms(F, eta, y, residuals=residuals)
    raise ScoreError(f'unsupported family {family!r}')


def _scaled(M):
    """Unit-diagonal scaling of a symmetric matrix: (s, s M s, its eigenvalues), or None."""
    diag = np.diag(M)
    if not (diag > 0).all():
        return None
    s = 1/np.sqrt(diag)
    Ms = M*s[:, None]*s[None, :]
    return s, Ms, np.linalg.eigvalsh((Ms+Ms.T)/2)


def select_columns(A, base, extras, policy=RANK_POLICY):
    """Apply the rank policy: test the base information, then add each extra
    direction in declared order if its residual information (after projecting
    off the retained columns, in the likelihood metric) is not negligible.

    Returns (keep, dropped, residual_information, failure or None)."""
    tol = policy['redundant_relative_information']
    base = list(base)
    checked = _scaled(A[np.ix_(base, base)])
    if checked is None or checked[2].min() <= checked[2].max()/policy['condition_limit']:
        return base, [], {}, 'base information is not positive definite (singular or ill-conditioned)'
    keep, dropped, residual = list(base), [], {}
    for name, column in extras:
        a = A[column, column]
        if not np.isfinite(a) or a < 0:
            return keep, dropped, residual, f'indefinite information in direction {name}'
        if a == 0:
            dropped.append(dict(name=name, reason='zero column'))
            residual[name] = 0.
            continue
        cross = A[keep, column]
        rel = float((a-cross @ np.linalg.solve(A[np.ix_(keep, keep)], cross))/a)
        residual[name] = rel
        if rel <= tol:
            dropped.append(dict(name=name, reason='redundant', relative_information=rel))
            continue
        keep.append(column)
    return keep, dropped, residual, None


def solve_arm(name, S, A, C, base, extras, b, T, gamma, policy=RANK_POLICY, model_scale=1.0):
    """One scoring step for one arm on the common design's S, A and C. model_scale
    multiplies J0 A^-1 J0' into the model-based covariance cov_model (the error
    variance for continuous outcomes, 1 otherwise)."""
    p, q = len(b), len(gamma)
    requested = [extra for extra, _ in extras]
    out = dict(method=name, status='failed', requested=requested, retained=[], dropped=[])
    keep, dropped, residual, failure = select_columns(A, base, extras, policy)
    out.update(dropped=dropped, residual_information=residual)
    if failure:
        out['reason'] = failure
        return out
    retained = [extra for extra, column in extras if column in keep]
    out['retained'] = retained
    Ak, Sk, Ck = A[np.ix_(keep, keep)], S[keep], C[np.ix_(keep, keep)]
    s, As, eig = _scaled(Ak)
    raw = np.linalg.eigvalsh((Ak+Ak.T)/2)
    out.update(eig_min_scaled=float(eig.min()), eig_max_scaled=float(eig.max()),
               cond_scaled=float(eig.max()/eig.min()) if eig.min() > 0 else float('inf'),
               eig_min_raw=float(raw.min()), eig_max_raw=float(raw.max()),
               cond_raw=float(raw.max()/raw.min()) if raw.min() > 0 else float('inf'),
               score_norm=float(np.linalg.norm(Sk)))
    if eig.min() <= 0:
        out['reason'] = 'indefinite information'
        return out
    if out['cond_scaled'] > policy['condition_limit']:
        out['reason'] = 'ill-conditioned information'
        return out
    factor = cho_factor((As+As.T)/2)
    delta = s*cho_solve(factor, s*Sk)
    Ainv = s[:, None]*cho_solve(factor, np.diag(s))
    Ainv = (Ainv+Ainv.T)/2
    V = Ainv @ Ck @ Ainv.T
    V = (V+V.T)/2
    out['solve_residual'] = float(np.linalg.norm(Ak @ delta-Sk)/max(np.linalg.norm(Sk), 1e-300))
    d_gamma, d_tangent = delta[:q], delta[q:q+p-1]
    gamma_new = gamma+d_gamma
    a = b+T @ d_tangent
    a_norm = np.linalg.norm(a)
    beta_new = a/a_norm
    J = np.zeros((p+q, len(keep)))
    J[:p, q:q+p-1] = (np.eye(p)-np.outer(beta_new, beta_new)) @ T/a_norm
    J[p:, :q] = np.eye(q)
    cov = J @ V @ J.T
    cov = (cov+cov.T)/2
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    estimate = np.r_[beta_new, gamma_new]
    coef = {extra: float(delta[q+p-1+i]) for i, extra in enumerate(retained)}
    extra_se = {extra: float(np.sqrt(max(V[q+p-1+i, q+p-1+i], 0.))) for i, extra in enumerate(retained)}
    with np.errstate(divide='ignore', invalid='ignore'):
        step_se = np.abs(estimate-np.r_[b, gamma])/se
    step_max = float(np.nanmax(np.where(np.isfinite(step_se), step_se, np.nan))) if np.isfinite(step_se).any() else None
    out.update(
        status='reduced_rank' if dropped else 'ok',
        beta=beta_new.tolist(), gamma=gamma_new.tolist(), cov=cov.tolist(), se=se.tolist(),
        lower=(estimate-Z_CRIT*se).tolist(), upper=(estimate+Z_CRIT*se).tolist(),
        delta=delta.tolist(), direction_coef=coef, direction_se=extra_se,
        alpha=1+coef['v'] if 'v' in coef else None, tau=coef.get('j'),
        step_se_max=step_max, large_step=bool(step_max is not None and step_max > policy['large_step_se']),
        sign_flag=bool(beta_new[0] <= 0 or b[0] <= 0), retraction_norm=float(a_norm),
        cov_full=V.tolist(),
    )
    J0 = np.zeros((p+q, len(keep)))
    J0[:p, q:q+p-1] = T
    J0[p:, :q] = np.eye(q)
    model = model_scale*(J0 @ Ainv @ J0.T)
    out['cov_model'] = ((model+model.T)/2).tolist()
    return out


def _solve_safely(arm, S, A, C, base, extras, b, T, gamma, policy, model_scale, requested):
    tick = time.perf_counter()
    try:
        res = solve_arm(arm, S, A, C, base, extras, b, T, gamma, policy, model_scale)
    except (np.linalg.LinAlgError, ValueError) as err:
        res = dict(method=arm, status='failed', reason=f'{type(err).__name__}: {err}', retained=[], dropped=[])
    res['requested'] = list(requested)
    res['time'] = time.perf_counter()-tick
    return res


def score_from_grid(X, Z, y, family, beta, gamma, grid, values,
                    arms=('fixed', 'output', 'input', 'both'), shape=None, policy=RANK_POLICY, contrasts=None,
                    intercept=None):
    """Score every requested arm from the same frozen pilot.

    beta, gamma: the pilot's estimates (beta is re-normalized here).
    grid, values: the fitted link, including its linear skip and bias, on a
    strictly increasing grid that covers every index value X b.
    shape: the extra column of 'both_shape' (n values), when that arm is requested.
    contrasts: optional {name: direction of length p + q} for the arm-comparison diagnostics
    (every coordinate is always included).
    intercept: the pilot's intercept, for a fit with add_intercept=True (continuous and
    binary outcomes). The constant column joins the base design
    after Z, so the intercept is updated with gamma and is the last gamma coordinate of
    every result (contrasts then have length p + q + 1); values must be the link
    without the intercept.
    Returns {'arms': {arm: result}, 'common': diagnostics shared by every arm}; with
    the new arms, common['diagnostics'] holds the arm-comparison diagnostics of each pair.
    """
    start = time.perf_counter()
    unknown = [arm for arm in arms if arm not in EXTRAS and arm != 'auto']
    if unknown:
        raise ScoreError(f'unknown arms {unknown}')
    X, Z, y = check_rows(X, Z, y, family)
    beta = np.asarray(beta, dtype=np.float64).reshape(-1)
    gamma = np.asarray(gamma, dtype=np.float64).reshape(-1)
    if intercept is not None:
        if family == 'cox':
            raise ScoreError('a Cox partial likelihood has no intercept')
        Z = np.column_stack([Z, np.ones(len(Z))])
        gamma = np.r_[gamma, float(np.asarray(intercept, dtype=np.float64).reshape(-1)[0])]
    n, p = X.shape
    q = Z.shape[1]
    if beta.shape != (p,) or gamma.shape != (q,):
        raise ScoreError('beta and gamma must match the columns of X and Z')
    norm = np.linalg.norm(beta)
    if not norm > 0:
        raise ScoreError('the pilot beta is zero')
    b = beta/norm
    T = tangent_basis(b)
    u = X @ b
    v, r = link_at(u, grid, values)
    eta = v+Z @ gamma
    model_scale = float(np.mean((y-eta)**2)) if family == 'continuous' else 1.0
    base = range(q+p-1)
    tangent = r[:, None]*(X @ T)
    results, info, needed, extended = {}, {}, [], []

    # the version-1 design, for the version-1 arms (bit-identical to link_update/1)
    legacy = [arm for arm in arms if arm in LEGACY_ARMS]
    if legacy:
        columns = dict(v=v, j=u*r, v2=v*v, v3=v*v*v, index=u)
        needed = [name for name in COLUMN_ORDER if any(name in EXTRAS[arm] for arm in legacy)]
        if 'shape' in needed:
            if shape is None:
                raise ScoreError("'both_shape' needs a shape column")
            columns['shape'] = np.asarray(shape, dtype=np.float64).reshape(-1)
            if columns['shape'].shape != (n,) or not np.isfinite(columns['shape']).all():
                raise ScoreError('the shape column must be n finite values')
        F = np.column_stack([Z, tangent]+[columns[name] for name in needed])
        S, A, C, info = family_terms(family, F, eta, y)
        position = {name: q+p-1+i for i, name in enumerate(needed)}
        for arm in legacy:
            results[arm] = _solve_safely(arm, S, A, C, base, [(extra, position[extra]) for extra in EXTRAS[arm]],
                                         b, T, gamma, policy, model_scale, EXTRAS[arm])

    # the extended design, for the new arms, the arms auto chooses from and the reference 'both'
    new = [arm for arm in arms if arm not in LEGACY_ARMS and arm != 'auto']
    internal = list(dict.fromkeys(new+(list(AUTO_ARMS[1:]) if 'auto' in arms else [])))
    common_ext = {}
    if internal:
        expanded = {arm: expand(arm, family, intercept is not None) for arm in ['both']+internal}
        wanted = set(name for names, _ in expanded.values() for name in names)
        extended = ['v', 'j']+[name for name in EXTENDED_ORDER if name in wanted]
        columns = dict(v=v, j=u*r)
        columns.update(basis_columns(extended, u, r))
        F = np.column_stack([Z, tangent]+[columns[name] for name in extended])
        S, A, C, info_ext = family_terms(family, F, eta, y)
        position = {name: q+p-1+i for i, name in enumerate(extended)}
        solved = {}
        for arm in ['both']+internal:
            names, constructed = expanded[arm]
            res = _solve_safely(arm, S, A, C, base, [(name, position[name]) for name in names], b, T, gamma, policy,
                                model_scale, names+[c['name'] for c in constructed])
            res['dropped_by_construction'] = constructed
            solved[arm] = res
        for arm in new:
            results[arm] = solved[arm]
        pairs = {key: link_basis.compare(solved.get(small), solved.get(big), p, q, contrasts)
                 for key, (small, big) in link_basis.PAIRS.items()}
        common_ext = dict(diagnostics=pairs, design_columns_extended=extended,
                          knots={m: link_basis.knots(u, m).tolist() for m in (4, 6, 10)
                                 if any(name.startswith((f's{m}_', f'ds{m}_')) for name in extended)},
                          both_reference=solved['both'] if 'both' not in results else None)
        if 'both' in results and results['both'].get('status') != 'failed' and solved['both'].get('status') != 'failed':
            ref, leg = solved['both'], results['both']
            common_ext['both_reference_max_diff'] = dict(
                estimate=float(np.abs(np.r_[ref['beta'], ref['gamma']]-np.r_[leg['beta'], leg['gamma']]).max()),
                se=float(np.abs(np.asarray(ref['se'])-np.asarray(leg['se'])).max()))
        common_ext.update({f'extended_{key}': value for key, value in info_ext.items() if key != 'q'})
        if 'auto' in arms:
            choice, flags = link_basis.auto_choice(pairs)
            res = copy.deepcopy(solved[choice])
            res.update(method='auto', selected=choice, selection=flags, time=0.)
            results['auto'] = res
    common = dict(n=n, p=p, q=q, family=family, intercept=intercept is not None, pilot_beta_norm=float(norm),
                  pilot_b=b.tolist(),
                  index_range=[float(u.min()), float(u.max())], grid_range=[float(grid[0]), float(grid[-1])],
                  grid_points=len(grid), design_columns=['gamma%d' % (i+1) for i in range(q)]
                  + ['d%d' % (i+1) for i in range(p-1)]+needed, model_scale=model_scale,
                  time_common=time.perf_counter()-start-sum(res['time'] for res in results.values()))
    common.update({key: value for key, value in info.items() if key != 'q'})
    common.update({key: value for key, value in common_ext.items() if value is not None})
    return dict(arms={arm: results[arm] for arm in arms}, common=common)
