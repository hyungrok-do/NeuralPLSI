"""The scale-adjusted sandwich: intervals for beta and gamma that account for the
estimation of the link.

After a fit, hold the fitted link g fixed and take one Fisher-scoring step in
gamma (with the intercept, if the model has one) and in the tangent coordinates
of beta on the unit sphere. Directions that let the link itself adjust are
added to the step, so that the uncertainty of the fitted link enters the
standard errors of beta and gamma:

    adjust='none'     no extra direction: the link is held fixed
    adjust='scale'    v = g(u), the link's output scale, and j = u g'(u), its
                      input scale
    adjust='spline'   v, j, the m cubic B-splines S_1..S_m of the index and
                      r S_1..r S_m, with r = g'(u), which let the scale
                      adjustment vary along the index (m = 6 by default)

with u = X @ beta the fitted index. S_m has m - 4 interior knots at the
empirical quantiles k/(m-3), k = 1..m-4, of u, and boundary knots at its
minimum and maximum, each repeated four times.

With F the step's design (gamma, the p - 1 tangent coordinates of beta, then
the extra directions), s the score of the log-likelihood in the linear
predictor and W its negative derivative (least squares for continuous outcomes:
s = y - f, W = 1; logistic for binary outcomes; the Breslow partial likelihood
for Cox outcomes),

    S = F's,  A = F'WF,  C = sum_i q_i q_i',  Delta = A^-1 S,  V = A^-1 C A^-1,

all at the fitted predictor f = g(u) + Z @ gamma. q_i is row i's centered score
contribution (for Cox outcomes, Lin and Wei's score residual). The updated beta
is the retraction (beta + T Delta_d) / |beta + T Delta_d|, with T an orthonormal
basis of the tangent plane, and the covariance of (beta, gamma) is J V J' with J
the Jacobian of that map. Intervals are Wald intervals.

Two exact redundancies are removed by construction: the last r S_m column
(j = sum_k greville_k r S_k exactly), and, for Cox outcomes or a model with an
intercept, the last S_m column (sum_k S_k = 1 is a constant). Any other extra
direction whose information is negligible after the earlier columns (relative
residual information at most 1e-12) is dropped and reported; the step fails if
the information is singular or its unit-diagonal condition number exceeds 1e12.

With adjust='spline' and an intercept, the intercept is not separately
identified from the spline directions (it takes the place of the removed S_m
column), so it is not reported.

NeuralPLSI.inference_sandwich(adjust='scale' or 'spline') calls
scale_adjusted_sandwich with the fitted model's link. Its adjust='none' is the
package's own sandwich at the fit instead (method 'full' or 'frozen'), which
takes no step; adjust='none' here is the step with the link held fixed.
"""
from statistics import NormalDist

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit

DEGREE = 3
ADJUSTMENTS = ('none', 'scale', 'spline')
RANK_POLICY = dict(redundant_relative_information=1e-12, condition_limit=1e12, large_step_se=3.0)
# The link is evaluated on 4,001 points over [-a, a], a = max(10, max|u| + 0.05), at
# float32-representable abscissae (the native link is evaluated in float32).
GRID = dict(points=4001, half_width_min=10.0, margin=0.05)


class ScaleAdjustedError(ValueError):
    """The inputs cannot be scored, or the step's information is singular."""


# ----------------------------------------------------------------- the spline basis

def spline_knots(u, m):
    """Knot vector of spline_basis: the minimum and maximum of u, each four times,
    and m - 4 interior knots at the empirical quantiles k/(m-3), k = 1..m-4."""
    if m < DEGREE+1:
        raise ValueError(f'a cubic B-spline basis needs at least {DEGREE+1} functions')
    u = np.asarray(u, dtype=np.float64)
    lo, hi = float(u.min()), float(u.max())
    if not hi > lo:
        raise ScaleAdjustedError('the index has no spread')
    inner = np.quantile(u, np.arange(1, m-DEGREE)/(m-DEGREE)) if m > DEGREE+1 else np.empty(0)
    return np.r_[[lo]*(DEGREE+1), inner, [hi]*(DEGREE+1)]


def spline_basis(u, m):
    """n x m cubic B-spline design matrix of u (rows sum to one)."""
    u = np.asarray(u, dtype=np.float64)
    return BSpline.design_matrix(u, spline_knots(u, m), DEGREE).toarray()


def greville(u, m):
    """Greville abscissae of spline_basis: u = spline_basis(u, m) @ greville(u, m)."""
    t = spline_knots(u, m)
    return np.array([t[k+1:k+DEGREE+1].mean() for k in range(len(t)-DEGREE-1)])


# ----------------------------------------------------------------- the frozen link

def tangent_basis(b):
    """Orthonormal columns spanning the complement of the unit vector b (p x (p-1))."""
    b = np.asarray(b, dtype=np.float64)
    return np.linalg.svd(b[None, :], full_matrices=True)[2][1:].T


def link_grid(X, beta):
    """The grid on which a fitted link is evaluated for the step."""
    beta = np.asarray(beta, dtype=np.float64)
    u = np.asarray(X, dtype=np.float64) @ (beta/np.linalg.norm(beta))
    a = max(GRID['half_width_min'], float(np.abs(u).max())+GRID['margin'])
    return np.linspace(-a, a, GRID['points']).astype(np.float32).astype(np.float64)


def link_at(u, grid, values):
    """Fitted link and its slope at u, by linear interpolation of the values and of
    np.gradient(values, grid). Evaluation outside the grid is rejected."""
    grid = np.asarray(grid, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if grid.ndim != 1 or grid.shape != values.shape or len(grid) < 3:
        raise ScaleAdjustedError('the link grid and its values must be matching vectors of length >= 3')
    if not (np.isfinite(grid).all() and np.isfinite(values).all()):
        raise ScaleAdjustedError('the link grid and its values must be finite')
    if not (np.diff(grid) > 0).all():
        raise ScaleAdjustedError('the link grid must be strictly increasing')
    if u.min() < grid[0] or u.max() > grid[-1]:
        raise ScaleAdjustedError(f'index values [{u.min():.4g}, {u.max():.4g}] fall outside the link grid '
                           f'[{grid[0]:.4g}, {grid[-1]:.4g}]')
    slope = np.gradient(values, grid)
    return np.interp(u, grid, values), np.interp(u, grid, slope)


# ----------------------------------------------------------------- family terms

def _check_rows(X, Z, y, family):
    X = np.asarray(X, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if X.ndim != 2 or Z.ndim != 2 or len(X) != len(Z) or len(y) != len(X):
        raise ScaleAdjustedError('X, Z and y must have matching row counts')
    if not (np.isfinite(X).all() and np.isfinite(Z).all() and np.isfinite(y).all()):
        raise ScaleAdjustedError('X, Z and y must be finite')
    if family == 'continuous':
        if y.ndim != 1:
            raise ScaleAdjustedError('continuous outcomes are a vector')
    elif family == 'binary':
        if y.ndim != 1 or not np.isin(y, (0., 1.)).all():
            raise ScaleAdjustedError('binary outcomes must be coded 0/1')
        if y.min() == y.max():
            raise ScaleAdjustedError('binary outcomes need both classes')
    elif family == 'cox':
        if y.ndim != 2 or y.shape[1] != 2:
            raise ScaleAdjustedError('Cox outcomes are (time, event) rows')
        if not np.isin(y[:, 1], (0., 1.)).all():
            raise ScaleAdjustedError('Cox events must be coded 0/1')
        if not (y[:, 1] == 1).any():
            raise ScaleAdjustedError('Cox outcomes need at least one event')
    else:
        raise ScaleAdjustedError(f'unsupported family {family!r}')
    return X, Z, y


def _continuous_terms(F, eta, y):
    """Least-squares score, information and centered row contributions. A is F'F
    without the error variance, which cancels in A^-1 C A^-1."""
    e = y-eta
    G = F*e[:, None]
    G -= G.mean(axis=0)
    return F.T @ e, F.T @ F, G.T @ G


def _binary_terms(F, eta, y):
    """Logistic score, information and centered row contributions."""
    p = expit(eta)
    e = y-p
    G = F*e[:, None]
    G -= G.mean(axis=0)
    return F.T @ e, (F*(p*(1-p))[:, None]).T @ F, G.T @ G


def _cox_terms(F, eta, y):
    """Breslow partial-likelihood score, information and the outer products of
    Lin and Wei's score residuals. The risk set at a distinct time t is every row
    with time >= t (ties included). Columns are centered first, which changes
    nothing and keeps the information's two terms from cancelling."""
    time_, event = y[:, 0], y[:, 1]
    n = F.shape[0]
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
        raise ScaleAdjustedError('zero or non-finite risk-set denominator')
    mu = S1/S0[:, None]
    S = Fs.T @ d-dg @ mu
    c = np.where(events, dg/S0, 0.)
    cc = np.cumsum(c[::-1])[::-1]
    cm = np.cumsum((c[:, None]*mu)[::-1], axis=0)[::-1]
    a = r*cc[group]
    A = (Fs*a[:, None]).T @ Fs-(mu*dg[:, None]).T @ mu
    q = d[:, None]*(Fs-mu[group])-r[:, None]*(Fs*cc[group][:, None]-cm[group])
    return S, A, q.T @ q


def family_terms(family, F, eta, y):
    """(S, A, C) of the step for an outcome family, at the linear predictor eta."""
    if family == 'continuous':
        return _continuous_terms(F, eta, y)
    if family == 'binary':
        return _binary_terms(F, eta, y)
    if family == 'cox':
        return _cox_terms(F, eta, y)
    raise ScaleAdjustedError(f'unsupported family {family!r}')


# ----------------------------------------------------------------- the step

def extra_directions(adjust, family, m=6, intercept=False):
    """Names of the extra directions of an adjustment, in order, and those removed by
    construction: ([name, ...], [(name, reason), ...])."""
    if adjust == 'none':
        return [], []
    if adjust == 'scale':
        return ['v', 'j'], []
    if adjust != 'spline':
        raise ValueError(f'adjust must be one of {ADJUSTMENTS}')
    if isinstance(m, bool) or not isinstance(m, (int, np.integer)) or m < DEGREE+1:
        raise ValueError(f'm must be an integer >= {DEGREE+1}')
    s = [f's{k}' for k in range(1, m+1)]
    ds = [f'ds{k}' for k in range(1, m+1)]
    removed = [(ds[-1], 'redundant by construction (j = sum_k greville_k r S_k)')]
    if family == 'cox':
        removed.insert(0, (s[-1], 'constant by construction (sum_k S_k = 1, zero after the risk-set centering)'))
        s = s[:-1]
    elif intercept:
        removed.insert(0, (s[-1], 'redundant by construction (sum_k S_k = 1, the intercept column)'))
        s = s[:-1]
    return ['v', 'j']+s+ds[:-1], removed


def _scaled(M):
    """Unit-diagonal scaling of a symmetric matrix: (s, s M s, its eigenvalues), or None."""
    diag = np.diag(M)
    if not (diag > 0).all():
        return None
    s = 1/np.sqrt(diag)
    Ms = M*s[:, None]*s[None, :]
    return s, Ms, np.linalg.eigvalsh((Ms+Ms.T)/2)


def _select_columns(A, n_base, n_extra, policy):
    """Keep the base columns and each extra column whose information, after
    projecting off the columns kept before it, is not negligible."""
    tol = policy['redundant_relative_information']
    keep = list(range(n_base))
    checked = _scaled(A[np.ix_(keep, keep)])
    if checked is None or checked[2].min() <= checked[2].max()/policy['condition_limit']:
        raise ScaleAdjustedError('the information of beta and gamma is singular or ill-conditioned')
    dropped = []
    for column in range(n_base, n_base+n_extra):
        a = A[column, column]
        if not np.isfinite(a) or a < 0:
            raise ScaleAdjustedError('indefinite information in an extra direction')
        if a == 0:
            dropped.append((column, 'zero column'))
            continue
        cross = A[keep, column]
        rel = float((a-cross @ np.linalg.solve(A[np.ix_(keep, keep)], cross))/a)
        if rel <= policy['redundant_relative_information']:
            dropped.append((column, f'redundant (relative residual information {rel:.3g} <= {tol:g})'))
            continue
        keep.append(column)
    return keep, dropped


def scale_adjusted_sandwich(X, Z, y, family, beta, gamma, grid, values, adjust='spline', m=6, intercept=None,
                            ci=0.95, policy=None):
    """The scale-adjusted sandwich, from any fitted PLSI.

    X, Z, y: the rows the model was fitted on (y is (time, event) for Cox).
    beta, gamma: the fitted index weights (re-normalized here) and linear
    coefficients. grid, values: the fitted link g on a strictly increasing grid
    covering every index value X @ beta, without the intercept. intercept: the
    fitted intercept, for a model with one (continuous and binary outcomes).
    adjust: 'none', 'scale' or 'spline' (scale and spline terms with m cubic
    B-splines). Returns a dict with the updated estimates (beta_hat, gamma_hat,
    and intercept_hat when reported), their standard errors and Wald intervals
    (beta_se, beta_lb, beta_ub, ...), the covariance `cov` of
    (beta, gamma[, intercept]), the fitted values it started from (beta_pilot,
    gamma_pilot, intercept_pilot) and diagnostics.
    """
    policy = dict(RANK_POLICY, **(policy or {}))
    if not 0 < ci < 1:
        raise ValueError('ci must lie strictly between zero and one')
    if intercept is not None and family == 'cox':
        raise ScaleAdjustedError('a Cox partial likelihood has no intercept')
    names, removed = extra_directions(adjust, family, m, intercept is not None)
    X, Z, y = _check_rows(X, Z, y, family)
    beta = np.asarray(beta, dtype=np.float64).reshape(-1)
    gamma = np.asarray(gamma, dtype=np.float64).reshape(-1)
    n, p = X.shape
    q0 = Z.shape[1]
    if beta.shape != (p,) or gamma.shape != (q0,):
        raise ScaleAdjustedError('beta and gamma must match the columns of X and Z')
    if p < 2:
        raise ScaleAdjustedError('the index needs at least two exposures')
    if intercept is not None:
        Z = np.column_stack([Z, np.ones(n)])
        gamma = np.r_[gamma, float(np.asarray(intercept, dtype=np.float64).reshape(-1)[0])]
    q = Z.shape[1]
    norm = np.linalg.norm(beta)
    if not norm > 0:
        raise ScaleAdjustedError('the fitted beta is zero')
    b = beta/norm
    T = tangent_basis(b)
    u = X @ b
    v, r = link_at(u, grid, values)
    eta = v+Z @ gamma
    columns = [Z, r[:, None]*(X @ T)]
    if names:
        extra = dict(v=v, j=u*r)
        if adjust == 'spline':
            B = spline_basis(u, m)
            extra.update({f's{k}': B[:, k-1] for k in range(1, m+1)})
            extra.update({f'ds{k}': r*B[:, k-1] for k in range(1, m+1)})
        columns += [np.column_stack([extra[name] for name in names])]
    F = np.column_stack(columns)
    S, A, C = family_terms(family, F, eta, y)
    n_base = q+p-1
    keep, dropped = _select_columns(A, n_base, len(names), policy)

    Ak, Sk, Ck = A[np.ix_(keep, keep)], S[keep], C[np.ix_(keep, keep)]
    s, As, eig = _scaled(Ak)
    if eig.min() <= 0:
        raise ScaleAdjustedError('indefinite information')
    cond = float(eig.max()/eig.min())
    if cond > policy['condition_limit']:
        raise ScaleAdjustedError(f'ill-conditioned information (scaled condition number {cond:.3g}); '
                           "try adjust='scale' or a smaller m")
    factor = cho_factor((As+As.T)/2)
    delta = s*cho_solve(factor, s*Sk)
    Ainv = s[:, None]*cho_solve(factor, np.diag(s))
    Ainv = (Ainv+Ainv.T)/2
    V = Ainv @ Ck @ Ainv.T
    V = (V+V.T)/2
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
    z = NormalDist().inv_cdf((1+ci)/2)
    with np.errstate(divide='ignore', invalid='ignore'):
        step_se = np.abs(estimate-np.r_[b, gamma])/se
    finite = np.isfinite(step_se)
    step_max = float(step_se[finite].max()) if finite.any() else None

    retained = [names[c-n_base] for c in keep[n_base:]]
    report_intercept = intercept is not None and adjust != 'spline'
    shown = p+q0+(1 if report_intercept else 0)
    out = dict(adjust=adjust, family=family, ci=ci, n=n, beta_pilot=b, gamma_pilot=gamma[:q0],
               beta_hat=beta_new, gamma_hat=gamma_new[:q0], cov=cov[:shown, :shown])
    blocks = [('beta', slice(0, p)), ('gamma', slice(p, p+q0))]
    if intercept is not None:
        out['intercept_pilot'] = float(gamma[-1])
        if report_intercept:
            out['intercept_hat'] = float(gamma_new[-1])
            blocks.append(('intercept', slice(p+q0, p+q0+1)))
    for block, span in blocks:
        out[block+'_se'] = se[span]
        out[block+'_lb'], out[block+'_ub'] = estimate[span]-z*se[span], estimate[span]+z*se[span]
    if report_intercept:
        for key in ('se', 'lb', 'ub'):
            out['intercept_'+key] = float(out['intercept_'+key][0])
    coef = {name: float(delta[n_base+i]) for i, name in enumerate(retained)}
    out.update(
        m=m if adjust == 'spline' else None,
        directions=retained,
        direction_coef=coef,
        direction_se={name: float(np.sqrt(max(V[n_base+i, n_base+i], 0.))) for i, name in enumerate(retained)},
        output_scale=1+coef['v'] if 'v' in coef else None,
        input_scale=coef.get('j'),
        dropped=[dict(name=names[c-n_base], reason=why) for c, why in dropped],
        removed_by_construction=[dict(name=name, reason=why) for name, why in removed],
        cond_scaled=cond,
        step_se_max=step_max,
        large_step=bool(step_max is not None and step_max > policy['large_step_se']),
        sign_flag=bool(beta_new[0] <= 0 or b[0] <= 0),
    )
    return out
