"""Index bases and the arm-comparison diagnostics (estimation only).

index_basis(u, m)   cubic B-spline basis with m functions on [min u, max u]: m - 4
                    interior knots at the empirical quantiles k/(m-3) of u, k = 1..m-4,
                    and boundary knots repeated four times. The rows sum to
                    one and the basis reproduces 1, u, u^2 and u^3.

For two arms L (smaller) and L' (larger) scored from the same pilot, with model-based
covariances M = J0 A^-1 J0' (sigma2 times that for continuous outcomes):

    VI_c = c'M'c / c'Mc - 1                         variance inflation (5.1)
    H_c  = (c'Delta)^2 / c'(M' - M)c                contrast Hausman statistic (5.2)
    H_B  = Delta_B' (M'_B - M_B)^+ Delta_B          block Hausman statistic, df = numerical
                                                    rank of M'_B - M_B (eigenvalues above
                                                    1e-10 times the largest)

Delta is the difference of the updated (beta, gamma) estimates. Nothing here knows the
truth: the contrasts are directions supplied by the caller.
"""
import numpy as np
from scipy.interpolate import BSpline
from scipy.stats import chi2

DEGREE = 3
RANK_TOL = 1e-10            # eigenvalues above 1e-10 times the largest
LEVEL = 0.95                # the level of the adaptive rule, fixed in advance
PAIRS = {                   # (smaller arm, larger arm)
    'spline6': ('both', 'both_spline6'),
    'dspline6': ('both', 'both_dspline6'),
    'full6': ('both', 'both_full6'),
}


def knots(u, m, extra=()):
    """Knot vector of index_basis: boundary knots at min and max of u (four times each),
    m - 4 interior knots at the empirical quantiles k/(m-3), and any extra interior knots."""
    if m < DEGREE+1:
        raise ValueError(f'a cubic B-spline basis needs at least {DEGREE+1} functions')
    u = np.asarray(u, dtype=np.float64)
    lo, hi = float(u.min()), float(u.max())
    if not hi > lo:
        raise ValueError('the index has no spread')
    inner = np.quantile(u, np.arange(1, m-DEGREE)/(m-DEGREE)) if m > DEGREE+1 else np.empty(0)
    extra = np.asarray([k for k in extra if lo < k < hi], dtype=np.float64)
    inner = np.sort(np.r_[inner, extra])
    return np.r_[[lo]*(DEGREE+1), inner, [hi]*(DEGREE+1)]


def index_basis(u, m, extra=()):
    """n x (m + len(extra inside the range)) cubic B-spline design matrix (dense)."""
    u = np.asarray(u, dtype=np.float64)
    t = knots(u, m, extra)
    return BSpline.design_matrix(u, t, DEGREE).toarray()


def greville(u, m, extra=()):
    """Greville abscissae: u = sum_k greville_k B_k(u) exactly."""
    t = knots(u, m, extra)
    return np.array([t[k+1:k+DEGREE+1].mean() for k in range(len(t)-DEGREE-1)])


# ----------------------------------------------------------------- diagnostics

def numerical_rank(eigenvalues, tol=RANK_TOL):
    top = float(np.max(eigenvalues)) if len(eigenvalues) else 0.
    if not top > 0:
        return 0
    return int(np.sum(eigenvalues > tol*top))


def block_hausman(delta, M_small, M_big, tol=RANK_TOL):
    """H = delta' (M_big - M_small)^+ delta on the numerical range of the difference."""
    D = M_big-M_small
    D = (D+D.T)/2
    w, U = np.linalg.eigh(D)
    df = numerical_rank(w, tol)
    out = dict(df=df, min_eigenvalue=float(w.min()), max_eigenvalue=float(w.max()))
    if df == 0:
        out.update(H=None, p_value=None, reject=None)
        return out
    keep = w > tol*w.max()
    z = U[:, keep].T @ delta
    H = float(np.sum(z*z/w[keep]))
    out.update(H=H, p_value=float(chi2.sf(H, df)), reject=bool(H > chi2.ppf(LEVEL, df)))
    return out


def compare(small, big, p, q, contrasts=None):
    """The arm-comparison diagnostics for one pair of arm results (dicts from solve_arm with
    'beta', 'gamma' and 'cov_model'). contrasts: {name: vector of length p + q}."""
    if small is None or big is None or small.get('status') == 'failed' or big.get('status') == 'failed':
        return dict(status='unavailable')
    M_s = np.asarray(small['cov_model'], dtype=np.float64)
    M_b = np.asarray(big['cov_model'], dtype=np.float64)
    delta = np.r_[big['beta'], big['gamma']]-np.r_[small['beta'], small['gamma']]
    D = (M_b-M_s+(M_b-M_s).T)/2
    eig = np.linalg.eigvalsh(D)
    directions = {f'coord{i}': np.eye(p+q)[i] for i in range(p+q)}
    directions.update(contrasts or {})
    vi, hc = {}, {}
    for name, c in directions.items():
        c = np.asarray(c, dtype=np.float64)
        small_var, big_var = float(c @ M_s @ c), float(c @ M_b @ c)
        vi[name] = big_var/small_var-1 if small_var > 0 else None
        diff = float(c @ D @ c)
        top = float(max(eig.max(), 0.))
        hc[name] = float((c @ delta)**2/diff) if diff > RANK_TOL*top*float(c @ c) and diff > 0 else None
    gamma_block = slice(p, p+q)
    beta_block = slice(0, p)
    return dict(status='ok', delta=delta.tolist(), min_eigenvalue_difference=float(eig.min()),
                max_eigenvalue_difference=float(eig.max()), vi=vi, H_contrast=hc,
                H_gamma=block_hausman(delta[gamma_block], M_s[gamma_block, gamma_block], M_b[gamma_block, gamma_block]),
                H_tangent=block_hausman(delta[beta_block], M_s[beta_block, beta_block], M_b[beta_block, beta_block]))


def auto_choice(pairs):
    """The adaptive rule, fixed in advance: start from 'both'; add S_6 if the gamma-block H of
    both -> both_spline6 rejects at LEVEL; add r S_6 if the tangent-block H of
    both -> both_dspline6 rejects. An unavailable comparison (failed arm, or df = 0)
    adds nothing. Returns (arm, flags)."""
    def flagged(pair, block):
        res = pairs.get(pair, {})
        return bool(res.get('status') == 'ok' and res[block].get('reject'))
    add_s, add_ds = flagged('spline6', 'H_gamma'), flagged('dspline6', 'H_tangent')
    arm = {(False, False): 'both', (True, False): 'both_spline6', (False, True): 'both_dspline6',
           (True, True): 'both_full6'}[(add_s, add_ds)]
    return arm, dict(add_spline=add_s, add_dspline=add_ds)
