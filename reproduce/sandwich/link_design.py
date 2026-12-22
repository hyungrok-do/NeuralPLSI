"""Cells, data and simulation-only diagnostics for the link-update study.

Everything that knows the truth lives here: the experiment cells, the
historical generator (unchanged), the controlled-dependence covariates and the
per-dataset decomposition of each arm's error at the true parameters. The
estimators in link_update.py never import this module.
"""
from itertools import product

import numpy as np

from scipy.stats import norm

from neuralplsi.simulation import beta as BETA0, gamma as GAMMA0, simulate_data
from link_update import (COLUMN_ORDER, EXTENDED_ORDER, EXTRAS, RANK_POLICY, basis_columns, expand, family_terms,
                         select_columns, tangent_basis)

# The data version of every run before the second round of studies (normal exposures, linear and even
# dependence). Their pilots are keyed with it, and their manifests record it.
DATA_VERSION_1 = 'simulate_data(historical RandomState, x_dist=normal)+stress_rotation/1'
# x_dist in {normal, t, uniform, skewed} and the kink and step
# shapes. Normal exposures and the linear and even shapes are bitwise unchanged.
DATA_VERSION = 'simulate_data(historical RandomState, x_dist)+stress_rotation/2'
SIGMA = 0.7*np.eye(len(BETA0))+0.3
INDEX_SD = float(np.sqrt(BETA0 @ SIGMA @ BETA0))        # 1.2181818... ** 0.5
CELL_FIELDS = ('n', 'width', 'outcome', 'link', 'design')
# Optional cell fields. A cell carries them only when they differ
# from the default, so cell ids and pilot keys of earlier runs are unchanged.
OPTIONAL_FIELDS = {'x_dist': 'normal', 'route': 'adam_frozen'}
DESIGNS = ('independent', 'linear_dep', 'even_dep', 'kink_dep', 'step_dep')
# joint_v1 (Study J): covariates correlated with the exposures directly. Not in DESIGNS, whose
# product defines Study U's cells; it has its own generator (joint_data).
JOINT_DESIGN = 'joint_dep'
JOINT_N = (500, 2000, 20000, 100000)
STEP_P = float(norm.sf(1.0))                              # P(W > 1)
E_DIR = np.array([1.0, -0.5])/np.sqrt(1.25)             # proportional to gamma0[:2]
D_DIR = np.array([0.5, 1.0])/np.sqrt(1.25)              # orthogonal to it
CONTRASTS = {
    'gamma_par': (np.r_[np.zeros(len(BETA0)), E_DIR, 0.], float(np.sqrt(1.25))),
    'gamma_perp': (np.r_[np.zeros(len(BETA0)), D_DIR, 0.], 0.0),
    'beta_sum': (np.r_[np.ones(len(BETA0)), np.zeros(len(GAMMA0))], float(1.9/np.sqrt(2.09))),
}


def cells(study):
    outcomes = ('binary', 'cox')
    if study == 'A':
        return list(product((2000, 20000, 100000), (512,), outcomes,
                            ('sigmoid', 'threshold'), ('independent',)))
    if study == 'B':
        return list(product((2000, 100000), (32,), outcomes,
                            ('sigmoid',), ('linear_dep', 'even_dep')))
    if study == 'G':
        # The rest of the historical scale grid (the cells A leaves out), by width:
        # tasks 0-17 width 32, 18-35 width 128, 36-41 continuous at width 512.
        return [(n, width, outcome, link, 'independent') for width in (32, 128, 512)
                for n in (2000, 20000, 100000) for outcome in ('continuous',)+outcomes
                for link in ('sigmoid', 'threshold') if not (width == 512 and outcome in outcomes)]
    if study == 'F':
        # Fresh seeds (no archive rows) for the cells where the shared seeds 0-199 under-covered.
        return list(product((100000,), (32,), outcomes, ('sigmoid', 'threshold'), ('independent',)))
    if study == 'FC':
        # Fresh seeds for continuous outcomes (run cfresh_v1), where seeds 0-199 under-covered.
        return list(product((20000, 100000), (32,), ('continuous',), ('sigmoid', 'threshold'), ('independent',)))
    if study == 'D':
        # Run dep_v1: the four dependence shapes for every outcome at width 32,
        # sigmoid link, without the eight Stage B cells (binary and Cox under linear and even
        # dependence), which Study P rescores.
        return [cell for cell in product((2000, 100000), (32,), ('continuous',)+outcomes, ('sigmoid',), DESIGNS[1:])
                if not (cell[2] in outcomes and cell[4] in ('linear_dep', 'even_dep'))]
    if study == 'N':
        # Run smalln_v1: small samples, independent design, normal exposures.
        return list(product((500, 800, 1000, 2000), (32,), ('continuous',)+outcomes, ('sigmoid', 'threshold'),
                            ('independent',)))
    if study == 'X':
        # Run xdist_v1: non-Gaussian exposures (an optional cell field),
        # independent design; tasks 0-17 at n = 2,000, 18-35 at n = 100,000.
        return [(n, 32, outcome, link, 'independent', (('x_dist', x),)) for n in (2000, 100000)
                for x in ('t', 'uniform', 'skewed') for outcome in ('continuous',)+outcomes
                for link in ('sigmoid', 'threshold')]
    if study == 'M':
        # Run matched_v1: the L-BFGS route on the datasets of Study N
        # (n = 800 and 2,000) and of Study G width 32 (n = 20,000, continuous and binary).
        lbfgs = (('route', 'lbfgs'),)
        return ([(n, 32, outcome, link, 'independent', lbfgs) for n in (800, 2000)
                 for outcome in ('continuous',)+outcomes for link in ('sigmoid', 'threshold')]
                + [(20000, 32, outcome, link, 'independent', lbfgs) for outcome in ('continuous', 'binary')
                   for link in ('sigmoid', 'threshold')])
    if study == 'U':
        # The core design (run core_v1): every outcome, link and covariate design at width 32,
        # ordered by n so that one array per memory request covers consecutive tasks:
        # 0-134 n <= 2,000, 135-224 n = 5,000 and 20,000, 225-269 n = 100,000.
        return list(product(CORE_N, (32,), ('continuous',)+outcomes, ('linear', 'sigmoid', 'threshold'), DESIGNS))
    if study == 'J':
        # Run joint_v1: covariates directly correlated with the exposures (joint_data), every
        # outcome and link at width 32, ordered by n: tasks 0-8 n = 500, 9-17 2,000, 18-26 20,000,
        # 27-35 100,000.
        return list(product(JOINT_N, (32,), ('continuous',)+outcomes, ('linear', 'sigmoid', 'threshold'),
                            (JOINT_DESIGN,)))
    if study == 'NR':
        # Run norefine_v1 (added after the core_v1 results): the independent cells of Study U, fitted by
        # AdamW and then the exact gamma fit, with beta and the network not refined (route
        # adam_exact_gamma); ordered by n as in Study U: tasks 0-26 n <= 2,000, 27-44 n = 5,000 and
        # 20,000, 45-53 n = 100,000.
        exact = (('route', 'adam_exact_gamma'),)
        return [(n, 32, outcome, link, 'independent', exact) for n in CORE_N
                for outcome in ('continuous',)+outcomes for link in ('linear', 'sigmoid', 'threshold')]
    raise ValueError(study)


CORE_N = (500, 1000, 2000, 5000, 20000, 100000)
CORE_STUDIES = ('U',)
CORE_SEEDS = (0, 500)


def core_sources(cell):
    """The saved pilots Study U reuses for a cell (core_v1's plan, 'Reused pilots'): a list of
    segments, each with the run holding the pilot (fit.json, pilot.*, native.json), the run
    holding its ARMS2 scores and diagnostics, the study, the source cell id and the seeds
    [start, stop). Every other seed in 0-499 is fitted anew."""
    n, outcome, link, design = cell['n'], cell['outcome'], cell['link'], cell['design']
    if cell['width'] != 32 or link not in ('sigmoid', 'threshold') or any(k in cell and cell[k] != v for k, v in OPTIONAL_FIELDS.items()):
        return []
    seg = lambda pilot, scores, study, start, stop: dict(pilot_run=pilot, scores_run=scores, study=study,
                                                         cell_id=cell_id(cell), seeds=[start, stop])
    if design == 'independent':
        if n in (500, 1000, 2000):
            return [seg('smalln_v1', 'smalln_v1', 'N', 0, 500)]
        if n in (20000, 100000):
            out = [seg('grid_v1', 'proj_v1', 'G', 0, 200)]
            if outcome == 'continuous':
                out.append(seg('cfresh_v1', 'proj_v1', 'FC', 200, 500))
            elif n == 100000:
                out.append(seg('grid_v1', 'proj_v1', 'F', 200, 500))
            return out
        return []
    if link != 'sigmoid' or n not in (2000, 100000):
        return []
    if outcome != 'continuous' and design in ('linear_dep', 'even_dep'):
        return [seg('main_v1', 'proj_v1', 'B', 0, 200)]
    return [seg('dep_v1', 'dep_v1', 'D', 0, 200)]


def core_source(cell, seed):
    """The reuse segment that holds a seed of a Study U cell, or None (a new fit)."""
    for segment in core_sources(cell):
        if segment['seeds'][0] <= seed < segment['seeds'][1]:
            return segment
    return None


def cell_dict(study, task):
    entry = cells(study)[task]
    cell = dict(zip(CELL_FIELDS, entry[:len(CELL_FIELDS)]))
    cell.update(dict(entry[len(CELL_FIELDS)]) if len(entry) > len(CELL_FIELDS) else {})
    cell = normalized(cell)
    cell.update(study=study, task=task, cell_id=cell_id(cell))
    if study in CORE_STUDIES:
        cell['sources'] = core_sources(cell)
    return cell


def normalized(cell):
    """The cell without optional fields at their default value."""
    return {k: v for k, v in cell.items() if not (k in OPTIONAL_FIELDS and v == OPTIONAL_FIELDS[k])}


def key_fields(cell):
    """The fields that identify a cell's data and pilot: CELL_FIELDS plus any optional
    field that differs from its default (none for every run before the second round of studies)."""
    out = {k: cell[k] for k in CELL_FIELDS}
    out.update({k: cell[k] for k in OPTIONAL_FIELDS if cell.get(k, OPTIONAL_FIELDS[k]) != OPTIONAL_FIELDS[k]})
    return out


def cell_id(cell):
    out = f"n{cell['n']}_w{cell['width']}_{cell['outcome']}_{cell['link']}_{cell['design']}"
    for k, default in OPTIONAL_FIELDS.items():
        if cell.get(k, default) != default:
            out += f'_{cell[k]}'
    return out


def shape_function(design):
    if design == 'linear_dep':
        return lambda w: w
    if design == 'even_dep':
        return lambda w: (w*w-1)/np.sqrt(2.0)
    if design == 'kink_dep':
        return lambda w: (np.abs(w)-np.sqrt(2/np.pi))/np.sqrt(1-2/np.pi)
    if design == 'step_dep':
        return lambda w: ((np.asarray(w) > 1).astype(np.float64)-STEP_P)/np.sqrt(STEP_P*(1-STEP_P))
    raise ValueError(design)


def stress_covariates(Z, u_true, design, rho=0.6):
    # For the stated eight-exposure generator, beta0' Sigma beta0 = 1.2181818...
    if design not in DESIGNS[1:] or not 0 <= rho < 1:
        raise ValueError("Invalid dependence setting")
    Z = np.asarray(Z, dtype=np.float64)
    e = np.array([1.0, -0.5]) / np.sqrt(1.25)
    d = np.array([0.5, 1.0]) / np.sqrt(1.25)
    p, q = Z[:, :2] @ e, Z[:, :2] @ d
    w = np.asarray(u_true) / np.sqrt(0.7 + 0.3 * 1.9**2 / 2.09)
    h = shape_function(design)(w)
    q_new = np.sqrt(1 - rho*rho) * q + rho * h
    out = Z.copy()
    out[:, :2] = np.outer(p, e) + np.outer(q_new, d)
    gamma0 = np.array([1.0, -0.5, 0.5])
    np.testing.assert_allclose(out @ gamma0, Z @ gamma0, rtol=0, atol=1e-12)
    return out


def joint_data(n, outcome, link, seed, censoring_rate=0.3):
    """Design joint_dep (run joint_v1): X as in simulate_data (normal, unit variances,
    pairwise correlation 0.3); e1, e2, e3 independent standard normal; Z1 = 0.6 X1 + 0.8 e1,
    Z2 = 0.6 X3 + 0.8 e2, Z3 = 1 if 0.6 X5 + 0.8 e3 > 0 and -1 otherwise; y from the usual
    model g0(X beta0) + Z gamma0 with simulate_data's error, logistic and Cox (censoring rate 0.3)
    mechanisms. Its own RandomState(seed) stream: X, then e1, e2, e3, then the outcome draws."""
    from scipy.stats import bernoulli, expon, multivariate_normal
    rng = np.random.RandomState(seed)
    X = multivariate_normal.rvs(mean=np.zeros(len(BETA0)), cov=SIGMA, size=n, random_state=rng).reshape(n, -1)
    e1, e2, e3 = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    Z = np.column_stack([0.6*X[:, 0]+0.8*e1, 0.6*X[:, 2]+0.8*e2, np.where(0.6*X[:, 4]+0.8*e3 > 0, 1.0, -1.0)])
    u = X @ BETA0
    eta = g0(link, u)+Z @ GAMMA0
    if outcome == 'continuous':
        y = eta+rng.normal(size=n)
    elif outcome == 'binary':
        y = bernoulli.rvs(1/(1+np.exp(-eta)), random_state=rng).astype(np.float64)
    elif outcome == 'cox':
        rate = np.exp(eta)
        T = expon.rvs(scale=1/rate, random_state=rng)
        C = expon.rvs(scale=np.median(1/rate)/censoring_rate, size=n, random_state=rng)
        y = np.column_stack([np.minimum(T, C), (T <= C).astype(np.float64)])
    else:
        raise ValueError(outcome)
    return X, Z, y, u


def make_data(cell, seed, rho):
    """The historical generator, then (for a dependence design) Z replaced by Z*;
    y, the true predictor and the row order are unchanged. Design joint_dep has its own
    generator (joint_data), with y drawn afresh."""
    if cell['design'] == JOINT_DESIGN:
        X, Z, y, u_true = joint_data(cell['n'], cell['outcome'], cell['link'], seed)
        return X, Z, np.asarray(y, dtype=np.float64), u_true
    X, Z, y, u_true, _, _ = simulate_data(cell['n'], outcome=cell['outcome'], g_type=cell['link'],
                                          seed=seed, x_dist=cell.get('x_dist', 'normal'))
    if cell['design'] != 'independent':
        Z = stress_covariates(Z, u_true, cell['design'], rho)
    return (np.asarray(X, dtype=np.float64), np.asarray(Z, dtype=np.float64),
            np.asarray(y, dtype=np.float64), np.asarray(u_true, dtype=np.float64))


def feasible_shape(X, b, design):
    """The design-informed control column of 'both_shape' at the estimated index
    (no true parameter): h(w_hat), w_hat = Xb / sqrt(mean((Xb)^2))."""
    index = X @ (np.asarray(b, dtype=np.float64)/np.linalg.norm(b))
    return shape_function(design)(index/np.sqrt(np.mean(index**2)))


def g0(link, u):
    if link == 'sigmoid':
        return 2.5*np.tanh(u)
    if link == 'threshold':
        return 2*np.tanh(1.5*np.maximum(u, 0))+0.1*u
    if link == 'linear':
        return np.asarray(u, dtype=np.float64)
    raise ValueError(link)


def g0_prime(link, u):
    if link == 'sigmoid':
        return 2.5*(1-np.tanh(u)**2)
    if link == 'threshold':
        return 0.1+3*(u > 0)*(1-np.tanh(1.5*u)**2)
    if link == 'linear':
        return np.ones_like(u, dtype=np.float64)
    raise ValueError(link)


def truth_design(X, Z, link, design, needed):
    """The true-index design: D0 = [Z, g0'(u0) X T0] and the requested extra
    directions at truth (the true index u0 for 'index'; the true shape for 'shape'; the bases S_m(u0) and
    g0'(u0) S_m(u0), with knots at quantiles of u0, for s<m>_<k> and ds<m>_<k>)."""
    u0 = X @ BETA0
    v0, r0 = g0(link, u0), g0_prime(link, u0)
    columns = dict(v=v0, j=u0*r0, v2=v0*v0, v3=v0*v0*v0, index=u0)
    columns.update(basis_columns(needed, u0, r0))
    if 'shape' in needed:
        columns['shape'] = shape_function(design)(u0/INDEX_SD)
    T0 = tangent_basis(BETA0)
    D0 = np.column_stack([Z, r0[:, None]*(X @ T0)])
    return u0, v0, T0, D0, [columns[name] for name in needed]


def _to_coefficients(vector, T0, q):
    """Map a (gamma, tangent) vector to (beta, gamma) coordinates."""
    return np.r_[T0 @ vector[q:], vector[:q]]


def decompose(X, Z, y, family, link, design, ghat_u0, arms, perturbation=None):
    """Per-dataset first-order decomposition at truth.

    For each arm (and 'native_frozen', which uses the 'fixed' design):
        O    = J A0^-1 S0                 (oracle term, true link)
        L(h) = -J A0^-1 <F0, h>_W0        (link-error term, h = ghat(u0) - g0(u0))
    in (beta, gamma) coordinates, with J selecting gamma and mapping the tangent
    rows with T0. Also L_fixed(v0), for the scale fractions, and (when given)
    L(perturbation) for a deterministic sensitivity check.
    Returns ({arm: dict(O, L, L_pert, retained, status)}, scale dict).
    """
    p, q = X.shape[1], Z.shape[1]
    arms = [arm for arm in arms if arm != 'auto']          # auto gets no decomposition
    names = {arm: expand('fixed' if arm == 'native_frozen' else arm, family)[0] for arm in arms}
    wanted = {name for listed in names.values() for name in listed}
    needed = [name for name in list(COLUMN_ORDER)+EXTENDED_ORDER if name == 'v' or name in wanted]
    u0, v0, T0, D0, extra_columns = truth_design(X, Z, link, design, needed)
    h = np.asarray(ghat_u0, dtype=np.float64)-v0
    targets = [h, v0]+([np.asarray(perturbation, dtype=np.float64)] if perturbation is not None else [])
    F0 = np.column_stack([D0]+extra_columns+targets)
    eta0 = v0+Z @ GAMMA0
    S0, A0, _, _ = family_terms(family, F0, eta0, y)
    k = D0.shape[1]
    position = {name: k+i for i, name in enumerate(needed)}
    h_col, v_col = k+len(needed), k+len(needed)+1
    p_col = v_col+1 if perturbation is not None else None
    out = {}
    for arm in arms:
        design_arm = 'fixed' if arm == 'native_frozen' else arm
        extras = [(name, position[name]) for name in names[arm]]
        keep, dropped, _, failure = select_columns(A0, range(k), extras, RANK_POLICY)
        if failure:
            out[arm] = dict(status='failed', reason=failure)
            continue
        Akk = A0[np.ix_(keep, keep)]
        solve = lambda rhs: np.linalg.solve(Akk, rhs)
        res = dict(status='reduced_rank' if dropped else 'ok',
                   retained=[name for name, column in extras if column in keep],
                   O=_to_coefficients(solve(S0[keep])[:k], T0, q).tolist(),
                   L=_to_coefficients(-solve(A0[keep, h_col])[:k], T0, q).tolist())
        if design_arm == 'fixed':
            res['L_v0'] = _to_coefficients(-solve(A0[keep, v_col])[:k], T0, q).tolist()
        if p_col is not None:
            res['L_perturbation'] = _to_coefficients(-solve(A0[keep, p_col])[:k], T0, q).tolist()
        out[arm] = res
    hc, vc = h-h.mean(), v0-v0.mean()
    a_h = float(v0 @ h/(v0 @ v0))
    a_hc = float(vc @ hc/(vc @ vc))
    scale = dict(a_h=a_h, scale_sq=float(a_h**2*(v0 @ v0)), h_sq=float(h @ h),
                 a_h_centered=a_hc, scale_sq_centered=float(a_hc**2*(vc @ vc)), h_sq_centered=float(hc @ hc),
                 h_rms=float(np.sqrt(np.mean(h*h))), h_max=float(np.abs(h).max()))
    return out, scale


def perpendicular_slope(X, Z, y, family, link, design, arms, shape_design=None):
    """d' L_{gamma 1:2}(h) at truth for the link perturbation h = h_design(W0)
    (acceptance test 6). shape_design defaults to design."""
    h = shape_function(shape_design or design)(X @ BETA0/INDEX_SD)
    u0 = X @ BETA0
    terms, _ = decompose(X, Z, y, family, link, design, g0(link, u0), arms, perturbation=h)
    p = X.shape[1]
    return {arm: float(D_DIR @ np.asarray(res['L_perturbation'])[p:p+2]) for arm, res in terms.items()
            if res['status'] != 'failed'}


def population_perpendicular_slope(rho=0.6, nodes=80):
    """The predicted slope for the sigmoid logistic even_dep design:
    -rho E[w h^2] / ((1-rho^2) E[w] + rho^2 E[w h^2]), by Gauss-Hermite quadrature
    over the true index U, the parallel component P and the sign Z3."""
    x, wts = np.polynomial.hermite_e.hermegauss(nodes)
    wts = wts/wts.sum()
    W, P = np.meshgrid(x, x, indexing='ij')
    weight = np.outer(wts, wts)
    E_w = E_wh2 = 0.
    for z3 in (-1., 1.):
        f = 2.5*np.tanh(INDEX_SD*W)+np.sqrt(1.25)*P+0.5*z3
        pr = 1/(1+np.exp(-f))
        omega = pr*(1-pr)
        h = (W*W-1)/np.sqrt(2.)
        E_w += 0.5*np.sum(weight*omega)
        E_wh2 += 0.5*np.sum(weight*omega*h*h)
    return dict(E_omega=E_w, E_omega_h2=E_wh2,
                slope=-rho*E_wh2/((1-rho*rho)*E_w+rho*rho*E_wh2))


def truth_vector():
    return np.r_[BETA0, GAMMA0]


# The main simulation's link evaluation (reproduce/main_simulation.py: --g_grid_min -3,
# --g_grid_max 3, --g_grid_n 1000; reproduce/plot_inference.py: the link RMSE over
# |u| <= DENSE = 2, with the Cox truth anchored at g(0) = 0, as both estimators are).
LINK_EVAL = dict(lo=-3.0, hi=3.0, points=1000, dense=2.0)


def link_eval_grid():
    grid = np.linspace(LINK_EVAL['lo'], LINK_EVAL['hi'], LINK_EVAL['points'])
    return grid[np.abs(grid) <= LINK_EVAL['dense']]


def link_error(link, outcome, grid, ghat):
    """d = the mean of (ghat - g0)^2 over the evaluation grid (the link RMSE of a cell is
    sqrt(mean d) over its datasets), with the largest absolute error."""
    truth = g0(link, grid)-(float(g0(link, np.zeros(1))[0]) if outcome == 'cox' else 0.0)
    e = np.asarray(ghat, dtype=np.float64)-truth
    return dict(d=float(np.mean(e*e)), max_abs=float(np.abs(e).max()), points=int(len(grid)))


def hits(estimate, se):
    truth = truth_vector()
    estimate, se = np.asarray(estimate, dtype=np.float64), np.asarray(se, dtype=np.float64)
    return (np.abs(estimate-truth) <= 1.959964*se).tolist()
