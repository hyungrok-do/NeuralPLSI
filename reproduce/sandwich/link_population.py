"""Population checks of the link-update theory.

Independent design: U = X'beta0 ~ N(0, s^2) with s^2 = beta0' Sigma beta0,
Z_{1:2} = e P + d Q with P, Q ~ N(0, 1), and Z3 = +-1. The true predictor is
f0 = g0(U) + sqrt(1.25) P + b3 Z3 (b3 = gamma0_3 = 0.5). With the outcome
information inner product <., .> (binary: E[w f g], w = p0(1 - p0); Cox: the
partial-likelihood metric with its risk-set centring, below), let

  B  = span of the index derivatives g0'(U) T0'X (T0 a tangent basis at beta0),
  H  = all functions of U,  V = the extra directions of an arm,
  L  = B + V,  F = B + H,
  K_L = I_L - I_F  (the part of Z's information lost to the link, not removed by L).

Write T0'X = a U + R with a = T0' Sigma beta0 / s^2 and R independent of U.
R enters only through B, is independent of (U, Z) with mean zero, and is
therefore orthogonal to Z and to every function of (U, Z): so P_F Z = P_H Z,
B contributes the direction phi = U g0'(U) (= the input scale j at truth) plus
noise columns g0'(U) R, and Q is orthogonal to everything that depends on
(U, P, Z3). K therefore lives on (P, Z3) and has rank at most two.

Cox metric (exponential baseline hazard 1, exponential censoring with scale c =
median(exp(-f0))/0.3, as in simulate_data): with w_t = lambda e^{-(lambda + 1/c) t},
lambda = exp(f0) and kappa = int w_t dt = lambda / (lambda + 1/c),

  <f, g> = E[kappa f g] - int E[w_t f] E[w_t g] / E[w_t] dt.

The expectations are exact quadratures: U on Gauss-Legendre panels split at 0
(the threshold link has a kink there), P by Gauss-Hermite, Z3 exactly; the
time integral by the trapezoid rule in log t. H is every function on the U
nodes (exact for the discretized U law; Cox constants have zero norm and are
dropped). Reported for each outcome, link and arm: the eigenvalues of K, its
trace, the fraction of trace(K_B) the arm removes, and, for B, how the second
eigenvalue scales with b3. The perpendicular slope for Cox is checked
with many generated covariates in the Cox risk-set metric.

Usage: python link_population.py [--out results/sandwich/link_update/checks/population/tables/quadrature]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'python'), str(HERE)]

import link_design as ld  # noqa: E402
from link_update import tangent_basis  # noqa: E402

S2 = float(ld.BETA0 @ ld.SIGMA @ ld.BETA0)
C_P = float(np.linalg.norm(ld.GAMMA0[:2]))           # sqrt(1.25): f0 loads on P only
ARMS = {'fixed': (), 'output': ('v',), 'input': ('j',), 'both': ('v', 'j')}
NOTE_TRACE_FRACTION = {('binary', 'sigmoid'): 0.999364, ('cox', 'sigmoid'): 0.999637}


def index_terms():
    """a and Cov(R) of T0'X = a U + R."""
    T0 = tangent_basis(ld.BETA0)
    a = T0.T @ ld.SIGMA @ ld.BETA0/S2
    cov_r = T0.T @ ld.SIGMA @ T0-np.outer(a, a)*S2
    return a, cov_r


def u_nodes(per_panel=400, width=10.0):
    x, w = np.polynomial.legendre.leggauss(per_panel)
    s = np.sqrt(S2)
    lo = (x-1)/2*width*s, w/2*width*s                  # [-width s, 0]
    hi = (x+1)/2*width*s, w/2*width*s                  # [0, width s]
    u = np.r_[lo[0], hi[0]]
    pi = np.r_[lo[1], hi[1]]*norm.pdf(u, scale=s)
    return u, pi/pi.sum()


def p_nodes(count=80):
    x, w = np.polynomial.hermite_e.hermegauss(count)
    return x, w/w.sum()


class Population:
    """amplitude, effect_scale, intercept and censoring_rate are the parameters of the
    optional sweep (link_popsweep.py): the true predictor is
    amplitude*g0(U) + effect_scale*(C_P P + b3 Z3) + intercept (intercept: binary only), and the
    Cox censoring scale is median(exp(-f0))/censoring_rate. The defaults are the design's own
    values and reproduce rank.csv exactly."""

    def __init__(self, outcome, link, b3=0.5, u_per_panel=400, p_count=80, t_points=1600, amplitude=1.0,
                 effect_scale=1.0, intercept=0.0, censoring_rate=0.3):
        if intercept != 0 and outcome != 'binary':
            raise ValueError('the intercept is a binary parameter')
        self.outcome, self.link = outcome, link
        self.amplitude, self.effect_scale, self.intercept = amplitude, effect_scale, intercept
        self.u, self.pu = u_nodes(u_per_panel)
        self.p, self.pp = p_nodes(p_count)
        self.z3 = np.array([-1.0, 1.0])
        U, P, Z3 = np.meshgrid(self.u, self.p, self.z3, indexing='ij')
        self.pi = self.pu[:, None, None]*self.pp[None, :, None]*0.5
        self.U, self.P, self.Z3 = U, P, Z3
        a, c = amplitude, effect_scale
        self.f0 = a*ld.g0(link, U)+c*C_P*P+c*b3*Z3+intercept
        self.functions = dict(P=P, Z3=Z3, phi=a*ld.g0_prime(link, U)*U, v=a*ld.g0(link, U),
                              r=a*ld.g0_prime(link, U))
        names = list(self.functions)
        if outcome == 'continuous':
            weight = np.ones_like(self.f0)
            self._ip = self._weighted(weight, names)
            self._H = self._pointwise(weight)
        elif outcome == 'binary':
            prob = expit(self.f0)
            weight = prob*(1-prob)
            self._ip = self._weighted(weight, names)
            self._H = self._pointwise(weight)
        elif outcome == 'cox':
            self.censor_scale = np.exp(-self._median_f0(b3))/censoring_rate
            self._ip, self._H = self._cox(names, t_points)
        else:
            raise ValueError(outcome)

    # metric pieces ----------------------------------------------------------
    def _weighted(self, weight, names):
        F = np.stack([self.functions[k] for k in names])
        M = np.einsum('aijk,bijk,ijk->ab', F, F, self.pi*weight)
        return {(a, b): M[i, j] for i, a in enumerate(names) for j, b in enumerate(names)} | \
            {('r2', None): float(np.sum(self.pi*weight*self.functions['r']**2))}

    def _pointwise(self, weight):
        """G_H and C_H with the U-node indicator basis scaled by 1/sqrt(pi_u)."""
        mass = np.sum(self.pi*weight, axis=(1, 2))/self.pu
        cross = {z: np.sum(self.pi*weight*self.functions[z], axis=(1, 2))/np.sqrt(self.pu) for z in ('P', 'Z3')}
        return np.diag(mass), cross

    def _median_f0(self, b3):
        def cdf(m):
            a, c = self.amplitude, self.effect_scale
            inner = norm.cdf((m-a*ld.g0(self.link, self.u)[:, None]-c*b3*self.z3[None, :])/(c*C_P))
            return float(np.sum(self.pu[:, None]*0.5*inner))-0.5
        return brentq(cdf, -20, 20, xtol=1e-14)

    def _cox(self, names, t_points):
        lam = np.exp(self.f0)
        rate = lam+1/self.censor_scale
        kappa = lam/rate
        s = np.linspace(np.log(1e-10), np.log(60*self.censor_scale), t_points)
        t = np.exp(s)
        q = np.full(t_points, s[1]-s[0])*t                  # trapezoid in log t, dt = t ds
        q[[0, -1]] /= 2
        F = np.stack([self.functions[k] for k in names])     # (nf, M, K, 2)
        M = len(self.u)
        nf = len(names)
        ip = np.einsum('aijk,bijk,ijk->ab', F, F, self.pi*kappa)
        r2 = float(np.sum(self.pi*kappa*self.functions['r']**2))
        G_H = np.diag(np.sum(self.pi*kappa, axis=(1, 2)))
        C_H = {z: np.sum(self.pi*kappa*self.functions[z], axis=(1, 2)) for z in ('P', 'Z3')}
        zi = [names.index('P'), names.index('Z3')]
        for chunk in np.array_split(np.arange(t_points), max(1, t_points//40)):
            w = (self.pi*lam)[..., None]*np.exp(-rate[..., None]*t[chunk])     # (M, K, 2, tc)
            Ew = w.sum(axis=(0, 1, 2))
            a_node = w.sum(axis=(1, 2))                                      # (M, tc)
            A_f = np.einsum('aijk,ijkt->at', F, w)                           # (nf, tc)
            weight = q[chunk]/Ew
            ip -= (A_f*weight) @ A_f.T
            G_H -= (a_node*weight) @ a_node.T
            for z, idx in zip(('P', 'Z3'), zi):
                C_H[z] = C_H[z]-(a_node*weight) @ A_f[idx]
        scale = 1/np.sqrt(self.pu)
        G_H = G_H*np.outer(scale, scale)
        C_H = {z: c*scale for z, c in C_H.items()}
        # constants have zero norm and zero cross-product: drop one node
        keep = np.arange(M) != M//2
        G_H = G_H[np.ix_(keep, keep)]
        C_H = {z: c[keep] for z, c in C_H.items()}
        table = {(a, b): ip[i, j] for i, a in enumerate(names) for j, b in enumerate(names)}
        table[('r2', None)] = r2
        return table, (G_H, C_H)

    def ip(self, f, g):
        return self._ip[(f, g)]

    # projections ------------------------------------------------------------
    def projected_H(self):
        """C_H' G_H^-1 C_H on (P, Z3)."""
        G, C = self._H
        Cm = np.column_stack([C['P'], C['Z3']])
        return Cm.T @ np.linalg.solve(G, Cm)

    def projected_L(self, extras):
        """C_L' G_L^-1 C_L on (P, Z3) for L = B + span(extras)."""
        a, cov_r = index_terms()
        k = len(a)
        cols = ['B%d' % i for i in range(k)]+list(extras)
        G = np.zeros((len(cols), len(cols)))
        C = np.zeros((len(cols), 2))
        G[:k, :k] = np.outer(a, a)*self.ip('phi', 'phi')+cov_r*self._ip[('r2', None)]
        for j, name in enumerate(extras):
            G[:k, k+j] = G[k+j, :k] = a*self.ip('phi', name)
            for l, other in enumerate(extras):
                G[k+j, k+l] = self.ip(name, other)
        for zc, z in enumerate(('P', 'Z3')):
            C[:k, zc] = a*self.ip('phi', z)
            for j, name in enumerate(extras):
                C[k+j, zc] = self.ip(name, z)
        return C.T @ np.linalg.solve(G, C)

    def K(self, arm):
        extras = ['phi' if name == 'j' else name for name in ARMS[arm]]
        out = self.projected_H()-self.projected_L(extras)
        return (out+out.T)/2


def summary(outcome, link, **kwargs):
    pop = Population(outcome, link, **kwargs)
    KB = pop.K('fixed')
    rows = []
    for arm in ARMS:
        K = pop.K(arm)
        eig = np.linalg.eigvalsh(K)[::-1]
        rows.append(dict(outcome=outcome, link=link, arm=arm, eig1=eig[0], eig2=eig[1],
                         trace=float(np.trace(K)), trace_fraction_removed=1-np.trace(K)/np.trace(KB),
                         note_value=NOTE_TRACE_FRACTION.get((outcome, link)) if arm == 'output' else None))
    return rows


def b3_scaling(outcome, link='sigmoid', values=(0.5, 0.25, 0.125, 0.0625)):
    eig2 = [np.linalg.eigvalsh(Population(outcome, link, b3=b).K('fixed'))[0] for b in values]
    slopes = np.diff(np.log(eig2))/np.diff(np.log(values))
    return [dict(outcome=outcome, link=link, b3=b, eig2=e, local_log_slope=(s if i else None))
            for i, (b, e, s) in enumerate(zip(values, eig2, [None]+list(slopes)))]


def cox_slope_check(n=1_000_000, seeds=(0, 1, 2)):
    """d' L_{1:2}(h) at truth for even_dep, binary and Cox, from
    generated covariates (Cox in its own risk-set metric)."""
    rows = []
    arms = ['fixed', 'output', 'both', 'both_shape']
    for outcome in ('binary', 'cox'):
        for seed in seeds:
            cell = dict(n=n, outcome=outcome, link='sigmoid', design='even_dep')
            X, Z, y, _ = ld.make_data(cell, seed, rho=0.6)
            slopes = ld.perpendicular_slope(X, Z, y, outcome, 'sigmoid', 'even_dep', arms)
            rows.append(dict(outcome=outcome, n=n, seed=seed, **{f'slope_{k}': v for k, v in slopes.items()}))
    return rows


def main(argv=None):
    import pandas as pd
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', default=str(ROOT/'results'/'sandwich'/'link_update'/'checks'/'population'/'tables'/'quadrature'))
    parser.add_argument('--skip-slope', action='store_true')
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for outcome in ('binary', 'cox'):
        for link in ('sigmoid', 'threshold'):
            rows += summary(outcome, link)
    rows += summary('continuous', 'sigmoid')
    table = pd.DataFrame(rows)
    table.to_csv(out/'rank.csv', index=False, float_format='%.10g')
    print(table.to_string())
    scaling = pd.DataFrame(b3_scaling('binary')+b3_scaling('cox'))
    scaling.to_csv(out/'b3_scaling.csv', index=False, float_format='%.10g')
    print(scaling.to_string())
    # resolution check: halve the nodes of every quadrature
    coarse = pd.DataFrame(sum((summary(o, 'sigmoid', u_per_panel=200, p_count=40, t_points=800)
                               for o in ('binary', 'cox')), []))
    merged = table.merge(coarse, on=['outcome', 'link', 'arm'], suffixes=('', '_coarse'))
    resolution = dict(max_abs_change_trace_fraction=float(np.abs(merged.trace_fraction_removed
                                                                 - merged.trace_fraction_removed_coarse).max()),
                      max_rel_change_eig1=float(np.abs(merged.eig1/merged.eig1_coarse-1).max()))
    print('resolution', resolution)
    report = dict(resolution=resolution, s2=S2, censoring='exponential, scale median(exp(-f0))/0.3 at the population median')
    if not args.skip_slope:
        slope = pd.DataFrame(cox_slope_check())
        slope.to_csv(out/'perpendicular_slope.csv', index=False, float_format='%.8g')
        print(slope.to_string())
        report['population_binary_slope'] = ld.population_perpendicular_slope()
    (out/'report.json').write_text(json.dumps(report, indent=1)+'\n')


if __name__ == '__main__':
    main()
