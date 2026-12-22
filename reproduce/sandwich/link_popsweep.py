"""Optional population sweep (run popsweep_v1).

    python reproduce/sandwich/link_popsweep.py --run-id popsweep_v1

Gaussian X, independent design and the sigmoid link, by the exact quadrature of
link_population.Population, over the full factorial per outcome of
  amplitude a in {0.5, 1, 2} (multiplies the link),
  effect scale c_gamma in {0.5, 1, 2} (multiplies gamma0),
  binary intercept b0 in {0, -2, -4}, Cox censoring rate in {0.3, 1, 3}.
For each configuration: the prevalence (binary) or censored share (Cox), trace and largest
eigenvalue of K_fixed, and the trace fraction of K_fixed that output, input and both remove.
Every configuration is repeated with half the quadrature nodes (resolution.csv).
Writes results/sandwich/link_update/checks/population_sweep/tables/{popsweep,resolution}.csv, summary.md.

Post hoc (added after the first run showed output removing little of the binary overlap when
b0 != 0): intercept_posthoc.csv, binary only. The arms output, input and both again, each with
the constant function of U added (the fitted link's level, which the frozen sandwich also
holds fixed), and the constant alone. With b0 = 0 the design is symmetric, so the weight
p(1 - p) is even in f0 and E[w Z] = 0: the constant is orthogonal to Z. With b0 != 0 it is
not. In the Cox metric constants have zero norm, so Cox needs no such column.
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'python'), str(HERE)]

import link_population as lp  # noqa: E402
import results_layout as rl  # noqa: E402

AMPLITUDES = (0.5, 1.0, 2.0)
EFFECT_SCALES = (0.5, 1.0, 2.0)
INTERCEPTS = (0.0, -2.0, -4.0)
CENSORING_RATES = (0.3, 1.0, 3.0)
DEFAULTS = dict(amplitude=1.0, effect_scale=1.0, intercept=0.0, censoring_rate=0.3)
FINE = dict(u_per_panel=400, p_count=80, t_points=1600)          # link_population's own nodes
COARSE = dict(u_per_panel=200, p_count=40, t_points=800)


def configurations():
    out = []
    for a, c, b0 in itertools.product(AMPLITUDES, EFFECT_SCALES, INTERCEPTS):
        out.append(dict(outcome='binary', amplitude=a, effect_scale=c, intercept=b0, censoring_rate=None))
    for a, c, rate in itertools.product(AMPLITUDES, EFFECT_SCALES, CENSORING_RATES):
        out.append(dict(outcome='cox', amplitude=a, effect_scale=c, intercept=None, censoring_rate=rate))
    for a, c in itertools.product(AMPLITUDES, EFFECT_SCALES):
        out.append(dict(outcome='continuous', amplitude=a, effect_scale=c, intercept=None, censoring_rate=None))
    return out


def evaluate(config, nodes):
    kwargs = {k: (DEFAULTS[k] if config[k] is None else config[k])
              for k in ('amplitude', 'effect_scale', 'intercept', 'censoring_rate')}
    pop = lp.Population(config['outcome'], 'sigmoid', **kwargs, **nodes)
    row = dict(config, link='sigmoid')
    if config['outcome'] == 'binary':
        row['prevalence'] = float(np.sum(pop.pi*expit(pop.f0)))
    if config['outcome'] == 'cox':
        lam = np.exp(pop.f0)
        row['censored_share'] = float(1-np.sum(pop.pi*lam/(lam+1/pop.censor_scale)))
    KB = pop.K('fixed')
    row.update(trace_fixed=float(np.trace(KB)), eig1_fixed=float(np.linalg.eigvalsh(KB)[-1]))
    for arm in ('output', 'input', 'both'):
        K = pop.K(arm)
        row[f'trace_{arm}'] = float(np.trace(K))
        row[f'removed_{arm}'] = (float(1-np.trace(K)/np.trace(KB)) if config['outcome'] != 'continuous'
                                 else None)
    return row


def intercept_posthoc(config, nodes):
    """Binary only: the trace fraction of K_fixed removed by arms that also hold the constant."""
    kwargs = {k: (DEFAULTS[k] if config[k] is None else config[k])
              for k in ('amplitude', 'effect_scale', 'intercept', 'censoring_rate')}
    pop = lp.Population('binary', 'sigmoid', **kwargs, **nodes)
    prob = expit(pop.f0)
    pop.functions['one'] = np.ones_like(pop.f0)
    pop._ip = pop._weighted(prob*(1-prob), list(pop.functions))
    trace_fixed = np.trace(pop.K('fixed'))
    row = dict(config, link='sigmoid', prevalence=float(np.sum(pop.pi*prob)), trace_fixed=float(trace_fixed))
    for name, extras in (('constant', ['one']), ('output+constant', ['v', 'one']), ('input+constant', ['phi', 'one']),
                         ('both+constant', ['v', 'phi', 'one'])):
        K = pop.projected_H()-pop.projected_L(extras)
        row[f'removed_{name}'] = float(1-np.trace((K+K.T)/2)/trace_fixed)
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run-id', default='popsweep_v1')
    parser.add_argument('--out', default=None)
    args = parser.parse_args(argv)
    out = rl.make_dirs(args.out if args.out else rl.results_dir(args.run_id), figures=False)
    start = time.perf_counter()
    configs = configurations()
    fine = pd.DataFrame([evaluate(c, FINE) for c in configs])
    coarse = pd.DataFrame([evaluate(c, COARSE) for c in configs])
    fine.to_csv(out/'tables'/'popsweep.csv', index=False, float_format='%.10g')
    keys = ['outcome', 'amplitude', 'effect_scale', 'intercept', 'censoring_rate']
    res = fine[keys].copy()
    for arm in ('output', 'input', 'both'):
        res[f'change_removed_{arm}'] = (fine[f'removed_{arm}']-coarse[f'removed_{arm}']).abs()
    res['rel_change_trace_fixed'] = (fine.trace_fixed/coarse.trace_fixed-1).abs()
    res.to_csv(out/'tables'/'resolution.csv', index=False, float_format='%.6g')

    # checks of the plan
    rank = pd.read_csv(rl.RANK_CSV)
    checks = {}
    for outcome in ('binary', 'cox'):
        own = fine[(fine.outcome == outcome) & (fine.amplitude == 1) & (fine.effect_scale == 1)
                   & ((fine.intercept == 0) if outcome == 'binary' else (fine.censoring_rate == 0.3))].iloc[0]
        ref = rank[(rank.outcome == outcome) & (rank.link == 'sigmoid')].set_index('arm')
        checks[f'{outcome}_design_matches_rank'] = dict(
            max_abs_diff=float(max(abs(own[f'removed_{arm}']-ref.loc[arm, 'trace_fraction_removed'])
                                   for arm in ('output', 'input', 'both'))))
    cont = fine[fine.outcome == 'continuous']
    checks['continuous_max_trace_fixed'] = float(cont.trace_fixed.abs().max())
    disc = res[res.outcome != 'continuous']
    checks['resolution_max_change_removed'] = float(disc[[f'change_removed_{a}' for a in ('output', 'input', 'both')]]
                                                    .max().max())
    post = pd.DataFrame([intercept_posthoc(c, FINE) for c in configs if c['outcome'] == 'binary'])
    post_coarse = pd.DataFrame([intercept_posthoc(c, COARSE) for c in configs if c['outcome'] == 'binary'])
    post.to_csv(out/'tables'/'intercept_posthoc.csv', index=False, float_format='%.10g')
    cols = [c for c in post.columns if c.startswith('removed_')]
    checks['posthoc_resolution_max_change_removed'] = float((post[cols]-post_coarse[cols]).abs().max().max())
    checks['seconds'] = time.perf_counter()-start
    (out/'tables'/'checks.json').write_text(json.dumps(checks, indent=1)+'\n')

    lines = [f'# {rl.label(args.run_id)}: summary', '', '```', json.dumps(checks, indent=1), '```', '']
    show = ['amplitude', 'effect_scale', 'intercept', 'censoring_rate', 'prevalence', 'censored_share',
            'trace_fixed', 'removed_output', 'removed_input', 'removed_both']
    for outcome in ('binary', 'cox'):
        t = fine[fine.outcome == outcome][[c for c in show if fine[fine.outcome == outcome][c].notna().any()]]
        lines += [f'## {outcome}', '', t.to_markdown(index=False, floatfmt='.6g'), '']
    low = fine[(fine.outcome != 'continuous') & (fine.removed_output < 0.99)]
    lines += ['## output removes less than 99%', '',
              low[['outcome']+[c for c in show if low[c].notna().any()]].to_markdown(index=False, floatfmt='.6g')
              if len(low) else 'none', '']
    show_post = ['amplitude', 'effect_scale', 'intercept', 'prevalence', 'removed_constant',
                 'removed_output+constant', 'removed_input+constant', 'removed_both+constant']
    lines += ['## Post hoc: binary arms with the constant added', '',
              post[show_post].to_markdown(index=False, floatfmt='.6g'), '']
    (out/'tables'/'summary.md').write_text('\n'.join(lines))
    print(json.dumps(checks, indent=1))


if __name__ == '__main__':
    main()
