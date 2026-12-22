"""NHANES with the scale-adjusted sandwich's intervals in place of the 1,000-replicate bootstrap.

    python reproduce/nhanes_scale_adjusted.py

The data and fits of reproduce/nhanes_inference.py: the analysis fit (full-batch L-BFGS with an
intercept, training seed 0, which reproduces results/nhanes/nhanes_nplsi_results.csv) and, for
reference, the AdamW + frozen-correction fit (training seed 0, route A's primary fit). On each, the package's
NeuralPLSI.inference_sandwich with adjust='spline' (the scale and spline terms, m = 6) and, for
reference, adjust='scale'.
The table also carries the stored bootstrap intervals of both models (results/nhanes/
nhanes_comparison.csv: B = 1,000 cold-start pairs refits, percentile intervals). The figure
is results/nhanes's forest plot with NeuralPLSI's adjust='spline' intervals and PLSI's bootstrap
intervals. Writes results/sandwich/link_update/paper/nhanes/.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'python'), str(ROOT/'reproduce'), str(ROOT/'reproduce'/'sandwich')]

import nhanes_inference as ni  # noqa: E402
import results_layout as rl  # noqa: E402

OUT = rl.LINK_UPDATE/'paper'/'nhanes'
FITS = {'lbfgs': (ni.ROUTE_L, ni.PRIMARY['L']), 'adamw': (ni.ROUTE_A, ni.PRIMARY['A'])}
ADJUSTMENTS = ('spline', 'scale')
PRIMARY = ('lbfgs', 'spline')                                         # the figure's NeuralPLSI intervals
# results/nhanes/nhanes_forest_plot.png's colours and markers.
STYLE = {'NeuralPLSI': dict(color='#d62728', marker='o'), 'PLSI': dict(color='#1f77b4', marker='s')}


def table():
    from neuralplsi import NeuralPLSI
    x, z, y, _ = ni.load_nhanes()
    rows = []
    for fit_name, (settings, seed) in FITS.items():
        model = NeuralPLSI(**settings).fit(x, z, y, random_state=seed)
        fitted = np.r_[model.beta, model.gamma]
        for adjust in ADJUSTMENTS:
            out = model.inference_sandwich(x, z, y, adjust=adjust, m=6)
            est = np.r_[out['beta_hat'], out['gamma_hat']]
            se = np.r_[out['beta_se'], out['gamma_se']]
            for j, name in enumerate(ni.NAMES):
                rows.append(dict(fit=fit_name, adjust=adjust, parameter=name, kind='beta' if j < x.shape[1] else 'gamma',
                                 fitted=fitted[j], estimate=est[j], se=se[j], lower=est[j]-1.959964*se[j],
                                 upper=est[j]+1.959964*se[j], condition_number=out['cond_scaled'],
                                 step_se_max=out['step_se_max']))
    t = pd.DataFrame(rows)
    boot = pd.read_csv(ROOT/'results'/'nhanes'/'nhanes_comparison.csv').rename(columns={'Unnamed: 0': 'parameter'})
    boot = boot.set_index('parameter')
    for prefix, label in (('Neural', 'neural_boot'), ('PLSI', 'plsi_boot')):
        for col, new in (('Est', 'estimate'), ('SE', 'se'), ('LB', 'lower'), ('UB', 'upper')):
            t[f'{label}_{new}'] = t.parameter.map(boot[f'{prefix}_{col}'])
    return t


def forest(t, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fit, adjust = PRIMARY
    s = t[(t.fit == fit) & (t.adjust == adjust)].copy()
    s = s.reindex(s.estimate.abs().sort_values(ascending=False).index)
    fig, ax = plt.subplots(figsize=(7.5, 10))
    y = np.arange(len(s))
    for k, (label, est, lo, hi) in enumerate([('NeuralPLSI', s.estimate, s.lower, s.upper),
                                              ('PLSI', s.plsi_boot_estimate, s.plsi_boot_lower, s.plsi_boot_upper)]):
        yy = y-0.18+0.36*k
        ax.hlines(yy, lo, hi, color=STYLE[label]['color'], lw=1.6)
        ax.plot(est, yy, ls='none', ms=6, label=label, **STYLE[label])
    ax.axvline(0, color='black', lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(s.parameter)
    ax.invert_yaxis()
    ax.grid(axis='x', ls=':', lw=0.6)
    ax.set_xlabel('Coefficient estimate (95% CI)')
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(path.with_suffix('.pdf'))
    fig.savefig(path.with_suffix('.png'), dpi=200)
    plt.close(fig)


def main():
    t = table()
    out = rl.make_dirs(OUT)
    t.to_csv(out/'tables'/'nhanes_scale_adjusted.csv', index=False, float_format='%.6g')
    forest(t, out/'figures'/'nhanes_forest_scale_adjusted')
    fit, adjust = PRIMARY
    s = t[(t.fit == fit) & (t.adjust == adjust)]
    print(s[['parameter', 'estimate', 'se', 'lower', 'upper', 'neural_boot_se', 'plsi_boot_se']].to_string(
        index=False, float_format=lambda v: f'{v:.3f}'))
    print('->', out)


if __name__ == '__main__':
    main()
