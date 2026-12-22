"""Fits, bootstraps, model files and scale-adjusted sandwiches of the Python
package, for test-python.R.

python crosscheck.py <folder> fit       fits each <family>.{x,z,y} and writes the results
python crosscheck.py <folder> load      predicts with each <family>.r.nplsi saved by R
python crosscheck.py <folder> adjusted  scores each <id>.case written by write_adjusted_inputs()
                                        (helper-scale-adjusted.R) with scale_adjusted_sandwich
                                        and writes adjusted.txt, the format of
                                        scale-adjusted-python.txt
Arrays are little-endian float64 files, row-major.
"""
import sys
from pathlib import Path

import numpy as np
import scipy

from neuralplsi import NeuralPLSI, SplinePLSI, scale_adjusted, scale_adjusted_sandwich

folder, action = Path(sys.argv[1]), sys.argv[2]


def read(name, shape):
    return np.fromfile(folder/name, dtype='<f8').reshape(shape)


def write(name, values):
    np.ascontiguousarray(values, dtype='<f8').tofile(folder/name)


def write_adjusted_fit(name, model, x, z, y):
    """The link grid and values of a fit, and its scale-adjusted sandwiches."""
    grid = scale_adjusted.link_grid(x, model.beta)
    write(f'{name}.adjusted_grid', grid)
    write(f'{name}.adjusted_values', model.g_function(grid))
    for adjust in ('spline', 'scale'):
        out = model.inference_sandwich(x, z, y, adjust=adjust)
        write(f'{name}.adjusted_{adjust}', np.concatenate(
            [np.atleast_1d(out.get(block+'_'+key, [])) for key in ('hat', 'se')
             for block in ('beta', 'gamma', 'intercept')]))


def adjusted():
    """One line '<id> <key> <values>' per result of each case."""
    lines = [f'# numpy {np.__version__}, scipy {scipy.__version__}']
    for path in sorted(folder.glob('*.case')):
        family, adjust, m, intercept, n = path.read_text().split()
        n = int(n)
        arrays = {name: np.fromfile(path.with_suffix('.'+name), dtype='<f8')
                  for name in ('x', 'z', 'y', 'beta', 'gamma', 'grid', 'values')}
        x, z = arrays['x'].reshape(n, -1), arrays['z'].reshape(n, -1)
        y = arrays['y'].reshape(n, 2) if family == 'cox' else arrays['y']
        out = scale_adjusted_sandwich(x, z, y, family, arrays['beta'], arrays['gamma'], arrays['grid'],
                                      arrays['values'], adjust=adjust, m=int(m),
                                      intercept=None if intercept == 'none' else float(intercept))
        rows = [('inputs', [np.sum(arrays[name]) for name in ('x', 'z', 'y', 'grid', 'values')])]
        rows += [(key, np.atleast_1d(out[key])) for key in
                 ('beta_hat', 'gamma_hat', 'intercept_hat', 'beta_se', 'gamma_se', 'intercept_se')
                 if key in out]
        rows += [('cov', out['cov'].ravel()), ('cond_scaled', [out['cond_scaled']])]
        rows += [(key, [out[key]] if out[key] is not None else [])
                 for key in ('step_se_max', 'output_scale', 'input_scale')]
        rows.append(('direction_coef', [out['direction_coef'][name] for name in out['directions']]))
        numbers = [' '.join([path.stem, key]+['%.17g' % v for v in values]) for key, values in rows]
        names = [('directions', out['directions']), ('dropped', [d['name'] for d in out['dropped']]),
                 ('removed', [d['name'] for d in out['removed_by_construction']])]
        lines += numbers+[' '.join([path.stem, key]+values) for key, values in names]
    (folder/'adjusted.txt').write_text('\n'.join(lines)+'\n')


if action == 'adjusted':
    adjusted()
    sys.exit()

for family in ('continuous', 'binary', 'cox'):
    n, p, q = (int(v) for v in (folder/f'{family}.dims').read_text().split())
    x, z = read(f'{family}.x', (n, p)), read(f'{family}.z', (n, q))
    y = read(f'{family}.y', (n, 2) if family == 'cox' else (n,))
    if action == 'load':
        write(f'{family}.r_link', NeuralPLSI.load(folder/f'{family}.r.nplsi').predict(x, z))
        continue
    if family == 'continuous':
        model = NeuralPLSI().fit(x, z, y, random_state=7)
        write('default.coef', np.concatenate([model.beta, model.gamma]))
    model = NeuralPLSI(family=family, hidden_units=8, max_iter=300).fit(x, z, y, random_state=7)
    write(f'{family}.coef', np.concatenate([model.beta, model.gamma]))
    write(f'{family}.link', model.predict(x, z))
    model.save(folder/f'{family}.py.nplsi')
    boot = model.inference_bootstrap(x, z, y, n_samples=4, random_state=3, n_jobs=2)
    write(f'{family}.draws', np.hstack([boot['beta_samples'], boot['gamma_samples']]))
    write_adjusted_fit(family, model, x, z, y)
    if family == 'continuous':
        model = NeuralPLSI(family=family, hidden_units=8, max_iter=300, add_intercept=True)
        model.fit(x, z, y, random_state=7)
        write('intercept.coef', np.concatenate([model.beta, model.gamma, model.intercept_val]))
        write_adjusted_fit('intercept', model, x, z, y)
    spline = SplinePLSI(family=family).fit(x, z, y, random_state=7)
    write(f'{family}.spline', np.concatenate([spline.beta, spline.gamma, spline.spline_coeffs]))
    write(f'{family}.spline_link', spline.predict(x, z))
    write(f'{family}.spline_g', spline.g_function(np.arange(-30, 31)/10))
    boot = spline.inference_bootstrap(x, z, y, n_samples=4, random_state=3, n_jobs=2)
    write(f'{family}.spline_draws', np.hstack([boot['beta_samples'], boot['gamma_samples']]))
