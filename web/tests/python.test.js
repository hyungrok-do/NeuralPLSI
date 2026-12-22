// Cross-checks against the Python package and scripts of this checkout.
import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync, readFileSync, symlinkSync, writeFileSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {loadBuiltEngine, noPython, plsiSample, root, runPython} from './helpers.js';
import {parseCsv, describeColumns, simulate, NHANES_SETTINGS, NHANES_SETUP} from '../src/data.js';
import {planCsv, presetRoles} from '../src/roles.js';

const {fitNeural, neuralArrays} = await import('../dist/models.js');
const {NEURAL_DEFAULTS} = await import('../dist/engine.js');
const sa = await import('../dist/scale_adjusted.js');
const engine = await loadBuiltEngine();

// Runs reproduce/nhanes.py up to its model fit, with NeuralPLSI replaced by a
// stub that captures the preprocessed arrays. The script writes into output/
// of its working directory, so it runs in a temporary one.
const nhanesCapture = `
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location('nhanes', sys.argv[1])
nhanes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nhanes)
class Captured(Exception):
    pass
class Stub:
    def __init__(self, **settings):
        self.settings = settings
    def fit(self, x, z, y, random_state=0):
        raise Captured(x, z, y, self.settings)
nhanes.NeuralPLSI = Stub
try:
    nhanes.main()
except Captured as captured:
    x, z, y, settings = captured.args
print(json.dumps({'x': x.tolist(), 'z': z.tolist(), 'y': y.tolist(), 'settings': settings}))`;

test('the NHANES setup matches the preprocessing of reproduce/nhanes.py', {skip: noPython}, () => {
  const work = mkdtempSync(join(tmpdir(), 'nplsi-nhanes-'));
  try {
    symlinkSync(join(root, 'NHANES'), join(work, 'NHANES'));
    const out = runPython(nhanesCapture, [join(root, 'reproduce', 'nhanes.py')], {cwd: work}).trim().split('\n');
    const py = JSON.parse(out.at(-1));
    // The page's NHANES example: the file with NHANES_SETUP's roles and transforms.
    const table = parseCsv(readFileSync(join(root, 'NHANES', '12940_2020_644_MOESM2_ESM.csv'), 'utf8'));
    const columns = describeColumns(table), preset = NHANES_SETUP;
    const d = planCsv(table, columns, {family: preset.family, roles: presetRoles(columns, preset), log: preset.log,
      standardize: preset.standardize, categorical: preset.categorical, logOutcome: preset.logOutcome,
      standardizeOutcome: preset.standardizeOutcome}).data;
    assert.equal(d.n, py.y.length);
    assert.match(out[0], new RegExp(`Using ${d.n} complete observations; excluded ${d.rows-d.n} rows`));
    assert.deepEqual([d.p, d.q], [py.x[0].length, py.z[0].length]);
    let largest = 0;
    py.x.forEach((row, i) => row.forEach((v, j) => { largest = Math.max(largest, Math.abs(d.x[i*d.p+j]-v)); }));
    py.y.forEach((v, i) => { largest = Math.max(largest, Math.abs(d.y[i]-v)); });
    assert.ok(largest < 1e-12, `largest difference ${largest}`);
    console.log(`# NHANES: ${d.n} of ${d.rows} rows complete; largest difference ${largest.toExponential(2)}`);
    assert.deepEqual(Array.from(d.z), py.z.flat());
    assert.deepEqual({family: py.settings.family, intercept: py.settings.add_intercept, activation: py.settings.activation},
                     NHANES_SETTINGS);
  } finally {
    rmSync(work, {recursive: true, force: true});
  }
});

test('bootstrap resamples match the Python package', {skip: noPython}, () => {
  const seed = 2n**40n+5n;
  const py = JSON.parse(runPython(`
import json
from neuralplsi.native import bootstrap_indices
print(json.dumps([bootstrap_indices(37, ${seed}, b).tolist() for b in (0, 1, 999)]))`));
  [0, 1, 999].forEach((b, k) => assert.deepEqual(Array.from(engine.bootstrapIndices(37, seed, b)), py[k]));
});

// A .nplsi file from the page loads in NeuralPLSI.load and predicts what the
// WebAssembly model predicts, up to libm differences between the builds.
test('a model file exported by the WebAssembly build loads in Python', {skip: noPython}, () => {
  const work = mkdtempSync(join(tmpdir(), 'nplsi-model-'));
  try {
    const cases = [['continuous', {intercept: true, activation: 'ELU'}, 0], ['binary', {activation: 'Tanh'}, 1],
                   ['cox', {}, 2]];
    for (const [family, settings, mode] of cases) {
      const data = simulate({n: 300, outcome: family, seed: 4}), {x, z} = neuralArrays(data);
      const fit = fitNeural(engine, data, {...settings, maxIter: 500}, 4);
      const handle = engine.importState(fit.state), wasm = engine.predict(handle, x, z, data.n, mode);
      engine.destroy(handle);
      const path = join(work, `${family}.nplsi`);
      writeFileSync(path, fit.state);
      writeFileSync(join(work, 'x.json'), JSON.stringify([Array.from(x), Array.from(z)]));
      const py = JSON.parse(runPython(`
import json, sys, numpy as np
from neuralplsi import NeuralPLSI
model = NeuralPLSI.load(sys.argv[1])
x, z = (np.array(a, dtype=np.float32).reshape(${data.n}, -1) for a in json.load(open(sys.argv[2])))
predict = [model.predict, model.predict_proba, model.predict_partial_hazard][${mode}]
print(json.dumps({'params': model.get_params(), 'beta': model.beta.tolist(),
                  'prediction': predict(x, z).astype(float).tolist()}))`, [path, join(work, 'x.json')]));
      assert.equal(py.params.family, family);
      assert.equal(py.params.add_intercept, Boolean(settings.intercept));
      assert.equal(py.params.activation, settings.activation || NEURAL_DEFAULTS.activation);
      assert.equal(py.params.hidden_units, NEURAL_DEFAULTS.hiddenUnits);
      assert.deepEqual(py.beta, fit.beta);
      const scale = Math.max(...wasm.map(Math.abs));
      const largest = Math.max(...py.prediction.map((v, i) => Math.abs(v-wasm[i])));
      assert.ok(largest <= 1e-5*scale, `${family}: largest difference ${largest} at scale ${scale}`);
      console.log(`# ${family}: largest prediction difference ${largest.toExponential(2)} (scale ${scale.toFixed(2)})`);
    }
  } finally {
    rmSync(work, {recursive: true, force: true});
  }
});

// The scale-adjusted sandwich against scale_adjusted_sandwich of the Python
// package, on the same rows, fitted coefficients and link (explicit grid and
// values): synthetic samples with a pilot fit and a pilot link for every family
// (Cox with and without tied times), with and without an intercept, for every
// adjustment (and m = 10); a linear link, whose duplicate directions are
// dropped; and NeuralPLSI fits of the WebAssembly engine, with the link the
// engine evaluates in float32 on the grid of linkGrid. Estimates and SEs agree
// within 1e-8 relative for 'none' and 'scale' and 1e-4 for 'spline', whose
// information has a scaled condition number of 1e9 to 1e11 (rounding in the
// inputs is amplified by that much; see python/tests/test_scale_adjusted.py), with
// the same directions kept and dropped. The scaled condition number depends on
// the tangent basis, so it is compared with Python's basis passed in. The spline
// basis, the link and its slope at the index and the grid are compared directly
// too.
const scaleAdjustedPython = `
import json, sys, numpy as np
from neuralplsi import scale_adjusted as sa
spec = json.load(open(sys.argv[1]))
samples = []
for s in spec['samples']:
    d = s['data']; n, p, q = d['n'], d['p'], d['q']
    X = np.array(d['x']).reshape(n, p)
    beta = np.array(s['beta']); b = beta/np.linalg.norm(beta); u = X @ b
    v, r = sa.link_at(u, np.array(s['link']['grid']), np.array(s['link']['values']))
    samples.append({'u': u.tolist(), 'b': b.tolist(), 'tangent': sa.tangent_basis(b).ravel().tolist(),
                    'knots': sa.spline_knots(u, 6).tolist(), 'basis': sa.spline_basis(u, 6).ravel().tolist(),
                    'grid': sa.link_grid(X, beta).tolist(), 'v': v.tolist(), 'r': r.tolist()})
results = []
for c in spec['cases']:
    s = spec['samples'][c['sample']]; d = s['data']; n, p, q = d['n'], d['p'], d['q']
    y = np.array(d['y']).reshape(n, 2) if d['family'] == 'cox' else np.array(d['y'])
    out = sa.scale_adjusted_sandwich(np.array(d['x']).reshape(n, p), np.array(d['z']).reshape(n, q), y, d['family'],
                                     np.array(c['fit']['beta']), np.array(c['fit']['gamma']), np.array(s['link']['grid']),
                                     np.array(s['link']['values']), adjust=c['adjust'], m=c['m'], intercept=c['fit']['intercept'])
    keep = {k: (v.ravel().tolist() if isinstance(v, np.ndarray) else v) for k, v in out.items()
            if k.split('_')[0] in ('beta', 'gamma', 'intercept', 'cov', 'directions', 'cond', 'step')}
    keep['dropped'] = [x['name'] for x in out['dropped']]
    results.append(keep)
print(json.dumps({'samples': samples, 'results': results}))`;

test('the scale-adjusted sandwich matches the Python package', {skip: noPython}, () => {
  const samples = [], cases = [], plain = s => ({x: Array.from(s.x), z: Array.from(s.z), y: Array.from(s.y), n: s.n, p: s.p, q: s.q,
                                               family: s.family});
  const addSample = (data, beta, link, label) => {
    samples.push({data: plain(data), beta: Array.from(beta), link: {grid: Array.from(link.grid), values: Array.from(link.values)},
                  label, raw: {data, link}});
    return samples.length-1;
  };
  for (const [family, intercept, options] of [['continuous', null, {}], ['continuous', 0.1, {}], ['binary', null, {}],
                                              ['binary', -0.2, {}], ['cox', null, {}], ['cox', null, {ties: true}]]) {
    const {data, fit, link} = plsiSample(family, options), sample = addSample(data, fit.beta, link, 'pilot');
    for (const [adjust, m] of [['none', 6], ['scale', 6], ['spline', 6], ['spline', 10]])
      cases.push({sample, adjust, m, fit: {...fit, intercept}});
  }
  const linear = plsiSample('binary', {link: u => u}), line = {grid: linear.link.grid, values: linear.link.grid};
  const lineSample = addSample(linear.data, linear.beta, line, 'linear link');
  for (const adjust of ['scale', 'spline'])
    cases.push({sample: lineSample, adjust, m: 6, fit: {beta: linear.beta, gamma: linear.gamma, intercept: null}});
  for (const [family, settings] of [['continuous', {intercept: true}], ['binary', {}], ['cox', {}]]) {
    const data = simulate({n: 300, outcome: family, seed: 6}), fit = fitNeural(engine, data, {...settings, maxIter: 300}, 2);
    const handle = engine.importState(fit.state), {beta, gamma, intercept} = engine.coefficients(handle);
    const grid = sa.linkGrid(data.x, data.n, data.p, beta);
    const values = Float64Array.from(engine.link(handle, Float32Array.from(grid)));
    engine.destroy(handle);
    const sample = addSample(data, beta, {grid, values}, 'NeuralPLSI fit');
    for (const adjust of sa.ADJUSTMENTS)
      cases.push({sample, adjust, m: 6, fit: {beta: Array.from(beta), gamma: Array.from(gamma), intercept}});
  }
  const work = mkdtempSync(join(tmpdir(), 'nplsi-scale-adjusted-'));
  let py;
  try {
    writeFileSync(join(work, 'spec.json'), JSON.stringify({samples: samples.map(({raw, ...rest}) => rest),
      cases: cases.map(({sample, adjust, m, fit}) => ({sample, adjust, m, fit}))}));
    py = JSON.parse(runPython(scaleAdjustedPython, [join(work, 'spec.json')]));
  } finally {
    rmSync(work, {recursive: true, force: true});
  }
  const largest = (a, b) => {
    let abs = 0, rel = 0;
    for (let i = 0; i < b.length; ++i) { const d = Math.abs(a[i]-b[i]); abs = Math.max(abs, d); rel = Math.max(rel, d/Math.abs(b[i])); }
    return {abs, rel};
  };
  const close = (a, b, rtol, atol, label) => {
    assert.equal(a.length, b.length, label);
    for (let i = 0; i < b.length; ++i) assert.ok(Math.abs(a[i]-b[i]) <= atol+rtol*Math.abs(b[i]), `${label}[${i}]: ${a[i]} vs ${b[i]}`);
  };

  // The pieces, on Python's index values.
  samples.forEach((sample, k) => {
    const s = py.samples[k], {grid, values} = sample.raw.link, u = Float64Array.from(s.u);
    close(sa.splineKnots(u, 6), s.knots, 0, 0, `${sample.label} knots`);
    close(sa.splineBasis(u, 6), s.basis, 0, 1e-14, `${sample.label} spline basis`);
    const {value, slope} = sa.linkAt(u, grid, values);
    close(value, s.v, 1e-14, 1e-14, `${sample.label} link`);
    close(slope, s.r, 1e-12, 1e-12, `${sample.label} slope`);
    // The grid itself is the same wherever the index stays inside [-9.95, 9.95].
    if (sample.label === 'NeuralPLSI fit') assert.deepEqual(Array.from(grid), s.grid);
  });

  const worst = {};
  cases.forEach((c, k) => {
    const sample = samples[c.sample], js = sa.scaleAdjustedSandwich(sample.raw.data, c.fit, sample.raw.link, {adjust: c.adjust, m: c.m});
    const ref = py.results[k], label = `${sample.data.family} ${sample.label}, intercept ${c.fit.intercept}, ${c.adjust} m = ${c.m}`;
    const rtol = c.adjust === 'spline' ? 1e-4 : 1e-8, atol = 1e-12;
    const reported = 'intercept_hat' in ref;
    assert.equal('interceptHat' in js, reported, label);
    const estimates = [...js.betaHat, ...js.gammaHat, ...(reported ? [js.interceptHat] : [])];
    const expected = [...ref.beta_hat, ...ref.gamma_hat, ...(reported ? [ref.intercept_hat] : [])];
    const se = [...js.betaSe, ...js.gammaSe, ...(reported ? [js.interceptSe] : [])];
    const expectedSe = [...ref.beta_se, ...ref.gamma_se, ...(reported ? [ref.intercept_se] : [])];
    close(estimates, expected, rtol, atol, `${label}: estimates`);
    close(se, expectedSe, rtol, atol, `${label}: SEs`);
    close([...js.betaLb, ...js.gammaUb], [...ref.beta_lb, ...ref.gamma_ub], rtol, atol, `${label}: intervals`);
    const scale = Math.max(...ref.cov.map(Math.abs));
    close(js.cov, ref.cov, rtol, rtol*1e-3*scale, `${label}: covariance`);
    assert.deepEqual(js.directions, ref.directions, label);
    assert.deepEqual(js.dropped.map(d => d.name), ref.dropped, label);
    // The condition number with Python's tangent basis (it depends on the basis; the step does not).
    const same = sa.scaleAdjustedSandwich(sample.raw.data, c.fit, sample.raw.link,
                                          {adjust: c.adjust, m: c.m, tangent: () => Float64Array.from(py.samples[c.sample].tangent)});
    close([same.condScaled], [ref.cond_scaled], c.adjust === 'spline' ? 1e-2 : 1e-8, 0, `${label}: condition number`);
    close([...same.betaHat, ...same.betaSe], [...ref.beta_hat, ...ref.beta_se], rtol, atol, `${label}: Python's basis`);
    close([js.stepSeMax], [ref.step_se_max], rtol, atol, `${label}: step`);
    const key = `${sample.data.family} ${c.adjust}`, e = largest(estimates, expected), v = largest(se, expectedSe);
    const w = worst[key] ??= {cases: 0, estimate: {abs: 0, rel: 0}, se: {abs: 0, rel: 0}};
    ++w.cases;
    for (const [name, d] of [['estimate', e], ['se', v]]) for (const m of ['abs', 'rel']) w[name][m] = Math.max(w[name][m], d[m]);
  });
  for (const [key, w] of Object.entries(worst))
    console.log(`# ${key}: ${w.cases} cases; estimates max abs ${w.estimate.abs.toExponential(1)}, rel ${w.estimate.rel.toExponential(1)};` +
                ` SEs max abs ${w.se.abs.toExponential(1)}, rel ${w.se.rel.toExponential(1)}`);
});
