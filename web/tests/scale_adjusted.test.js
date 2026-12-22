// The scale-adjusted sandwich of scale_adjusted.js: the spline basis, the link
// on its grid, the family terms, the step for every family and adjustment, its
// rank policy and intercept rules, and NeuralPLSI fits of the WebAssembly engine.
// python.test.js compares it with the Python package.
import test from 'node:test';
import assert from 'node:assert/strict';
import {loadBuiltEngine, plsiSample} from './helpers.js';
import {simulate} from '../src/data.js';

const sa = await import('../dist/scale_adjusted.js');
const {fitNeural, neuralScaleAdjusted, neuralArrays} = await import('../dist/models.js');
const {ADJUSTMENTS, RANK_POLICY, ScaleAdjustedError, scaleAdjustedSandwich: step} = sa;
const engine = await loadBuiltEngine();
const FAMILIES = ['continuous', 'binary', 'cox'];
const Z975 = sa.normalQuantile(0.975);

const close = (actual, expected, {rtol = 0, atol = 0} = {}, label = '') => {
  assert.equal(actual.length, expected.length, `${label}: lengths`);
  for (let i = 0; i < actual.length; ++i)
    assert.ok(Math.abs(actual[i]-expected[i]) <= atol+rtol*Math.abs(expected[i]),
              `${label}[${i}]: ${actual[i]} vs ${expected[i]}`);
};

// Sorted and spread values, with the maximum last.
const spread = (n, seed) => Float64Array.from({length: n}, (_, i) => 1.3*Math.sin(seed+i*1.7)+0.4*Math.cos(i*i*0.013));

// ------------------------------------------------------------ helpers

// Python's NormalDist().inv_cdf(0.975) (its C version can differ in the last bit).
test('normal quantiles are those of Python\'s NormalDist', () => {
  assert.ok(Math.abs(Z975-1.959963984540054) <= 1e-15, `${Z975}`);
  assert.equal(sa.normalQuantile(0.5), 0);
  assert.ok(Math.abs(sa.normalQuantile(1e-12)+7.034483825301132) <= 1e-14);
  for (const p of [0.01, 0.2, 0.4, 0.9, 0.995])
    assert.ok(Math.abs(sa.normalQuantile(p)+sa.normalQuantile(1-p)) <= 1e-12*Math.abs(sa.normalQuantile(p)), `${p}`);
  assert.ok(Math.abs(sa.normalQuantile(0.995)-2.5758293035489004) < 1e-15);
});

test('symmetric eigenvalues by Jacobi rotations, also with a condition number of 1e11', () => {
  // Q diag(d) Q' for a Householder Q.
  const d = [1e-11, 0.003, 0.5, 1, 2.75], k = d.length, v = [0.3, -0.5, 0.2, 0.7, 0.1], vv = v.reduce((s, e) => s+e*e, 0);
  const Q = Array.from({length: k*k}, (_, e) => (Math.floor(e/k) === e%k ? 1 : 0)-2*v[Math.floor(e/k)]*v[e%k]/vv);
  const M = Array.from({length: k*k}, (_, e) => d.reduce((s, dj, j) => s+Q[Math.floor(e/k)*k+j]*dj*Q[(e%k)*k+j], 0));
  close(sa.symmetricEigenvalues(M, k), d, {atol: 1e-15}, 'eigenvalues');
});

test('the spline basis sums to one, also at the maximum, with knots at the quantiles', () => {
  for (const m of [4, 6, 10]) {
    const u = spread(3000, m), n = u.length, B = sa.splineBasis(u, m), t = sa.splineKnots(u, m), g = sa.greville(u, m);
    const lo = Math.min(...u), hi = Math.max(...u), at = u.indexOf(hi);
    assert.equal(t.length, m+4);
    assert.deepEqual([...t.slice(0, 4), ...t.slice(-4)], [lo, lo, lo, lo, hi, hi, hi, hi]);
    for (let i = 0; i < n; ++i) {
      let sum = 0, fit = 0;
      for (let k = 0; k < m; ++k) { sum += B[i*m+k]; fit += B[i*m+k]*g[k]; assert.ok(B[i*m+k] >= 0); }
      assert.ok(Math.abs(sum-1) <= 1e-12, `row ${i} sums to ${sum}`);
      assert.ok(Math.abs(fit-u[i]) <= 1e-12, `row ${i}: Greville abscissae give ${fit} for ${u[i]}`);
    }
    // At the maximum the last function is one.
    assert.equal(B[at*m+m-1], 1);
    const sorted = [...u].sort((a, b) => a-b);
    for (let k = 1; k <= m-4; ++k) {
      const index = (n-1)*k/(m-3), below = Math.floor(index), w = index-below;
      assert.ok(Math.abs(t[3+k]-(sorted[below]*(1-w)+sorted[below+1]*w)) <= 1e-14);
    }
  }
  // numpy.quantile's linear method on a small sample.
  close(sa.quantiles([3, 1, 4, 1, 5, 9, 2, 6], [1/3, 2/3, 0, 1]), [2+1/3, 5-1/3, 1, 9], {atol: 1e-15}, 'quantiles');
  assert.throws(() => sa.splineKnots(spread(20, 1), 3), /at least 4/);
  assert.throws(() => sa.splineKnots(new Float64Array(10).fill(2), 6), ScaleAdjustedError);
});

test('numpy.gradient and numpy.interp on a grid', () => {
  // Second-order differences are exact for a quadratic inside a non-uniform grid.
  const grid = [0, 0.1, 0.35, 0.5, 1.2, 1.3, 2], f = grid.map(x => 3*x*x-x+2), slope = sa.gradient(f, grid);
  close(slope.slice(1, -1), grid.slice(1, -1).map(x => 6*x-1), {atol: 1e-12}, 'inside');
  close([slope[0], slope[6]], [(f[1]-f[0])/0.1, (f[6]-f[5])/0.7], {atol: 1e-12}, 'ends');
  // The uniform formula on a uniform grid.
  close(sa.gradient([1, 4, 9, 16], [1, 2, 3, 4]), [3, 4, 6, 7], {}, 'uniform');
  close(sa.interp([0, 0.05, 0.35, 1.25, 2], grid, f), [2, 0.5*(f[0]+f[1]), f[2], 0.5*(f[4]+f[5]), f[6]], {atol: 1e-12}, 'interp');
  const {value, slope: r} = sa.linkAt(Float64Array.of(0.35), grid, f);
  assert.deepEqual([value[0], r[0]], [f[2], slope[2]]);
  assert.throws(() => sa.linkAt(Float64Array.of(2.5), grid, f), /outside the link grid/);
  assert.throws(() => sa.linkAt(Float64Array.of(1), [...grid].reverse(), f), /strictly increasing/);
});

test('the link grid covers the index at float32 abscissae, at least over [-10, 10]', () => {
  const {data: {x, n, p}} = plsiSample('continuous', {n: 300});
  const beta = [3, 2, -1, 0.5], wide = x.map(v => 4*v), grid = sa.linkGrid(wide, n, p, beta), norm = Math.hypot(...beta);
  const u = Array.from({length: n}, (_, i) => beta.reduce((s, b, j) => s+wide[i*p+j]*b/norm, 0));
  assert.equal(grid.length, 4001);
  assert.ok(grid[0] < Math.min(...u) && grid[4000] > Math.max(...u) && grid[0] === -grid[4000]);
  assert.ok(grid.every(v => Math.fround(v) === v));
  assert.equal(sa.linkGrid(x.map(v => v/100), n, p, beta)[4000], 10);
});

test('the tangent basis is orthonormal and orthogonal to beta', () => {
  for (const raw of [[0.7, 0.5, -0.4, 0.3], [-0.2, 0.9, 0.1], [1, 0, 0], [-1, 0, 0, 0], [0, 0.6, 0.8]]) {
    const norm = Math.hypot(...raw), b = raw.map(v => v/norm), p = b.length, t = p-1, T = sa.tangentBasis(b);
    for (let c = 0; c < t; ++c) {
      assert.ok(Math.abs(b.reduce((s, v, j) => s+v*T[j*t+c], 0)) < 1e-15);
      for (let e = 0; e < t; ++e)
        assert.ok(Math.abs(b.reduce((s, _, j) => s+T[j*t+c]*T[j*t+e], 0)-(c === e ? 1 : 0)) < 1e-15);
    }
  }
});

// ------------------------------------------------------------ family terms

const LOGLIK = {
  continuous: (lin, y) => -0.5*lin.reduce((s, v, i) => s+(y[i]-v)**2, 0),
  binary: (lin, y) => lin.reduce((s, v, i) => s+y[i]*v-Math.log1p(Math.exp(v)), 0),
  // Breslow: ties share the full risk set, time >= t.
  cox: (lin, y) => lin.reduce((s, v, i) => y[2*i+1] ? s+v-Math.log(lin.reduce((r, w, l) => r+(y[2*l] >= y[2*i] ? Math.exp(w) : 0), 0)) : s, 0),
};

for (const family of FAMILIES) {
  test(`${family}: the score and information are derivatives of the log-likelihood`, () => {
    const {data: {z, y}} = plsiSample(family, {n: 60, ties: true}), n = 60, k = 5;
    let state = 7;
    const noise = () => { state = (Math.imul(state, 1103515245)+12345) >>> 0; return state/2**32-0.5; };
    const F = Float64Array.from({length: n*k}, (_, e) => e%k < 2 ? z[Math.floor(e/k)*2+e%k] : 2*noise());
    const eta = Float64Array.from({length: n}, () => 0.6*noise());
    const {S, A, C} = sa.familyTerms(family, F, n, k, eta, y);
    const loglik = theta => LOGLIK[family](Array.from(eta, (v, i) => v+theta.reduce((s, th, a) => s+F[i*k+a]*th, 0)), y);
    const unit = (a, h) => Array.from({length: k}, (_, b) => b === a ? h : 0);
    const grad = (shift, h) => Array.from({length: k}, (_, a) =>
      (loglik(unit(a, h).map((v, b) => v+shift[b]))-loglik(unit(a, -h).map((v, b) => v+shift[b])))/(2*h));
    close(S, grad(new Array(k).fill(0), 1e-6), {rtol: 1e-6, atol: 1e-7}, 'score');
    for (let a = 0; a < k; ++a) {
      const up = grad(unit(a, 1e-4), 1e-4), down = grad(unit(a, -1e-4), 1e-4);
      close(Array.from({length: k}, (_, b) => A[a*k+b]), up.map((v, b) => -(v-down[b])/2e-4), {rtol: 1e-4, atol: 1e-5}, `information row ${a}`);
    }
    for (let a = 0; a < k; ++a) for (let b = 0; b < k; ++b) assert.equal(A[a*k+b], A[b*k+a]);
    assert.ok(sa.symmetricEigenvalues(C, k)[0] > -1e-10);
    if (family === 'cox') {
      // A constant shift of the predictor changes nothing.
      const shifted = sa.familyTerms(family, F, n, k, eta.map(v => v+3.7), y);
      for (const key of ['S', 'A', 'C']) close(shifted[key], {S, A, C}[key], {rtol: 1e-10, atol: 1e-12}, key);
    }
  });
}

// ------------------------------------------------------------ the step

test('the extra directions and the columns removed by construction', () => {
  assert.deepEqual(sa.extraDirections('none', 'binary'), {names: [], removed: []});
  assert.deepEqual(sa.extraDirections('scale', 'cox').names, ['v', 'j']);
  const {names, removed} = sa.extraDirections('spline', 'continuous', 6);
  assert.deepEqual(names, ['v', 'j', 's1', 's2', 's3', 's4', 's5', 's6', 'ds1', 'ds2', 'ds3', 'ds4', 'ds5']);
  assert.deepEqual(removed.map(r => r.name), ['ds6']);
  for (const [family, intercept] of [['cox', false], ['binary', true]]) {
    const d = sa.extraDirections('spline', family, 6, intercept);
    assert.deepEqual(d.names, ['v', 'j', 's1', 's2', 's3', 's4', 's5', 'ds1', 'ds2', 'ds3', 'ds4', 'ds5']);
    assert.deepEqual(d.removed.map(r => r.name), ['s6', 'ds6']);
  }
  for (const bad of [3, 6.5, true]) assert.throws(() => sa.extraDirections('spline', 'continuous', bad), /m must be an integer/);
  assert.throws(() => sa.extraDirections('full', 'continuous'), /adjust must be one of/);
});

for (const [family, intercept] of [['continuous', null], ['continuous', 0.1], ['binary', null], ['binary', -0.2], ['cox', null]]) {
  test(`${family}${intercept === null ? '' : ' with an intercept'}: every adjustment gives updated estimates, SEs and intervals`, () => {
    const {data, fit, link} = plsiSample(family);
    const {p, q} = data;
    for (const adjust of ADJUSTMENTS) {
      const out = step(data, {...fit, intercept}, link, {adjust});
      const norm = Math.hypot(...fit.beta), reported = intercept !== null && adjust !== 'spline', D = p+q+(reported ? 1 : 0);
      close(out.betaPilot, fit.beta.map(v => v/norm), {rtol: 1e-15}, 'pilot');
      assert.ok(Math.abs(Math.hypot(...out.betaHat)-1) < 1e-14);
      assert.deepEqual([out.betaHat.length, out.betaSe.length, out.gammaHat.length, out.gammaSe.length, out.shown], [p, p, q, q, D]);
      assert.equal('interceptHat' in out, reported);
      assert.equal('interceptSe' in out, reported);
      assert.equal(out.interceptPilot, intercept === null ? undefined : intercept);
      const se = [...out.betaSe, ...out.gammaSe, ...(reported ? [out.interceptSe] : [])];
      assert.ok(se.every(v => Number.isFinite(v) && v > 0));
      close(se, Array.from({length: D}, (_, i) => Math.sqrt(out.cov[i*D+i])), {rtol: 1e-15}, 'cov');
      close(out.betaLb, Array.from(out.betaHat, (v, i) => v-Z975*out.betaSe[i]), {rtol: 1e-15, atol: 1e-16}, 'lower');
      close(out.gammaUb, Array.from(out.gammaHat, (v, i) => v+Z975*out.gammaSe[i]), {rtol: 1e-15}, 'upper');
      // The covariance of the unit vector beta has no radial component.
      const largest = Math.max(...out.cov.map(Math.abs));
      for (let i = 0; i < p; ++i)
        assert.ok(Math.abs(out.betaHat.reduce((s, b, j) => s+out.cov[i*D+j]*b, 0)) <= 1e-12*largest);
      const expected = {none: [], scale: ['v', 'j']}[adjust];
      if (expected) assert.deepEqual(out.directions, expected);
      else {
        assert.deepEqual(out.directions.slice(0, 2), ['v', 'j']);
        assert.equal(out.directions.length, 12+(intercept === null && family !== 'cox' ? 1 : 0));
        assert.equal(out.m, 6);
      }
      if (adjust !== 'none') assert.equal(out.outputScale, 1+out.directionCoef.v);
      assert.equal(out.largeStep, out.stepSeMax > RANK_POLICY.largeStepSe);
      assert.equal(out.signFlag, false);
      assert.ok(out.condScaled >= 1 && out.condScaled < RANK_POLICY.conditionLimit);
    }
  });
}

for (const family of FAMILIES) {
  test(`${family}: the step does not depend on the tangent basis`, () => {
    const {data, fit, link} = plsiSample(family, {n: 400, seed: 3});
    // The basis rotated by an orthogonal 3 x 3 matrix (a Householder reflection).
    const v = [0.4, -0.7, 0.3], vv = v.reduce((s, e) => s+e*e, 0);
    const rotated = b => {
      const T = sa.tangentBasis(b), out = new Float64Array(T.length);
      for (let i = 0; i < 4; ++i) for (let c = 0; c < 3; ++c)
        for (let e = 0; e < 3; ++e) out[i*3+c] += T[i*3+e]*((e === c ? 1 : 0)-2*v[e]*v[c]/vv);
      return out;
    };
    for (const adjust of ADJUSTMENTS) {
      const base = step(data, fit, link, {adjust}), other = step(data, fit, link, {adjust, tangent: rotated});
      close(other.betaHat, base.betaHat, {rtol: 1e-8, atol: 1e-11}, `${adjust} beta`);
      close(other.gammaHat, base.gammaHat, {rtol: 1e-8, atol: 1e-11}, `${adjust} gamma`);
      const scale = Math.max(...base.cov.map(Math.abs));
      close(other.cov, base.cov, {rtol: 1e-5, atol: 1e-7*scale}, `${adjust} cov`);
      assert.deepEqual(other.directions, base.directions);
    }
  });
}

test('the rank policy: a linear link drops the duplicate directions', () => {
  // With g(u) = u the input scale u g'(u) is the output scale g(u), and r S_k = S_k.
  const {data, beta, gamma} = plsiSample('binary', {link: u => u});
  const grid = Float64Array.from({length: 4001}, (_, i) => i === 4000 ? 10 : -10+i*0.005);
  const scale = step(data, {beta, gamma, intercept: null}, {grid, values: grid}, {adjust: 'scale'});
  assert.deepEqual([scale.directions, scale.dropped.map(d => d.name), scale.inputScale], [['v'], ['j'], null]);
  assert.match(scale.dropped[0].reason, /^redundant \(relative residual information .* <= 1e-12\)$/);
  const spline = step(data, {beta, gamma, intercept: null}, {grid, values: grid}, {adjust: 'spline'});
  assert.deepEqual(spline.dropped.map(d => d.name), ['j', 's6', 'ds1', 'ds2', 'ds3', 'ds4', 'ds5']);
  assert.deepEqual(spline.directions, ['v', 's1', 's2', 's3', 's4', 's5']);
});

test('the rank policy: singular or ill-conditioned information fails', () => {
  const {data, fit, link} = plsiSample('binary', {n: 300});
  const twin = {...data, z: Float64Array.from(data.z, (v, e) => data.z[e-e%2])};
  assert.throws(() => step(twin, fit, link), /singular or ill-conditioned/);
  // The spline terms' information has a scaled condition number near 1e9.
  assert.throws(() => step(data, fit, link, {policy: {conditionLimit: 1e6}}), /ill-conditioned information \(scaled condition number/);
  assert.ok(step(data, fit, link, {adjust: 'scale', policy: {conditionLimit: 1e6}}).condScaled < 1e6);
});

test('the intercept: reported without the spline terms, never for Cox', () => {
  const {data, fit, link} = plsiSample('continuous');
  const scale = step(data, {...fit, intercept: 0.1}, link, {adjust: 'scale'});
  assert.ok(Number.isFinite(scale.interceptHat) && scale.interceptSe > 0 && scale.shown === 7);
  assert.equal(scale.interceptLb, scale.interceptHat-Z975*scale.interceptSe);
  const spline = step(data, {...fit, intercept: 0.1}, link);
  assert.deepEqual([spline.adjust, 'interceptHat' in spline, spline.interceptPilot, spline.shown], ['spline', false, 0.1, 6]);
  assert.deepEqual(spline.removedByConstruction.map(r => r.name), ['s6', 'ds6']);
  // The intercept column replaces the constant sum of the splines; without it all six stay.
  assert.equal(step(data, fit, link).directions.filter(d => /^s\d/.test(d)).length, 6);
  const cox = plsiSample('cox');
  assert.throws(() => step(cox.data, {...cox.fit, intercept: 0}, cox.link), /no intercept/);
});

test('the unadjusted step from the maximizer stays put', () => {
  const {data, beta, gamma, link: pilot} = plsiSample('continuous', {n: 400, seed: 5});
  const link = {grid: pilot.grid, values: pilot.grid.map(u => 2.5*Math.tanh(u))};
  let fit = {beta, gamma, intercept: null};
  for (let k = 0; k < 25; ++k) {
    const out = step(data, fit, link, {adjust: 'none'});
    fit = {beta: Array.from(out.betaHat), gamma: Array.from(out.gammaHat), intercept: null};
  }
  const again = step(data, fit, link, {adjust: 'none'});
  close(again.betaHat, fit.beta, {atol: 1e-9}, 'beta');
  close(again.gammaHat, fit.gamma, {atol: 1e-9}, 'gamma');
});

test('invalid inputs are rejected', () => {
  const {data, fit, link} = plsiSample('binary', {n: 200});
  const reversed = {grid: [...link.grid].reverse(), values: link.values};
  assert.throws(() => step(data, fit, reversed), ScaleAdjustedError);
  const narrow = {grid: link.grid.slice(1500, 2500), values: link.values.slice(1500, 2500)};
  assert.throws(() => step({...data, x: data.x.map(v => 10*v)}, fit, narrow), /outside the link grid/);
  assert.throws(() => step({...data, y: new Float64Array(200)}, fit, link), /both classes/);
  assert.throws(() => step({...data, y: data.y.map(v => 2*v)}, fit, link), /coded 0\/1/);
  assert.throws(() => step(data, {...fit, beta: fit.beta.slice(0, 3)}, link), /match the columns/);
  assert.throws(() => step(data, fit, link, {ci: 1}), /ci must lie/);
  assert.throws(() => step(data, fit, link, {adjust: 'bootstrap'}), /adjust must be one of/);
  const cox = plsiSample('cox', {n: 200});
  assert.throws(() => step({...cox.data, y: cox.data.y.map((v, e) => e%2 ? 0 : v)}, cox.fit, cox.link), /at least one event/);
  assert.throws(() => step(cox.data, {...cox.fit, intercept: 0}, cox.link), /no intercept/);
});

// ------------------------------------------------------------ NeuralPLSI fits of the engine

for (const [family, settings] of [['continuous', {intercept: true}], ['binary', {}], ['cox', {}]]) {
  test(`NeuralPLSI ${family}: the adjusted sandwich of a fitted model, its link on the grid`, () => {
    const data = simulate({n: 300, outcome: family, seed: 6});
    const fit = fitNeural(engine, data, {...settings, maxIter: 300}, 2);
    const handle = engine.importState(fit.state), {x, z} = neuralArrays(data);
    try {
      const {beta, gamma, intercept} = engine.coefficients(handle);
      const grid = sa.linkGrid(data.x, data.n, data.p, beta);
      const values = Float64Array.from(engine.link(handle, Float32Array.from(grid)));
      // The link excludes the intercept: g(u) + Z gamma + intercept is the engine's linear predictor.
      const norm = Math.hypot(...beta), u = Float64Array.from({length: data.n}, (_, i) =>
        beta.reduce((s, b, j) => s+data.x[i*data.p+j]*b/norm, 0));
      const g = sa.linkAt(u, grid, values).value, predictor = engine.predict(handle, x, z, data.n, 0);
      const scale = Math.max(...predictor.map(Math.abs));
      for (let i = 0; i < data.n; ++i) {
        const f = g[i]+(intercept ?? 0)+gamma.reduce((s, c, j) => s+data.z[i*data.q+j]*c, 0);
        assert.ok(Math.abs(f-predictor[i]) <= 1e-4*scale, `row ${i}: ${f} vs ${predictor[i]}`);
      }
      for (const adjust of ADJUSTMENTS) {
        const out = neuralScaleAdjusted(engine, fit.state, data, {adjust});
        const direct = step(data, {beta, gamma, intercept}, {grid, values}, {adjust});
        for (const key of ['betaHat', 'gammaHat', 'betaSe', 'gammaSe', 'cov']) assert.deepEqual(out[key], direct[key]);
        assert.ok([...out.betaSe, ...out.gammaSe].every(v => v > 0 && v < 1));
        assert.equal('interceptSe' in out, Boolean(settings.intercept) && adjust !== 'spline');
      }
    } finally {
      engine.destroy(handle);
    }
    // The model is not changed.
    const again = engine.importState(fit.state);
    assert.deepEqual(Array.from(engine.coefficients(again).beta), fit.beta);
    engine.destroy(again);
  });
}
