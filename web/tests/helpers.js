// Shared test setup: the built engine in web/dist and the checkout's Python.
import {existsSync} from 'node:fs';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';

export const web = fileURLToPath(new URL('..', import.meta.url));
export const root = fileURLToPath(new URL('../..', import.meta.url));
export const dist = fileURLToPath(new URL('../dist/', import.meta.url));

export async function loadBuiltEngine() {
  if (!existsSync(dist+'neuralplsi.wasm')) throw new Error('web/dist is missing: run web/build.sh first');
  const {loadEngine} = await import('../dist/engine.js');
  return loadEngine();
}

export const sameBytes = (a, b) =>
  a.length === b.length && Buffer.compare(Buffer.from(a.buffer, a.byteOffset, a.byteLength),
                                          Buffer.from(b.buffer, b.byteOffset, b.byteLength)) === 0;

// The first interpreter with the reference package's dependencies: $PYTHON, then
// python3, /usr/bin/python3 and python. Tests that need it are skipped without one.
const candidates = [process.env.PYTHON, 'python3', '/usr/bin/python3', 'python'].filter(Boolean);
export const python = candidates.find(exe => spawnSync(exe, ['-c', 'import numpy, pandas, scipy, sklearn, matplotlib'],
                                                      {stdio: 'ignore'}).status === 0) || null;
export const noPython = python ? false : 'needs a Python with numpy, pandas, scipy, scikit-learn and matplotlib';

export function runPython(code, args = [], options = {}) {
  const result = spawnSync(python, ['-c', code, ...args], {
    cwd: options.cwd || root, encoding: 'utf8', maxBuffer: 1 << 28,
    env: {...process.env, PYTHONPATH: root+'python', MPLBACKEND: 'Agg', ...options.env}});
  if (result.status !== 0) throw new Error(`Python failed:\n${result.stderr}`);
  return result.stdout;
}

// A PLSI sample for the scale-adjusted sandwich, from a seeded generator: four
// exposures, two confounders (one +-1), beta = (0.7, 0.5, -0.4, 0.3)/|.|,
// gamma = (0.8, -0.4) and g(u) = link(u); Cox outcomes are (time, event) pairs,
// with times rounded to tie when `ties`. Returns the data as scale_adjusted.js
// takes it, with a pilot fit near the truth (fit) and a pilot link that differs
// from 2.5 tanh(u) in scale, level and slope on numpy.linspace(-10, 10, 4001)
// (grid, values).
export function plsiSample(family, {n = 500, seed = 11, link = u => 2.5*Math.tanh(u), ties = false} = {}) {
  let state = seed >>> 0;
  const uniform = () => { state = (Math.imul(state, 1664525)+1013904223) >>> 0; return (state+0.5)/2**32; };
  const normal = () => Math.sqrt(-2*Math.log(uniform()))*Math.cos(2*Math.PI*uniform());
  const p = 4, q = 2, raw = [0.7, 0.5, -0.4, 0.3], norm = Math.hypot(...raw), beta = raw.map(v => v/norm), gamma = [0.8, -0.4];
  const x = new Float64Array(n*p), z = new Float64Array(n*q), y = new Float64Array(n*(family === 'cox' ? 2 : 1));
  for (let i = 0; i < n; ++i) {
    let u = 0;
    for (let j = 0; j < p; ++j) { x[i*p+j] = normal(); u += x[i*p+j]*beta[j]; }
    z[i*q] = normal(); z[i*q+1] = uniform() < 0.5 ? -1 : 1;
    const f = link(u)+z[i*q]*gamma[0]+z[i*q+1]*gamma[1];
    if (family === 'continuous') y[i] = f+normal();
    else if (family === 'binary') y[i] = uniform() < 1/(1+Math.exp(-f)) ? 1 : 0;
    else {
      const event = -Math.log(uniform())/Math.exp(f), censor = -3*Math.log(uniform());
      const time = Math.min(event, censor);
      y[2*i] = ties ? Math.round(time*10)/10+0.1 : time;
      y[2*i+1] = event <= censor ? 1 : 0;
    }
  }
  const grid = Float64Array.from({length: 4001}, (_, i) => i === 4000 ? 10 : -10+i*(20/4000));
  return {data: {x, z, y, n, p, q, family}, beta, gamma,
          fit: {beta: beta.map((v, j) => v+[0.03, -0.02, 0.01, 0.02][j]), gamma: gamma.map((v, j) => v+[0.05, -0.03][j]), intercept: null},
          link: {grid, values: grid.map(u => 1.1*2.5*Math.tanh(u)+0.05+0.02*u)}};
}
