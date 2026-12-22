// The scale-adjusted sandwich: intervals for beta and gamma that account for the
// estimation of the link. A port of python/neuralplsi/scale_adjusted.py
// (scale_adjusted_sandwich), for continuous, binary and Cox outcomes.
//
// After a fit, hold the fitted link g fixed and take a Fisher-scoring step in
// gamma (with the intercept, if the model has one) and in the tangent
// coordinates of beta on the unit sphere, together with directions that let the
// link itself adjust:
//
//   adjust 'none'    no extra direction: the link is held fixed
//   adjust 'scale'   v = g(u), the link's output scale, and j = u g'(u), its input scale
//   adjust 'spline'  v, j, the m cubic B-splines S_1..S_m of the index and
//                    r S_1..r S_m, r = g'(u), which let the scale adjustment vary
//                    along the index (m = 6 by default)
//
// with u = X beta the fitted index. With F the step's design (gamma, the p - 1
// tangent coordinates of beta, then the extra directions), s the score of the
// log-likelihood in the linear predictor and W its negative derivative,
// S = F's, A = F'WF, C = sum_i q_i q_i', Delta = A^-1 S and V = A^-1 C A^-1, at
// the fitted predictor; q_i is row i's centered score contribution (for Cox
// outcomes, Lin and Wei's score residual). The updated beta is
// (b + T Delta_t) / |b + T Delta_t|, and the covariance of (beta, gamma) is
// J V J', J the Jacobian of that map. The last r S_m column (j = sum_k
// greville_k r S_k) and, for Cox outcomes or with an intercept, the last S_m
// column (sum_k S_k = 1) are removed by construction; any other extra direction
// with relative residual information at most 1e-12 is dropped; the step fails
// when the information is singular or its unit-diagonal condition number
// exceeds 1e12. With adjust 'spline' and an intercept, the intercept is not
// separately identified and is not reported.
//
// Matrices are row-major arrays: x n x p, z n x q, y n values or, for Cox
// outcomes, n (time, event) pairs.
import {factor, solveWith} from './sandwich.js';
import {linspace} from './stats.js';

const DEGREE = 3;
export const ADJUSTMENTS = ['none', 'scale', 'spline'];
export const RANK_POLICY = {redundantRelativeInformation: 1e-12, conditionLimit: 1e12, largeStepSe: 3};
// The link is evaluated on 4,001 points over [-a, a], a = max(10, max|u| + 0.05),
// at float32-representable abscissae (the engine evaluates the link in float32).
export const GRID = {points: 4001, halfWidthMin: 10, margin: 0.05};

// The inputs cannot be scored, or the step's information is singular.
export class ScaleAdjustedError extends Error {
  constructor(message) { super(message); this.name = 'ScaleAdjustedError'; }
}

// ------------------------------------------------------------ numerical helpers

// The standard normal quantile: Wichura's AS241 (PPND16), as Python's NormalDist.inv_cdf.
export function normalQuantile(p) {
  const q = p-0.5;
  if (Math.abs(q) <= 0.425) {
    const r = 0.180625-q*q;
    const num = (((((((2.5090809287301226727e+3*r+3.3430575583588128105e+4)*r+6.7265770927008700853e+4)*r+
      4.5921953931549871457e+4)*r+1.3731693765509461125e+4)*r+1.9715909503065514427e+3)*r+
      1.3314166789178437745e+2)*r+3.3871328727963666080e+0)*q;
    const den = (((((((5.2264952788528545610e+3*r+2.8729085735721942674e+4)*r+3.9307895800092710610e+4)*r+
      2.1213794301586595867e+4)*r+5.3941960214247511077e+3)*r+6.8718700749205790830e+2)*r+
      4.2313330701600911252e+1)*r+1.0);
    return num/den;
  }
  let r = Math.sqrt(-Math.log(q <= 0 ? p : 1-p)), num, den;
  if (r <= 5) {
    r -= 1.6;
    num = (((((((7.7454501427834140764e-4*r+2.2723844989269184583e-2)*r+2.4178072517745061177e-1)*r+
      1.2704582524523683826e+0)*r+3.6478483247632046050e+0)*r+5.7694972214606914055e+0)*r+
      4.6303378461565452959e+0)*r+1.4234371107496835773e+0);
    den = (((((((1.0507500716444168432e-9*r+5.4759380849953449460e-4)*r+1.5198666563616457197e-2)*r+
      1.4810397642748007459e-1)*r+6.8976733498510000455e-1)*r+1.6763848301838038494e+0)*r+
      2.0531916266377588219e+0)*r+1.0);
  } else {
    r -= 5;
    num = (((((((2.0103343992922881326e-7*r+2.7115555687434875782e-5)*r+1.2426609473880784386e-3)*r+
      2.6532189526576123093e-2)*r+2.9656057182850489123e-1)*r+1.7848265399172913358e+0)*r+
      5.4637849111641143699e+0)*r+6.6579046435011037772e+0);
    den = (((((((2.0442631033899397856e-15*r+1.4215117583164458887e-7)*r+1.8463183175100546818e-5)*r+
      7.8686913114561326e-4)*r+1.4875361290850614853e-2)*r+1.3692988092273580531e-1)*r+
      5.9983220655588793769e-1)*r+1.0);
  }
  const x = num/den;
  return q < 0 ? -x : x;
}

// The eigenvalues of the symmetric k x k matrix M, by cyclic Jacobi rotations
// (accurate for the small eigenvalues of a unit-diagonal matrix), ascending.
export function symmetricEigenvalues(M, k) {
  const a = Float64Array.from(M);
  for (let sweep = 0; sweep < 100; ++sweep) {
    let rotated = false;
    for (let p = 0; p < k-1; ++p) for (let q = p+1; q < k; ++q) {
      const apq = a[p*k+q], app = a[p*k+p], aqq = a[q*k+q];
      if (apq === 0) continue;
      if (Math.abs(apq) <= 1e-18*Math.sqrt(Math.abs(app*aqq))) { a[p*k+q] = a[q*k+p] = 0; continue; }
      rotated = true;
      const theta = (aqq-app)/(2*apq);
      const t = Math.abs(theta) > 1e150 ? 1/(2*theta)
        : (theta >= 0 ? 1 : -1)/(Math.abs(theta)+Math.sqrt(1+theta*theta));
      const c = 1/Math.sqrt(1+t*t), s = t*c;
      for (let r = 0; r < k; ++r) {
        const arp = a[r*k+p], arq = a[r*k+q];
        a[r*k+p] = c*arp-s*arq; a[r*k+q] = s*arp+c*arq;
      }
      for (let r = 0; r < k; ++r) {
        const apr = a[p*k+r], aqr = a[q*k+r];
        a[p*k+r] = c*apr-s*aqr; a[q*k+r] = s*apr+c*aqr;
      }
      a[p*k+q] = a[q*k+p] = 0;
    }
    if (!rotated) break;
  }
  return Float64Array.from({length: k}, (_, i) => a[i*k+i]).sort();
}

// Cholesky factor L (lower, row-major) of the symmetric positive definite k x k M.
function cholesky(M, k) {
  const L = new Float64Array(k*k);
  for (let j = 0; j < k; ++j) {
    let d = M[j*k+j];
    for (let l = 0; l < j; ++l) d -= L[j*k+l]*L[j*k+l];
    if (!(d > 0)) throw new ScaleAdjustedError('indefinite information');
    const root = Math.sqrt(d);
    L[j*k+j] = root;
    for (let i = j+1; i < k; ++i) {
      let s = M[i*k+j];
      for (let l = 0; l < j; ++l) s -= L[i*k+l]*L[j*k+l];
      L[i*k+j] = s/root;
    }
  }
  return L;
}

// X = M^-1 B for B k x m, from M's Cholesky factor.
function choleskySolve(L, k, B, m) {
  const X = Float64Array.from(B);
  for (let j = 0; j < m; ++j) {
    for (let i = 0; i < k; ++i) {
      let s = X[i*m+j];
      for (let l = 0; l < i; ++l) s -= L[i*k+l]*X[l*m+j];
      X[i*m+j] = s/L[i*k+i];
    }
    for (let i = k-1; i >= 0; --i) {
      let s = X[i*m+j];
      for (let l = i+1; l < k; ++l) s -= L[l*k+i]*X[l*m+j];
      X[i*m+j] = s/L[i*k+i];
    }
  }
  return X;
}

// numpy.quantile(values, levels) with the default (linear) method.
export function quantiles(values, levels) {
  const sorted = Float64Array.from(values).sort(), n = sorted.length;
  return levels.map(level => {
    const index = (n-1)*level;
    let below = Math.floor(index), above = below+1;
    if (index >= n-1) below = above = n-1;
    else if (index < 0) below = above = 0;
    const a = sorted[below], b = sorted[above], t = index-Math.floor(index), diff = b-a;
    return t >= 0.5 ? b-diff*(1-t) : a+diff*t;
  });
}

// ------------------------------------------------------------ the spline basis

// The knot vector of splineBasis: the minimum and maximum of u, each four times,
// and m - 4 interior knots at the empirical quantiles k/(m-3), k = 1..m-4.
export function splineKnots(u, m) {
  if (!Number.isInteger(m) || m < DEGREE+1) throw new Error(`a cubic B-spline basis needs at least ${DEGREE+1} functions`);
  let lo = Infinity, hi = -Infinity;
  for (const v of u) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (!(hi > lo)) throw new ScaleAdjustedError('the index has no spread');
  const inner = quantiles(u, Array.from({length: m-DEGREE-1}, (_, k) => (k+1)/(m-DEGREE)));
  return Float64Array.from([lo, lo, lo, lo, ...inner, hi, hi, hi, hi]);
}

// The n x m cubic B-spline design matrix of u (rows sum to one), as
// scipy.interpolate.BSpline.design_matrix: the interval t[l] <= u < t[l+1], with
// l at most m - 1 so that the maximum of u is in the last one, then de Boor's
// recursion for the k + 1 functions that are nonzero there.
export function splineBasis(u, m, t = splineKnots(u, m)) {
  const n = u.length, k = DEGREE, B = new Float64Array(n*m), h = new Float64Array(k+1), hh = new Float64Array(k);
  for (let i = 0; i < n; ++i) {
    const x = u[i];
    let l = k;
    while (l < m-1 && x >= t[l+1]) ++l;
    h[0] = 1;
    for (let j = 1; j <= k; ++j) {
      for (let a = 0; a < j; ++a) hh[a] = h[a];
      h[0] = 0;
      for (let a = 1; a <= j; ++a) {
        const xb = t[l+a], xa = t[l+a-j];
        if (xb === xa) { h[a] = 0; continue; }
        const w = hh[a-1]/(xb-xa);
        h[a-1] += w*(xb-x);
        h[a] = w*(x-xa);
      }
    }
    for (let a = 0; a <= k; ++a) B[i*m+l-k+a] = h[a];
  }
  return B;
}

// The Greville abscissae of splineBasis: u = splineBasis(u, m) greville(u, m).
export function greville(u, m) {
  const t = splineKnots(u, m);
  return Float64Array.from({length: m}, (_, k) => (t[k+1]+t[k+2]+t[k+3])/3);
}

// ------------------------------------------------------------ the frozen link

// An orthonormal basis of the plane orthogonal to the unit vector b (p x (p-1),
// row-major): rows 2..p of the Householder reflection that LAPACK's SVD of the
// row b builds (dlarfg), the basis python/neuralplsi/scale_adjusted.py takes from
// numpy.linalg.svd with the usual LAPACK. The step does not depend on the basis;
// the scaled condition number does, slightly, and with this one it matches the
// Python package's.
export function tangentBasis(b) {
  const p = b.length, t = p-1, T = new Float64Array(p*t);
  let xnorm = 0;
  for (let j = 1; j < p; ++j) xnorm += b[j]*b[j];
  xnorm = Math.sqrt(xnorm);
  if (xnorm === 0) {
    for (let j = 1; j < p; ++j) T[j*t+j-1] = 1;
    return T;
  }
  const alpha = b[0], beta = -(alpha >= 0 ? 1 : -1)*Math.hypot(alpha, xnorm), tau = (beta-alpha)/beta;
  const v = Float64Array.from(b, (e, j) => j ? e/(alpha-beta) : 1);
  for (let i = 0; i < p; ++i) for (let j = 1; j < p; ++j) T[i*t+j-1] = (i === j ? 1 : 0)-tau*v[i]*v[j];
  return T;
}

// The grid on which a fitted link is evaluated for the step: numpy.linspace(-a, a,
// 4001) rounded to float32, a = max(10, max|X beta / |beta|| + 0.05).
export function linkGrid(x, n, p, beta) {
  let norm = 0;
  for (let j = 0; j < p; ++j) norm += beta[j]*beta[j];
  norm = Math.sqrt(norm);
  let largest = 0;
  for (let i = 0; i < n; ++i) {
    let v = 0;
    for (let j = 0; j < p; ++j) v += x[i*p+j]*(beta[j]/norm);
    largest = Math.max(largest, Math.abs(v));
  }
  const a = Math.max(GRID.halfWidthMin, largest+GRID.margin);
  return linspace(-a, a, GRID.points).map(Math.fround);
}

// numpy.gradient(values, grid): second-order differences inside (the uniform
// formula when every spacing is equal, else the non-uniform one) and one-sided
// first-order differences at the ends.
export function gradient(values, grid) {
  const n = grid.length, out = new Float64Array(n), dx = new Float64Array(n-1);
  for (let i = 0; i < n-1; ++i) dx[i] = grid[i+1]-grid[i];
  const uniform = dx.every(d => d === dx[0]);
  for (let i = 1; i < n-1; ++i) {
    if (uniform) { out[i] = (values[i+1]-values[i-1])/(2*dx[0]); continue; }
    const d1 = dx[i-1], d2 = dx[i];
    const a = -d2/(d1*(d1+d2)), b = (d2-d1)/(d1*d2), c = d1/(d2*(d1+d2));
    out[i] = a*values[i-1]+b*values[i]+c*values[i+1];
  }
  out[0] = (values[1]-values[0])/dx[0];
  out[n-1] = (values[n-1]-values[n-2])/dx[n-2];
  return out;
}

// numpy.interp(x, xp, fp) for x inside [xp[0], xp[-1]].
export function interp(x, xp, fp) {
  const n = xp.length, out = new Float64Array(x.length);
  for (let i = 0; i < x.length; ++i) {
    const v = x[i];
    let lo = 0, hi = n-1;
    if (v >= xp[n-1]) { out[i] = fp[n-1]; continue; }
    while (hi-lo > 1) { const mid = (lo+hi) >> 1; if (xp[mid] <= v) lo = mid; else hi = mid; }
    if (xp[lo] === v) { out[i] = fp[lo]; continue; }
    const slope = (fp[lo+1]-fp[lo])/(xp[lo+1]-xp[lo]);
    out[i] = slope*(v-xp[lo])+fp[lo];
  }
  return out;
}

// The fitted link and its slope at u, by linear interpolation of the values and
// of numpy.gradient(values, grid). Evaluation outside the grid is rejected.
export function linkAt(u, grid, values) {
  const n = grid.length;
  if (values.length !== n || n < 3) throw new ScaleAdjustedError('the link grid and its values must be matching vectors of length >= 3');
  if (![...grid, ...values].every(Number.isFinite)) throw new ScaleAdjustedError('the link grid and its values must be finite');
  for (let i = 1; i < n; ++i) if (!(grid[i] > grid[i-1])) throw new ScaleAdjustedError('the link grid must be strictly increasing');
  let lo = Infinity, hi = -Infinity;
  for (const v of u) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (lo < grid[0] || hi > grid[n-1])
    throw new ScaleAdjustedError(`index values [${lo.toPrecision(4)}, ${hi.toPrecision(4)}] fall outside the link grid ` +
                                 `[${grid[0].toPrecision(4)}, ${grid[n-1].toPrecision(4)}]`);
  return {value: interp(u, grid, values), slope: interp(u, grid, gradient(values, grid))};
}

// ------------------------------------------------------------ family terms

// Adds w_i f_i f_i' over the rows of F (n x k) to M; symmetric.
function crossProduct(F, n, k, w = null) {
  const M = new Float64Array(k*k);
  for (let i = 0; i < n; ++i) {
    const wi = w ? w[i] : 1, row = i*k;
    for (let a = 0; a < k; ++a) {
      const fa = wi*F[row+a];
      if (fa === 0) continue;
      for (let b = a; b < k; ++b) M[a*k+b] += fa*F[row+b];
    }
  }
  for (let a = 0; a < k; ++a) for (let b = a+1; b < k; ++b) M[b*k+a] = M[a*k+b];
  return M;
}

// Score F'e, and the cross products of the centered rows of F e.
function residualTerms(F, n, k, e) {
  const S = new Float64Array(k), G = new Float64Array(n*k), mean = new Float64Array(k);
  for (let i = 0; i < n; ++i) for (let a = 0; a < k; ++a) {
    const g = F[i*k+a]*e[i];
    G[i*k+a] = g; S[a] += g; mean[a] += g;
  }
  for (let a = 0; a < k; ++a) mean[a] /= n;
  for (let i = 0; i < n; ++i) for (let a = 0; a < k; ++a) G[i*k+a] -= mean[a];
  return {S, C: crossProduct(G, n, k)};
}

// Breslow partial-likelihood score, information and the outer products of Lin
// and Wei's score residuals. The risk set at a distinct time t is every row with
// time >= t (ties included). Columns are centered first, which changes nothing
// and keeps the information's two terms from cancelling.
function coxTerms(F, n, k, eta, y) {
  const order = Array.from({length: n}, (_, i) => i).sort((a, b) => y[2*b]-y[2*a]);
  const mean = new Float64Array(k);
  for (let i = 0; i < n; ++i) for (let a = 0; a < k; ++a) mean[a] += F[i*k+a];
  for (let a = 0; a < k; ++a) mean[a] /= n;
  let top = -Infinity;
  for (const v of eta) top = Math.max(top, v);
  const Fs = new Float64Array(n*k), r = new Float64Array(n), d = new Float64Array(n), group = new Int32Array(n);
  const ends = [];
  for (let i = 0; i < n; ++i) {
    const o = order[i];
    for (let a = 0; a < k; ++a) Fs[i*k+a] = F[o*k+a]-mean[a];
    r[i] = Math.exp(eta[o]-top);
    d[i] = y[2*o+1];
    if (i > 0 && y[2*o] !== y[2*order[i-1]]) ends.push(i-1);
    group[i] = ends.length;
  }
  ends.push(n-1);
  const G = ends.length, S0 = new Float64Array(G), S1 = new Float64Array(G*k), dg = new Float64Array(G);
  let s0 = 0;
  const s1 = new Float64Array(k);
  for (let i = 0, g = 0; i < n; ++i) {
    s0 += r[i];
    for (let a = 0; a < k; ++a) s1[a] += r[i]*Fs[i*k+a];
    dg[group[i]] += d[i];
    if (i === ends[g]) { S0[g] = s0; S1.set(s1, g*k); ++g; }
  }
  const mu = new Float64Array(G*k), c = new Float64Array(G);
  for (let g = 0; g < G; ++g) {
    if (!Number.isFinite(S0[g]) || (dg[g] > 0 && !(S0[g] > 0))) throw new ScaleAdjustedError('zero or non-finite risk-set denominator');
    for (let a = 0; a < k; ++a) mu[g*k+a] = S1[g*k+a]/S0[g];
    c[g] = dg[g] > 0 ? dg[g]/S0[g] : 0;
  }
  const S = new Float64Array(k);
  for (let i = 0; i < n; ++i) if (d[i]) for (let a = 0; a < k; ++a) S[a] += d[i]*Fs[i*k+a];
  for (let g = 0; g < G; ++g) for (let a = 0; a < k; ++a) S[a] -= dg[g]*mu[g*k+a];
  // cc[g] = sum_{h >= g} c[h] and cm[g] = sum_{h >= g} c[h] mu[h]: the later (smaller) times whose risk sets hold group g.
  const cc = new Float64Array(G), cm = new Float64Array(G*k);
  for (let g = G-1, acc = 0; g >= 0; --g) {
    cc[g] = acc += c[g];
    for (let a = 0; a < k; ++a) cm[g*k+a] = (g+1 < G ? cm[(g+1)*k+a] : 0)+c[g]*mu[g*k+a];
  }
  const weight = new Float64Array(n);
  for (let i = 0; i < n; ++i) weight[i] = r[i]*cc[group[i]];
  const A = crossProduct(Fs, n, k, weight), muTerm = crossProduct(mu, G, k, dg);
  for (let e = 0; e < k*k; ++e) A[e] -= muTerm[e];
  const Q = new Float64Array(n*k);
  for (let i = 0; i < n; ++i) {
    const g = group[i];
    for (let a = 0; a < k; ++a)
      Q[i*k+a] = d[i]*(Fs[i*k+a]-mu[g*k+a])-r[i]*(Fs[i*k+a]*cc[g]-cm[g*k+a]);
  }
  return {S, A, C: crossProduct(Q, n, k)};
}

// {S, A, C} of the step for an outcome family, at the linear predictor eta;
// F is n x k (row-major).
export function familyTerms(family, F, n, k, eta, y) {
  if (family === 'continuous') {
    const e = Float64Array.from(eta, (v, i) => y[i]-v);
    return {...residualTerms(F, n, k, e), A: crossProduct(F, n, k)};
  }
  if (family === 'binary') {
    const prob = Float64Array.from(eta, v => 1/(1+Math.exp(-v)));
    const e = Float64Array.from(prob, (v, i) => y[i]-v);
    return {...residualTerms(F, n, k, e), A: crossProduct(F, n, k, prob.map(v => v*(1-v)))};
  }
  if (family === 'cox') return coxTerms(F, n, k, eta, y);
  throw new ScaleAdjustedError(`unsupported family '${family}'`);
}

// ------------------------------------------------------------ the step

// The names of an adjustment's extra directions, in order, and those removed by
// construction: {names: [...], removed: [{name, reason}, ...]}.
export function extraDirections(adjust, family, m = 6, intercept = false) {
  if (adjust === 'none') return {names: [], removed: []};
  if (adjust === 'scale') return {names: ['v', 'j'], removed: []};
  if (adjust !== 'spline') throw new Error(`adjust must be one of ${ADJUSTMENTS.join(', ')}`);
  if (!Number.isInteger(m) || m < DEGREE+1) throw new Error(`m must be an integer >= ${DEGREE+1}`);
  let s = Array.from({length: m}, (_, k) => `s${k+1}`);
  const ds = Array.from({length: m}, (_, k) => `ds${k+1}`);
  const removed = [{name: ds[m-1], reason: 'redundant by construction (j = sum_k greville_k r S_k)'}];
  if (family === 'cox' || intercept) {
    removed.unshift({name: s[m-1], reason: family === 'cox'
      ? 'constant by construction (sum_k S_k = 1, zero after the risk-set centering)'
      : 'redundant by construction (sum_k S_k = 1, the intercept column)'});
    s = s.slice(0, -1);
  }
  return {names: ['v', 'j', ...s, ...ds.slice(0, -1)], removed};
}

// The submatrix of the k x k M on the given rows and columns.
const block = (M, k, rows, columns = rows) => {
  const out = new Float64Array(rows.length*columns.length);
  rows.forEach((i, a) => columns.forEach((j, b) => { out[a*columns.length+b] = M[i*k+j]; }));
  return out;
};

// Unit-diagonal scaling of a symmetric matrix: {s, scaled, eigenvalues}, or null.
function scaled(M, k) {
  const s = new Float64Array(k);
  for (let i = 0; i < k; ++i) {
    if (!(M[i*k+i] > 0)) return null;
    s[i] = 1/Math.sqrt(M[i*k+i]);
  }
  const Ms = new Float64Array(k*k);
  for (let i = 0; i < k; ++i) for (let j = 0; j < k; ++j) Ms[i*k+j] = M[i*k+j]*s[i]*s[j];
  const sym = Ms.map((v, e) => (v+Ms[(e%k)*k+Math.floor(e/k)])/2);
  return {s, scaled: sym, eigenvalues: symmetricEigenvalues(sym, k)};
}

// Keep the base columns and each extra column whose information, after
// projecting off the columns kept before it, is not negligible.
function selectColumns(A, K, nBase, nExtra, policy) {
  const tol = policy.redundantRelativeInformation, keep = Array.from({length: nBase}, (_, i) => i);
  const checked = scaled(block(A, K, keep), nBase);
  if (!checked || checked.eigenvalues[0] <= checked.eigenvalues[nBase-1]/policy.conditionLimit)
    throw new ScaleAdjustedError('the information of beta and gamma is singular or ill-conditioned');
  const dropped = [];
  for (let column = nBase; column < nBase+nExtra; ++column) {
    const a = A[column*K+column];
    if (!Number.isFinite(a) || a < 0) throw new ScaleAdjustedError('indefinite information in an extra direction');
    if (a === 0) { dropped.push({column, reason: 'zero column'}); continue; }
    const cross = keep.map(i => A[i*K+column]);
    let solved;
    try { solved = solveWith(factor(block(A, K, keep), keep.length), cross, 1); }
    catch { throw new ScaleAdjustedError('singular information'); }
    let projected = 0;
    for (let i = 0; i < keep.length; ++i) projected += cross[i]*solved[i];
    const rel = (a-projected)/a;
    if (rel <= tol) {
      dropped.push({column, reason: `redundant (relative residual information ${rel.toPrecision(3)} <= ${tol})`});
      continue;
    }
    keep.push(column);
  }
  return {keep, dropped};
}

function checkRows({x, z, y, n, p, q, family}) {
  if (!(n >= 1) || x.length !== n*p || z.length !== n*q || y.length !== n*(family === 'cox' ? 2 : 1))
    throw new ScaleAdjustedError('X, Z and y must have matching row counts');
  for (const a of [x, z, y]) for (const v of a) if (!Number.isFinite(v)) throw new ScaleAdjustedError('X, Z and y must be finite');
  if (family === 'binary') {
    let cases = 0;
    for (const v of y) {
      if (v !== 0 && v !== 1) throw new ScaleAdjustedError('binary outcomes must be coded 0/1');
      cases += v;
    }
    if (cases === 0 || cases === n) throw new ScaleAdjustedError('binary outcomes need both classes');
  } else if (family === 'cox') {
    let events = 0;
    for (let i = 0; i < n; ++i) {
      const e = y[2*i+1];
      if (e !== 0 && e !== 1) throw new ScaleAdjustedError('Cox events must be coded 0/1');
      events += e;
    }
    if (!events) throw new ScaleAdjustedError('Cox outcomes need at least one event');
  } else if (family !== 'continuous') throw new ScaleAdjustedError(`unsupported family '${family}'`);
}

// The scale-adjusted sandwich, from any fitted PLSI.
// data: {x, z, y, n, p, q, family}, the rows the model was fitted on.
// fit: {beta, gamma, intercept}: the fitted index weights (re-normalized here),
//   linear coefficients and intercept (null without one; Cox outcomes have none).
// link: {grid, values}: the fitted link g, without the intercept, on a strictly
//   increasing grid covering every index value.
// options: adjust ('none', 'scale' or 'spline'), m (cubic B-splines, 6), ci (0.95),
//   policy (RANK_POLICY overrides) and tangent (b -> an orthonormal p x (p-1)
//   basis of the plane orthogonal to b; any gives the same step).
// Returns the updated estimates (betaHat, gammaHat, and interceptHat when it is
// reported), their SEs and Wald intervals (betaSe, betaLb, betaUb, ...), the
// covariance cov of (beta, gamma[, intercept]) (shown x shown), the fitted
// values it started from (betaPilot, gammaPilot, interceptPilot) and diagnostics.
export function scaleAdjustedSandwich(data, fit, link, options = {}) {
  const {adjust = 'spline', m = 6, ci = 0.95, tangent = tangentBasis} = options;
  const policy = {...RANK_POLICY, ...options.policy};
  if (!(ci > 0 && ci < 1)) throw new Error('ci must lie strictly between zero and one');
  const {family, n, p, q: q0} = data, hasIntercept = fit.intercept !== null && fit.intercept !== undefined;
  if (hasIntercept && family === 'cox') throw new ScaleAdjustedError('a Cox partial likelihood has no intercept');
  const {names, removed} = extraDirections(adjust, family, m, hasIntercept);
  checkRows(data);
  if (fit.beta.length !== p || fit.gamma.length !== q0) throw new ScaleAdjustedError('beta and gamma must match the columns of X and Z');
  if (p < 2) throw new ScaleAdjustedError('the index needs at least two exposures');
  const {x, z, y} = data, q = q0+(hasIntercept ? 1 : 0);
  const gamma = Float64Array.from([...fit.gamma, ...(hasIntercept ? [fit.intercept] : [])]);
  let norm = 0;
  for (const v of fit.beta) norm += v*v;
  norm = Math.sqrt(norm);
  if (!(norm > 0)) throw new ScaleAdjustedError('the fitted beta is zero');
  const b = Float64Array.from(fit.beta, v => v/norm), t = p-1, T = Float64Array.from(tangent(b));
  const u = new Float64Array(n), eta = new Float64Array(n);
  for (let i = 0; i < n; ++i) { let v = 0; for (let j = 0; j < p; ++j) v += x[i*p+j]*b[j]; u[i] = v; }
  const {value: v, slope: r} = linkAt(u, link.grid, link.values);
  const zAt = (i, j) => j < q0 ? z[i*q0+j] : 1;
  for (let i = 0; i < n; ++i) { let s = v[i]; for (let j = 0; j < q; ++j) s += zAt(i, j)*gamma[j]; eta[i] = s; }

  // F: Z (and the intercept), r (X T), then the extra directions.
  const nBase = q+t, K = nBase+names.length, F = new Float64Array(n*K);
  const B = adjust === 'spline' ? splineBasis(u, m) : null;
  const extra = (name, i) => name === 'v' ? v[i] : name === 'j' ? u[i]*r[i] :
    name.startsWith('ds') ? r[i]*B[i*m+Number(name.slice(2))-1] : B[i*m+Number(name.slice(1))-1];
  for (let i = 0; i < n; ++i) {
    const row = i*K;
    for (let j = 0; j < q; ++j) F[row+j] = zAt(i, j);
    for (let c = 0; c < t; ++c) { let s = 0; for (let j = 0; j < p; ++j) s += x[i*p+j]*T[j*t+c]; F[row+q+c] = r[i]*s; }
    names.forEach((name, c) => { F[row+nBase+c] = extra(name, i); });
  }
  const {S, A, C} = familyTerms(family, F, n, K, eta, y);
  const {keep, dropped} = selectColumns(A, K, nBase, names.length, policy);

  const k = keep.length, Ak = block(A, K, keep), Ck = block(C, K, keep), Sk = Float64Array.from(keep, i => S[i]);
  const {s, scaled: As, eigenvalues} = scaled(Ak, k);
  if (eigenvalues[0] <= 0) throw new ScaleAdjustedError('indefinite information');
  const cond = eigenvalues[k-1]/eigenvalues[0];
  if (cond > policy.conditionLimit)
    throw new ScaleAdjustedError(`ill-conditioned information (scaled condition number ${cond.toPrecision(3)}); ` +
                                 "try adjust 'scale' or a smaller m");
  const L = cholesky(As, k);
  const delta = choleskySolve(L, k, Sk.map((v, i) => s[i]*v), 1).map((v, i) => s[i]*v);
  const diag = new Float64Array(k*k);
  for (let i = 0; i < k; ++i) diag[i*k+i] = s[i];
  const Ainv = choleskySolve(L, k, diag, k).map((v, e) => s[Math.floor(e/k)]*v);
  const AinvSym = Ainv.map((v, e) => (v+Ainv[(e%k)*k+Math.floor(e/k)])/2);
  // V = Ainv C Ainv'
  const CA = new Float64Array(k*k), V0 = new Float64Array(k*k);
  for (let i = 0; i < k; ++i) for (let j = 0; j < k; ++j) {
    let acc = 0; for (let l = 0; l < k; ++l) acc += Ck[i*k+l]*AinvSym[j*k+l];
    CA[i*k+j] = acc;
  }
  for (let i = 0; i < k; ++i) for (let j = 0; j < k; ++j) {
    let acc = 0; for (let l = 0; l < k; ++l) acc += AinvSym[i*k+l]*CA[l*k+j];
    V0[i*k+j] = acc;
  }
  const V = V0.map((val, e) => (val+V0[(e%k)*k+Math.floor(e/k)])/2);

  const gammaNew = gamma.map((g, j) => g+delta[j]), a = Float64Array.from(b);
  for (let j = 0; j < p; ++j) for (let c = 0; c < t; ++c) a[j] += T[j*t+c]*delta[q+c];
  let aNorm = 0;
  for (const e of a) aNorm += e*e;
  aNorm = Math.sqrt(aNorm);
  const betaNew = a.map(e => e/aNorm);
  // J: (p + q) x k; d beta / d t = (I - beta beta') T / |a|, d gamma / d gamma = I.
  const D = p+q, J = new Float64Array(D*k);
  for (let i = 0; i < p; ++i) for (let c = 0; c < t; ++c) {
    let acc = 0;
    for (let j = 0; j < p; ++j) acc += ((i === j ? 1 : 0)-betaNew[i]*betaNew[j])*T[j*t+c];
    J[i*k+q+c] = acc/aNorm;
  }
  for (let j = 0; j < q; ++j) J[(p+j)*k+j] = 1;
  const JV = new Float64Array(D*k), cov0 = new Float64Array(D*D);
  for (let i = 0; i < D; ++i) for (let j = 0; j < k; ++j) {
    let acc = 0; for (let l = 0; l < k; ++l) acc += J[i*k+l]*V[l*k+j];
    JV[i*k+j] = acc;
  }
  for (let i = 0; i < D; ++i) for (let j = 0; j < D; ++j) {
    let acc = 0; for (let l = 0; l < k; ++l) acc += JV[i*k+l]*J[j*k+l];
    cov0[i*D+j] = acc;
  }
  const cov = cov0.map((val, e) => (val+cov0[(e%D)*D+Math.floor(e/D)])/2);
  const se = Float64Array.from({length: D}, (_, i) => Math.sqrt(Math.max(cov[i*D+i], 0)));
  const estimate = Float64Array.from([...betaNew, ...gammaNew]), pilot = [...b, ...gamma];
  const zq = normalQuantile((1+ci)/2);
  let stepMax = null;
  estimate.forEach((e, i) => {
    const ratio = Math.abs(e-pilot[i])/se[i];
    if (Number.isFinite(ratio)) stepMax = Math.max(stepMax ?? ratio, ratio);
  });

  const retained = keep.slice(nBase).map(c => names[c-nBase]);
  const reportIntercept = hasIntercept && adjust !== 'spline', shown = p+q0+(reportIntercept ? 1 : 0);
  const out = {adjust, family, ci, n, betaPilot: b, gammaPilot: gamma.slice(0, q0),
               betaHat: betaNew, gammaHat: gammaNew.slice(0, q0), shown,
               cov: Float64Array.from({length: shown*shown}, (_, e) => cov[Math.floor(e/shown)*D+e%shown])};
  const blocks = [['beta', 0, p], ['gamma', p, p+q0]];
  if (hasIntercept) {
    out.interceptPilot = gamma[q-1];
    if (reportIntercept) { out.interceptHat = gammaNew[q-1]; blocks.push(['intercept', p+q0, p+q0+1]); }
  }
  for (const [name, from, to] of blocks) {
    const sub = se.slice(from, to), est = estimate.slice(from, to);
    out[`${name}Se`] = sub;
    out[`${name}Lb`] = est.map((e, i) => e-zq*sub[i]);
    out[`${name}Ub`] = est.map((e, i) => e+zq*sub[i]);
  }
  if (reportIntercept) for (const key of ['Se', 'Lb', 'Ub']) out[`intercept${key}`] = out[`intercept${key}`][0];
  const coef = Object.fromEntries(retained.map((name, i) => [name, delta[nBase+i]]));
  return Object.assign(out, {
    m: adjust === 'spline' ? m : null,
    directions: retained,
    directionCoef: coef,
    directionSe: Object.fromEntries(retained.map((name, i) => [name, Math.sqrt(Math.max(V[(nBase+i)*k+nBase+i], 0))])),
    outputScale: 'v' in coef ? 1+coef.v : null,
    inputScale: 'j' in coef ? coef.j : null,
    dropped: dropped.map(({column, reason}) => ({name: names[column-nBase], reason})),
    removedByConstruction: removed,
    condScaled: cond,
    stepSeMax: stepMax,
    largeStep: stepMax !== null && stepMax > policy.largeStepSe,
    signFlag: betaNew[0] <= 0 || b[0] <= 0,
  });
}
