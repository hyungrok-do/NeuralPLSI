import numpy as np
from scipy.stats import multivariate_normal, bernoulli, expon, norm, t

beta = np.array([1, 0.7, -0.5, 0.5, 0.3, -0.1, 0, 0])
beta = beta / np.linalg.norm(beta)
gamma = np.array([1, -0.5, 0.5])

def simulate_data(n, outcome='continuous', g_type='sigmoid', censoring_rate=0.3, seed=0, x_dist='normal'):
    # Preserve the historical RandomState draws without changing caller RNG state.
    rng = np.random.RandomState(seed)

    g_dict = {
        'linear': lambda x, a=1: a * x,
        'sigmoid': lambda x, a=2: (1 / (1 + np.exp(-a * x)) - 0.5) * 5,
        'threshold': lambda x: 2 * np.tanh(1.5 * np.maximum(x, 0)) + 0.1 * x,
    }
    if g_type not in g_dict:
        raise ValueError(f"Invalid g_type '{g_type}'. Choose from {list(g_dict.keys())}.")
    g_fn = g_dict[g_type]

    p = len(beta)
    Sigma = np.full((p, p), 0.3)
    np.fill_diagonal(Sigma, 1)

    U = multivariate_normal.rvs(mean=np.zeros(p), cov=Sigma, size=n, random_state=rng)
    if U.ndim == 1:
        U = U.reshape(-1, p)

    V = np.clip(norm.cdf(U), 1e-12, 1 - 1e-12)

    if x_dist == 'normal':
        X = U
    elif x_dist == 'uniform':
        X = 5 * V - 2.5
    elif x_dist == 't':
        X = t.ppf(V, df=5)
    elif x_dist == 'skewed':
        # Gaussian-copula standardized lognormal margins (sigma = 0.5, skewness about 1.75),
        # a transform of the same U: the random stream is unchanged.
        s = 0.5
        X = (np.exp(s * U) - np.exp(s**2 / 2)) / np.sqrt((np.exp(s**2) - 1) * np.exp(s**2))
    else:
        raise ValueError(f"Invalid x_dist '{x_dist}'. Choose 'normal', 'uniform', 't', or 'skewed'.")

    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    z3 = rng.binomial(1, 0.5, size=n) * 2 - 1
    Z = np.column_stack([z1, z2, z3])

    xb = X @ beta
    gxb = g_fn(xb)

    if outcome == 'continuous':
        y = gxb + Z @ gamma + rng.normal(size=n)
    elif outcome == 'binary':
        logits = gxb + Z @ gamma
        prob = 1 / (1 + np.exp(-logits))
        y = bernoulli.rvs(prob, random_state=rng)
    elif outcome == 'cox':
        lin_pred = gxb + Z @ gamma
        baseline_lambda = 1.0
        true_lambda = baseline_lambda * np.exp(lin_pred)
        T = expon.rvs(scale=1 / true_lambda, random_state=rng)
        C = expon.rvs(scale=np.median(1 / true_lambda) / censoring_rate, size=n, random_state=rng)
        time = np.minimum(T, C)
        event = (T <= C).astype(int)
        y = np.column_stack([time, event])
    else:
        raise ValueError(f"Invalid outcome '{outcome}'.")

    return X, Z, y, xb, gxb, g_fn
