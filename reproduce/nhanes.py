import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import sys
import os
import matplotlib.pyplot as plt
import time

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(root_dir, 'python') not in sys.path:
    sys.path.insert(0, os.path.join(root_dir, 'python'))

from neuralplsi import NeuralPLSI

def main():
    os.makedirs('output/nhanes', exist_ok=True)

    csv_path = r"NHANES/12940_2020_644_MOESM2_ESM.csv"
    nhanes = pd.read_csv(csv_path)

    sex_map = {1: "Male", 2: "Female"}
    race_map = {
        1: "Non-Hispanic White",
        2: "Non-Hispanic Black",
        3: "Mexican American",
        4: "Other Race - Including Multi-Racial",
        5: "Other Hispanic",
    }

    nhanes["SEX"] = nhanes["sex"].map(sex_map).astype("category")
    nhanes["RACE"] = nhanes["race"].map(race_map).astype("category")

    exposure_cols = nhanes.columns[2:24].tolist()

    no_log_name = "a5.Retinol"

    df = nhanes.copy()

    def zscore(s: pd.Series) -> pd.Series:
        scaler = StandardScaler()
        arr = s.to_numpy().reshape(-1, 1)
        mask = np.isfinite(arr[:, 0])
        out = np.full_like(arr, np.nan, dtype=float)
        if mask.sum() > 0:
            out[mask, 0] = scaler.fit_transform(arr[mask]).flatten()
        return pd.Series(out[:, 0], index=s.index)

    for col in exposure_cols:
        new_col = f"normed_{col}"
        if col == no_log_name:
            df[new_col] = zscore(df[col].astype(float))
        else:
            vals = pd.to_numeric(df[col], errors="coerce")
            vals = vals.where(vals > 0, np.nan)
            df[new_col] = zscore(np.log(vals))

    normed_exposure_cols = [f"normed_{c}" for c in exposure_cols]

    y_raw = pd.to_numeric(df["triglyceride"], errors="coerce")
    y_log = y_raw.where(y_raw > 0, np.nan)
    df["normed_triglyceride"] = zscore(np.log(y_log))

    exposures = normed_exposure_cols

    for k in range(2, 6):
        df[f"race{k-1}"] = (df["race"] == k).astype(int)

    covariates = ["age", "sex", "race1", "race2", "race3", "race4"]

    y_name = "normed_triglyceride"
    y = df[y_name].values

    exposures_pick = [
        "normed_a7.a.Tocopherol",
        "normed_a6.g.tocopherol",
        "normed_a3.Retinyl.palmitate",
        "normed_a5.Retinol",
        "normed_a20.3.3.4.4.5.pncb",
        "normed_a17.PCB194",
        "normed_a22.2.3.4.6.7.8.hxcdf",
        "normed_a1.trans.b.carotene"
    ]

    valid = (np.isfinite(df[exposures_pick+covariates+[y_name]].to_numpy(dtype=float)).all(axis=1)
             & df['race'].isin(range(1, 6)).to_numpy() & df['sex'].isin([1, 2]).to_numpy())
    print(f"Using {valid.sum()} complete observations; excluded {(~valid).sum()} rows")
    df = df.loc[valid].copy()
    y = df[y_name].to_numpy(dtype=float)
    x = df[exposures_pick].copy().values

    z = df[covariates].copy().values
    z[:, 1] = z[:, 1] - 1

    # ELU, as in the simulations that fixed the default L2 penalty.
    model = NeuralPLSI(family='continuous', add_intercept=True, activation='ELU')
    model.fit(x, z, y)

    index = x @ model.beta
    g_grid = np.linspace(index.min(), index.max(), 1000)
    g_fn_pred = model.g_function(g_grid)

    # Bootstrap Inference
    n_bootstrap = 1000
    print(f"Running Bootstrap Inference (n={n_bootstrap})...")
    t_start_boot = time.time()
    boot_res = model.inference_bootstrap(x, z, y, n_samples=n_bootstrap, g_grid=g_grid, n_jobs='auto')
    t_boot = time.time() - t_start_boot
    print(f"Bootstrap Inference Time: {t_boot:.2f}s")

    beta_est = boot_res['beta_hat']
    beta_lb, beta_ub = boot_res['beta_lb'], boot_res['beta_ub']

    gamma_est = boot_res['gamma_hat']
    gamma_lb, gamma_ub = boot_res['gamma_lb'], boot_res['gamma_ub']

    intercept_est = boot_res.get('intercept_hat', np.array([0.0]))
    intercept_lb = boot_res.get('intercept_lb', np.array([0.0]))
    intercept_ub = boot_res.get('intercept_ub', np.array([0.0]))

    g_mean = boot_res['g_mean']
    g_lb = boot_res['g_lb']
    g_ub = boot_res['g_ub']

    # Combine Coefficients for Plotting
    covariate_names = ["age", "sex", "Non-Hispanic Black", "Mexican American", "Other Race", "Other Hispanic"]
    coef_names = np.concatenate([exposures_pick, covariate_names, ['Intercept']])
    all_est = np.concatenate([beta_est, gamma_est, intercept_est])
    # Save Results
    beta_se = boot_res['beta_se']
    gamma_se = boot_res['gamma_se']
    intercept_se = boot_res['intercept_se']
    res = {
        'coefs': all_est,
        'se': np.concatenate([beta_se, gamma_se, intercept_se]),
        'ub': np.concatenate([beta_ub, gamma_ub, intercept_ub]),
        'lb': np.concatenate([beta_lb, gamma_lb, intercept_lb])
    }

    pd.DataFrame(res, index=np.concatenate([exposures_pick, covariate_names, ['Intercept']])).to_csv('output/nhanes_nplsi_results.csv')

    plt.figure(figsize=(18, 8))

    # Plot 1: g(x)
    plt.subplot(1, 2, 1)
    plt.plot(g_grid, g_fn_pred, color='black', label='Main Fit', linewidth=1.5)
    plt.fill_between(g_grid, g_lb, g_ub, color='orange', alpha=0.3, label='Bootstrap 95% CI')
    plt.axhline(0, color='grey', linestyle='--', linewidth=0.8)
    plt.axvline(0, color='grey', linestyle='--', linewidth=0.8)
    plt.xlabel('Linear Predictor Index')
    plt.ylabel('g(index)')
    plt.title(f'Non-linear function g(x) Estimate\nBootstrap ({t_boot:.1f}s)')
    plt.legend()

    # Plot 2: Coefficients
    plt.subplot(1, 2, 2)
    x_pos = np.arange(len(coef_names))

    plt.bar(x_pos, all_est, 0.6, label='Point estimate', color='salmon', alpha=0.8)
    plt.vlines(x_pos, res['lb'], res['ub'], color='black', label='Bootstrap 95% CI')

    plt.axhline(0, color='grey', linestyle='--', linewidth=0.8)
    plt.xticks(x_pos, coef_names, rotation=90)
    plt.ylabel('Coefficient Value')
    plt.title('Coefficient Estimates (Beta, Gamma, Intercept)')
    plt.legend()

    plt.tight_layout()
    plt.savefig('output/nhanes/nhanes.png', dpi=300)
    plt.close()


if __name__ == "__main__":
    main()
