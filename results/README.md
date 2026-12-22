# Results

| Folder | What it holds |
|---|---|
| [simulation/](simulation/README.md) | Estimation accuracy at n = 2,000: NeuralPLSI fitted by L-BFGS and by AdamW + frozen correction, against SplinePLSI |
| [scalability/](scalability/README.md) | Fit time, accuracy and sandwich time as n grows to 100,000 |
| [sandwich/](sandwich/README.md) | Sandwich standard errors for NeuralPLSI and SplinePLSI: the original study |
| [sandwich/link_update/](sandwich/link_update/README.md) | Valid intervals after an AdamW fit: the main simulation and its checks, including NHANES with the new intervals |
| [nhanes/](nhanes/README.md) | The NHANES application: NeuralPLSI against SplinePLSI |
| [dense_kernel_benchmark.md](dense_kernel_benchmark.md) | Speed of the packed dense-layer kernel |
