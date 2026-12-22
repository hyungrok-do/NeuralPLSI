#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --partition=cpu_short
#SBATCH --job-name=link_population
#SBATCH --output=logs/link_population_%j.log
# Population checks: the joint-overlap Monte Carlo and the slopes
# (link_population_mc.py, 11.1-11.2, with the acceptance-test-3 fixtures), then the
# unchanged quadrature (link_population.py, 11.3) into <results folder>/tables/quadrature_check,
# compared with the kept reference results/sandwich/link_update/checks/population/tables/quadrature/rank.csv
# (population_v2's container rerun; results_layout.py maps run ids to folders).
#   sbatch reproduce/sandwich/link_population.slurm <run id>
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
run=${1:?run id}
SIF=/gpfs/scratch/doh03/containers/nvidia-cuda12.9.sif
OVERLAY=/gpfs/scratch/doh03/containers/survmix.ext3
SING=/gpfs/share/apps/singularity/3.9.8/bin/singularity
py() {
  "$SING" exec --bind "$PWD" --pwd "$PWD" --overlay "$OVERLAY:ro" \
    --env "PYTHONWARNINGS=ignore,OMP_NUM_THREADS=2,OPENBLAS_NUM_THREADS=2,MKL_NUM_THREADS=2,LINK_REFERENCE_ENV=1" \
    "$SIF" /ext3/miniconda3/bin/python "$@"
}
OUT=$(py -c "import sys; sys.path.insert(0, 'reproduce/sandwich'); import results_layout as rl; print(rl.results_dir('$run').relative_to(rl.ROOT))")
echo "== population Monte Carlo, $(hostname), $(date)"
py reproduce/sandwich/link_population_mc.py --run-id "$run" --workers 8
echo "== the acceptance-test-3 fixture, rechecked against the recorded values"
py reproduce/tests/container_pytest.py test_link_basis 2>&1 | grep -E "truth_slopes|passed"
echo "== 11.3: link_population.py unchanged, $(date)"
py reproduce/sandwich/link_population.py --out "$OUT/tables/quadrature_check" > "$OUT/tables/quadrature_check.log"
py - "$OUT" <<'PY'
import sys
import numpy as np
import pandas as pd
out = sys.argv[1]
old = pd.read_csv('results/sandwich/link_update/checks/population/tables/quadrature/rank.csv')
new = pd.read_csv(f'{out}/tables/quadrature_check/rank.csv')
cols = ['eig1', 'eig2', 'trace', 'trace_fraction_removed']
diff = (new[cols]-old[cols]).abs().max()
print('rank.csv rerun, max abs differences:', diff.to_dict())
rel = ((new[cols]-old[cols]).abs()/old[cols].abs().clip(lower=1e-300)).where(old[cols].abs() > 1e-20).max()
print('max relative differences (entries above 1e-20):', rel.to_dict())
PY
echo "done $(date)"
