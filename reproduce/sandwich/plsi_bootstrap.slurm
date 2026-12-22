#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=20G
#SBATCH --time=05:00:00
#SBATCH --partition=cpu_short
#SBATCH --job-name=plsi_boot
#SBATCH --output=logs/plsi_boot_%A_%a.log
# PLSI pairs bootstrap on the main simulation's n = 2,000 datasets (run plsi_boot_v1,
# plsi_bootstrap.py; results in results/sandwich/link_update/paper/plsi_bootstrap/).
#   SETUP=$(sbatch --parsable --cpus-per-task=4 --mem=8G --time=00:30:00 reproduce/sandwich/plsi_bootstrap.slurm setup)
#   RUN=$(sbatch --parsable --dependency=afterok:$SETUP --array=0-8 reproduce/sandwich/plsi_bootstrap.slurm run)
#   sbatch --dependency=afterany:$RUN --cpus-per-task=2 --mem=8G --time=00:30:00 reproduce/sandwich/plsi_bootstrap.slurm finish [B ...]
# setup: smoke gate (3 cells x 2 seeds, B = 20: every original fit must equal fullbatch_v1's stored PLSI
# fit exactly and the data its fingerprint; replicate draws must not depend on B), then the manifest.
# run: one cell per array task, 40 workers. finish: validate and summarize, at B = 1,000 and at each B given.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
SIF=/gpfs/scratch/doh03/containers/nvidia-cuda12.9.sif
OVERLAY=/gpfs/scratch/doh03/containers/survmix.ext3
SING=/gpfs/share/apps/singularity/3.9.8/bin/singularity
py() {
  "$SING" exec --bind "$PWD" --pwd "$PWD" --overlay "$OVERLAY:ro" \
    --env "PYTHONWARNINGS=ignore,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,MPLCONFIGDIR=$PWD/.cache/mpl" \
    "$SIF" /ext3/miniconda3/bin/python "$@"
}
mkdir -p .cache/mpl
D=reproduce/sandwich/plsi_bootstrap.py
RUN_ID=plsi_boot_v1
REPLICATES=1000
mode=${1:?setup, run or finish}
shift
echo "== $mode, $(hostname), $(date)"
case $mode in
  setup)
    py $D manifest --run-id plsi_boot_smoke_v1 --replicates 20 --start 0 --stop 2
    for cell in 0 5 8; do py $D run --run-id plsi_boot_smoke_v1 --cell $cell --workers 2; done
    py $D validate --run-id plsi_boot_smoke_v1 --cells 0 5 8 --require-complete | tail -25
    py - << 'PY'
import sys
sys.path[:0] = ['python', 'reproduce/sandwich']
import numpy as np, link_design as ld, link_experiment as le
from neuralplsi import SplinePLSI
cell = dict(n=2000, outcome='cox', link='threshold', design='independent', width=32)
X, Z, y, _ = ld.make_data(cell, 1, le.RHO)
a = SplinePLSI(family='cox').fit(X, Z, y, random_state=1).inference_bootstrap(X, Z, y, n_samples=5, random_state=1, n_jobs=1)
b = SplinePLSI(family='cox').fit(X, Z, y, random_state=1).inference_bootstrap(X, Z, y, n_samples=10, random_state=1, n_jobs=1)
ok = np.array_equal(a['beta_samples'], b['beta_samples'][:5]) and np.array_equal(a['gamma_samples'], b['gamma_samples'][:5])
print('prefix-stable draws:', ok)
sys.exit(0 if ok else 1)
PY
    py $D manifest --run-id $RUN_ID --replicates $REPLICATES --start 0 --stop 500
    touch output/sandwich/link_update/$RUN_ID/GATE_PASSED
    ;;
  run)
    [[ -f output/sandwich/link_update/$RUN_ID/GATE_PASSED ]] || { echo "smoke gate not passed"; exit 1; }
    py $D run --run-id $RUN_ID --cell "${SLURM_ARRAY_TASK_ID}" --workers 40 | tail -3
    ;;
  finish)
    py $D validate --run-id $RUN_ID | python3 -c "import json,sys; r=json.load(sys.stdin); print('complete', r['complete'], 'problems', r['problems'][:5]); print(json.dumps(r['cells'], indent=0))"
    py $D summarize --run-id $RUN_ID
    for B in "$@"; do
      py $D validate --run-id $RUN_ID --replicates "$B" > /dev/null
      py $D summarize --run-id $RUN_ID --replicates "$B"
    done
    ls -la results/sandwich/link_update/paper/plsi_bootstrap/tables/
    ;;
  *) echo "unknown mode $mode"; exit 2 ;;
esac
echo "done $(date)"
