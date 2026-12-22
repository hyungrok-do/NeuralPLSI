#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --partition=cpu_short
#SBATCH --job-name=link_curves
#SBATCH --output=logs/link_curves_%j.log
# Fitted link curves at n = 2,000 (run curves_v1, link_curves.py): a smoke run on 2 seeds of
# the first cell, then every independent n = 2,000 cell of core_v1, seeds 0-499, then the
# tables and figures (results/sandwich/link_update/paper/link_curves/).
#   sbatch reproduce/sandwich/link_curves.slurm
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
echo "== $(hostname), $(date)"
py reproduce/sandwich/link_curves.py run --run-id curves_smoke_v1 --cells 0 --seeds 0 1 --workers 2
py -c "import json, sys; r = json.load(open('output/sandwich/link_update/curves_smoke_v1/report.json')); print(json.dumps(r['cells'], indent=1)); sys.exit(0 if r['complete'] else 1)"
py reproduce/sandwich/link_curves.py run --run-id curves_v1 --n 2000 --workers 40
py reproduce/sandwich/link_curves.py summarize --run-id curves_v1
ls -la results/sandwich/link_update/paper/link_curves/*/
echo "done $(date)"
