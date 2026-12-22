#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --partition=cpu_short
#SBATCH --job-name=link_posthoc
#SBATCH --output=logs/link_posthoc_%j.log
# Post hoc link spread (posthoc_link_spread.py) for the core runs, on the cluster where the records are:
#   sbatch reproduce/sandwich/link_posthoc.slurm core_v1
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
SIF=/gpfs/scratch/doh03/containers/nvidia-cuda12.9.sif
OVERLAY=/gpfs/scratch/doh03/containers/survmix.ext3
SING=/gpfs/share/apps/singularity/3.9.8/bin/singularity
mkdir -p .cache/mpl
echo "== $(hostname), $(date)"
"$SING" exec --bind "$PWD" --pwd "$PWD" --overlay "$OVERLAY:ro" \
  --env "PYTHONWARNINGS=ignore,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,MPLCONFIGDIR=$PWD/.cache/mpl" \
  "$SIF" /ext3/miniconda3/bin/python reproduce/sandwich/posthoc_link_spread.py "$@"
echo "done $(date)"
