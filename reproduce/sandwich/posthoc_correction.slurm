#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --partition=cpu_short
#SBATCH --job-name=posthoc_correction
#SBATCH --output=logs/posthoc_correction_%j.log
# Post hoc count of AdamW pilots whose frozen correction stopped short (posthoc_correction.py),
# on the cluster where the records are:
#   sbatch reproduce/sandwich/posthoc_correction.slurm core_v1
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
SIF=/gpfs/scratch/doh03/containers/nvidia-cuda12.9.sif
OVERLAY=/gpfs/scratch/doh03/containers/survmix.ext3
SING=/gpfs/share/apps/singularity/3.9.8/bin/singularity
echo "== $(hostname), $(date)"
"$SING" exec --bind "$PWD" --pwd "$PWD" --overlay "$OVERLAY:ro" \
  "$SIF" /ext3/miniconda3/bin/python reproduce/sandwich/posthoc_correction.py "$@"
echo "done $(date)"
