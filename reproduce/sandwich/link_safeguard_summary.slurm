#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --partition=cpu_short
#SBATCH --job-name=link_safeguard_summary
#SBATCH --output=logs/link_safeguard_summary_%j.log
# The tables after safeguard_v1 (link_safeguard.py) and safeguard_boot_v1 (link_bootstrap.py),
# written under output/sandwich/link_update/safeguard_v1/summary/ (copy them to results/):
#   main/           summarize_core.py on safeguard_v1 with fullbatch_v1, and bootgrid_v1 with the
#                   four cells of safeguard_boot_v1 in place of its own
#   no_refinement/  summarize_norefine.py: norefine_v1 against safeguard_v1
#   sbatch reproduce/sandwich/link_safeguard_summary.slurm
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
SIF=/gpfs/scratch/doh03/containers/nvidia-cuda12.9.sif
OVERLAY=/gpfs/scratch/doh03/containers/survmix.ext3
SING=/gpfs/share/apps/singularity/3.9.8/bin/singularity
OUT=output/sandwich/link_update/safeguard_v1/summary
mkdir -p logs "$OUT"
py() {
  "$SING" exec --bind "$PWD" --pwd "$PWD" --overlay "$OVERLAY:ro" \
    --env "PYTHONWARNINGS=ignore,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,MPLBACKEND=Agg" \
    "$SIF" /ext3/miniconda3/bin/python "$@"
}
echo "== summarize_core, $(date)"
py reproduce/sandwich/summarize_core.py --run-id safeguard_v1 --fullbatch fullbatch_v1 \
  --bootstrap bootgrid_v1 safeguard_boot_v1 --out "$OUT/main" | tail -3
echo "== summarize_norefine, $(date)"
py reproduce/sandwich/summarize_norefine.py --run-id norefine_v1 --compare safeguard_v1 --out "$OUT/no_refinement" | tail -2
echo "done $(date)"
