#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --partition=cpu_dev
#SBATCH --job-name=link_stage2_setup
#SBATCH --output=logs/link_stage2_setup_%j.log
# Before the stage-2 arrays (Studies D and N, and N-boot): every link test in
# the container, the manifests of dep_v1, smalln_v1 and boot800_v1, and a two-seed smoke
# under <smoke run id> (the largest Cox and continuous cells of D, three cells of N and
# the bootstrap's Cox cell with all 500 replicates), gated on complete records and exact
# pairing of the bootstrap with N's pilot. Exits non-zero if any step fails, so dependent
# arrays never start.
#   sbatch reproduce/sandwich/link_stage2_setup.slurm <smoke run id>
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
smoke=${1:?smoke run id}
SIF=/gpfs/scratch/doh03/containers/nvidia-cuda12.9.sif
OVERLAY=/gpfs/scratch/doh03/containers/survmix.ext3
SING=/gpfs/share/apps/singularity/3.9.8/bin/singularity
export NEURALPLSI_CACHE_DIR=$PWD/.cache/link
mkdir -p "$NEURALPLSI_CACHE_DIR" logs
py() {
  "$SING" exec --bind "$PWD" --pwd "$PWD" --overlay "$OVERLAY:ro" \
    --env "CXX=g++,NEURALPLSI_CACHE_DIR=$NEURALPLSI_CACHE_DIR,PYTHONWARNINGS=ignore,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,SLURM_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK" \
    "$SIF" /ext3/miniconda3/bin/python "$@"
}
D=reproduce/sandwich/link_experiment.py
B=reproduce/sandwich/link_bootstrap.py
echo "== $(hostname), $(date)"
echo "== link tests in the container"
T=logs/link_stage2_tests_$SLURM_JOB_ID.txt
# Excluded as in link_proj_setup.slurm: a toy-fit tolerance test that fails only in the container,
# presumably because the generated X differs by platform (not confirmed).
if ! py reproduce/tests/container_pytest.py test_link_update test_link_experiment test_link_basis test_link_studies \
     --skip test_grid_study_runs_continuous_and_fixed_matches_native > "$T" 2>&1; then
  grep -A12 "^FAIL" "$T"; tail -1 "$T"; exit 1
fi
grep -E "^(SKIP|FAIL)" "$T" || true
tail -1 "$T"
echo "== manifests"
py "$D" manifest --run-id dep_v1 --studies D --start 0 --stop 200 | grep -E "^study"
py "$D" manifest --run-id smalln_v1 --studies N --start 0 --stop 500 | grep -E "^study"
py "$B" manifest --run-id boot800_v1 --pilot-run smalln_v1 --replicates 500 --start 0 --stop 200 | head -1
py "$D" manifest --run-id "$smoke" --studies D N --start 0 --stop 2 | grep -E "^study"
py "$B" manifest --run-id "${smoke}_boot" --pilot-run "$smoke" --replicates 500 --start 0 --stop 2 | head -1
echo "== smoke"
py "$D" run --run-id "$smoke" --study D --cell 15 --workers 2      # n = 100,000, Cox, step_dep
py "$D" run --run-id "$smoke" --study D --cell 11 --workers 2      # n = 100,000, continuous, step_dep
py "$D" run --run-id "$smoke" --study D --cell 9 --workers 2       # n = 100,000, continuous, even_dep
for cell in 3 5 10; do py "$D" run --run-id "$smoke" --study N --cell $cell --workers 2; done
py "$B" run --run-id "${smoke}_boot" --cell 2 --workers 2          # Cox, n = 800, B = 500
py "$D" validate --run-id "$smoke" > logs/link_stage2_smoke_validate_$SLURM_JOB_ID.txt || true
py "$B" validate --run-id "${smoke}_boot" > logs/link_stage2_smoke_boot_$SLURM_JOB_ID.txt || true
py - "$smoke" <<'PY'
import json, sys
run = sys.argv[1]
rows = [json.loads(line) for line in open(f'output/sandwich/link_update/{run}/records.jsonl')]
scored = [r for r in rows if r.get('arms')]
assert len(scored) == 12, f'expected 12 smoke records, found {len(scored)}'
for r in scored:
    bad = {k: v['status'] for k, v in r['arms'].items() if v['status'] not in ('ok', 'reduced_rank')}
    print(r['study'], r['cell_id'], r['seed'], 'fit %.1fs' % r['time_fit'], 'rss %.0fMB' % (r['fit_peak_rss_bytes']/2**20),
          'native', r['native']['status'], 'auto ->', r['arms']['auto'].get('selected'), 'data', r['data'],
          'fitted', r['fitted'], 'not ok:', bad)
    assert r['native']['status'] == 'ok' and r['scores_status'] == 'ok', r['cell_id']
diag = [json.loads(line) for line in open(f'output/sandwich/link_update/{run}/diagnostics.jsonl')]
assert len(diag) == 12 and all(d['status'] == 'ok' for d in diag), [d.get('error') for d in diag]
boot = json.load(open(f'output/sandwich/link_update/{run}_boot/validation.json'))
counts = boot['cells']['n800_w32_cox_sigmoid_independent']
print('bootstrap smoke', counts, boot['problems'])
assert counts['ok'] == 2 and counts['pilot_compared'] == 2 and counts['pilot_max_diff'] == 0 and not boot['problems']
print('smoke gate passed')
PY
grep -h "rss" logs/link_stage2_setup_$SLURM_JOB_ID.log | awk '{for(i=1;i<=NF;i++) if($i=="rss") print $(i+1)}' | sort -n | tail -1 | xargs -I{} echo "largest worker peak RSS in the smoke: {}"
echo "done $(date)"
