"""Where the link-update results live (results/sandwich/link_update/).

Each kept run has a descriptive folder holding README.md (the findings), tables/ and figures/. Runs whose results were superseded by the main
simulation have no results folder; their records under output/ are still read by it.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LINK_UPDATE = ROOT/'results'/'sandwich'/'link_update'
FOLDERS = {
    'core_v1': 'main',                                  # with fullbatch_v1 and bootgrid_v1
    'safeguard_v1': 'main',                             # core_v1 with failing fits re-refined (the main tables)
    'safeguard_boot_v1': 'main',                        # bootgrid_v1's cells rerun with safeguarded refits
    'xdist_v1': 'checks/nonnormal_exposures',
    'matched_v1': 'checks/matched_sandwiches',
    'population_v2': 'checks/population',
    'popsweep_v1': 'checks/population_sweep',
    'inference_v4': 'checks/nhanes',                   # replaced inference_v3 (retinyl palmitate, as Wang et al. 2020)
    'curves_v1': 'paper/link_curves',                   # fitted link curves at n = 2,000 (link_curves.py)
    'plsi_boot_v1': 'paper/plsi_bootstrap',             # PLSI pairs bootstrap at n = 2,000
    'timing_v1': 'paper/timing',                        # single-threaded run times (inference_timing.py)
    'norefine_v1': 'checks/no_refinement',              # AdamW + exact gamma, no refinement (Study NR)
    'index_v1': 'checks/index_term',                    # the index-term test: safeguard_v1's fits rescored
    'joint_v1': 'checks/index_term',                    # the index-term test: design joint_dep (Study J)
    'inference_v5': 'checks/index_term/nhanes',         # NHANES with age standardized, arms incl. both_index
}
# the exact population calculation (link_population.py), rerun in the container
QUADRATURE = LINK_UPDATE/'checks'/'population'/'tables'/'quadrature'
RANK_CSV = QUADRATURE/'rank.csv'
# boot800_v1's bootstrap rows (small-sample run), an input of the matched-sandwich spectrum
MATCHED_BOOTSTRAP = LINK_UPDATE/'checks'/'matched_sandwiches'/'tables'/'input_bootstrap_n800.csv'


# Descriptive labels for generated text (summaries): results are named by what they are, and run
# ids stay the names of the record folders under output/.
LABELS = {
    'core_v1': 'Main simulation (original fits)',
    'safeguard_v1': 'Main simulation (safeguarded fits)',
    'fullbatch_v1': 'Full-batch fits',
    'bootgrid_v1': 'Bootstrap',
    'safeguard_boot_v1': 'Bootstrap rerun (safeguarded refits)',
    'xdist_v1': 'Non-normal exposures',
    'matched_v1': 'Matched sandwiches',
    'population_v2': 'Population calculation',
    'popsweep_v1': 'Population sweep',
    'norefine_v1': 'No refinement',
    'index_v1': 'Index term (saved fits)',
    'joint_v1': 'Index term (joint_dep design)',
    'inference_v4': 'NHANES',
    'inference_v5': 'NHANES (age standardized)',
    'curves_v1': 'Link curves',
    'plsi_boot_v1': 'PLSI bootstrap',
    'timing_v1': 'Timing',
}


def label(run_id):
    """A run's descriptive label (its id if it has none)."""
    return LABELS.get(run_id, run_id)


def results_dir(run_id):
    """The results folder of a run: its descriptive folder, or link_update/<run_id> otherwise."""
    return LINK_UPDATE/FOLDERS.get(run_id, run_id)


def make_dirs(out, figures=True):
    """Create out/tables (and out/figures)."""
    out = Path(out)
    (out/'tables').mkdir(parents=True, exist_ok=True)
    if figures:
        (out/'figures').mkdir(parents=True, exist_ok=True)
    return out
