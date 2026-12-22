"""The timing run's arithmetic: 1,000 PLSI refits measured at n = 2,000, extrapolated from k draws above."""
import math

import inference_timing as t


def record(n, boots, error=None):
    steps = dict(neural_fit=dict(wall=2.0, cpu=2.0), sandwich_spline=dict(wall=0.5, cpu=0.5),
                 plsi_fit=dict(wall=4.0, cpu=4.0))
    steps.update({f'plsi_boot_{k}': dict(wall=w, cpu=w) for k, w in boots.items()})
    if error:
        steps['sandwich_spline'] = dict(wall=0.1, cpu=0.1, error=error)
    return dict(outcome='cox', link='sigmoid', n=n, seed=0, steps=steps)


def test_full_bootstrap_is_measured_at_n_2000():
    row = t.flat(record(2000, {20: 1.0, 50: 2.0, 1000: 30.0}))
    assert row['plsi_boot_1000'] == 30.0 and row['plsi_boot_1000_from'] == 'measured'
    assert row['neural_total'] == 2.5 and row['plsi_total'] == 34.0
    assert math.isclose(row['ratio'], 34.0/2.5)


def test_larger_n_extrapolates_from_the_first_draws():
    row = t.flat(record(100000, {20: 160.0}))
    assert row['plsi_boot_1000'] == 8000.0 and row['plsi_boot_1000_from'] == 'first 20 draws'


def test_a_failed_step_stays_in_the_record():
    row = t.flat(record(20000, {50: 75.0}, error='ScaleAdjustedError: ill-conditioned'))
    assert math.isnan(row['sandwich_spline']) and math.isnan(row['neural_total'])
    assert row['sandwich_spline_error'].startswith('ScaleAdjustedError')
