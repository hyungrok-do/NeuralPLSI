"""The index arm (both_index: v, j and the index u, score version link_update/3) and the
joint_dep design (run joint_v1)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'sandwich'))

import link_design as ld  # noqa: E402
import link_update as lu  # noqa: E402

FAMILY = {'continuous': 'continuous', 'binary': 'binary', 'cox': 'cox'}


B = ld.BETA0+0.02                                     # a pilot near the truth


def truth_scores(X, Z, y, outcome, link, arms, shape=None):
    u = X @ (B/np.linalg.norm(B))
    grid = np.linspace(u.min()-0.1, u.max()+0.1, 401)
    return lu.score_from_grid(X, Z, y, FAMILY[outcome], B, ld.GAMMA0-0.01, grid, ld.g0(link, grid),
                              arms=arms, shape=shape)['arms']


def test_index_arm_leaves_fixed_and_both_unchanged():
    for outcome in ('continuous', 'binary', 'cox'):
        cell = dict(n=1500, width=32, outcome=outcome, link='threshold', design='independent')
        X, Z, y, _ = ld.make_data(cell, 3, 0.6)
        without = truth_scores(X, Z, y, outcome, 'threshold', ('fixed', 'both'))
        with_index = truth_scores(X, Z, y, outcome, 'threshold', ('fixed', 'both', 'both_index'))
        for arm in ('fixed', 'both'):
            for key in ('beta', 'gamma', 'se', 'cov'):
                assert np.array_equal(np.asarray(without[arm][key]), np.asarray(with_index[arm][key])), (outcome, arm, key)
        assert with_index['both_index']['status'] in ('ok', 'reduced_rank')


def test_index_arm_spans_the_linear_shape():
    # On linear_dep, both_shape's column is the estimated index divided by its root mean square,
    # so both arms span the same space and give the same estimates and SEs up to rounding.
    for outcome in ('continuous', 'binary', 'cox'):
        cell = dict(n=2000, width=32, outcome=outcome, link='threshold', design='linear_dep')
        X, Z, y, _ = ld.make_data(cell, 5, 0.6)
        res = truth_scores(X, Z, y, outcome, 'threshold', ('both_shape', 'both_index'),
                           shape=ld.feasible_shape(X, B, 'linear_dep'))
        s, i = res['both_shape'], res['both_index']
        est_s, est_i = np.r_[s['beta'], s['gamma']], np.r_[i['beta'], i['gamma']]
        assert np.max(np.abs(est_s-est_i)/np.asarray(s['se'])) < 1e-8, outcome
        assert np.max(np.abs(np.asarray(s['se'])/np.asarray(i['se'])-1)) < 1e-8, outcome


def test_truth_decomposition_takes_the_index_arm():
    cell = dict(n=800, width=32, outcome='continuous', link='sigmoid', design='linear_dep')
    X, Z, y, u0 = ld.make_data(cell, 1, 0.6)
    out, _ = ld.decompose(X, Z, y, 'continuous', 'sigmoid', 'linear_dep', ld.g0('sigmoid', u0),
                          ['fixed', 'both', 'both_index'])
    assert out['both_index']['status'] == 'ok' and out['both_index']['retained'] == ['v', 'j', 'index']


def test_joint_design():
    X, Z, y, u = ld.joint_data(200000, 'continuous', 'linear', 0)
    c = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    assert abs(Z[:, 0].std()-1) < 0.01 and abs(Z[:, 1].std()-1) < 0.01
    assert abs(c(Z[:, 0], X[:, 0])-0.6) < 0.01 and abs(c(Z[:, 1], X[:, 2])-0.6) < 0.01
    assert abs(c(Z[:, 0], X[:, 1])-0.18) < 0.01                      # through X's pairwise correlation 0.3
    assert set(np.unique(Z[:, 2])) == {-1.0, 1.0} and abs(Z[:, 2].mean()) < 0.01
    assert c(Z[:, 2], X[:, 4]) > 0.4
    assert np.allclose(u, X @ ld.BETA0)
    assert abs(np.std(y-ld.g0('linear', u)-Z @ ld.GAMMA0)-1) < 0.01
    _, _, yc, _ = ld.joint_data(20000, 'cox', 'sigmoid', 0)
    assert yc.shape == (20000, 2) and 0.55 < yc[:, 1].mean() < 0.85
    _, _, yb, _ = ld.joint_data(20000, 'binary', 'threshold', 0)
    assert set(np.unique(yb)) == {0.0, 1.0}
    cell = dict(n=300, width=32, outcome='binary', link='threshold', design=ld.JOINT_DESIGN)
    a, b = ld.make_data(cell, 7, 0.6), ld.joint_data(300, 'binary', 'threshold', 7)
    assert all(np.array_equal(x, z) for x, z in zip(a, b))


def test_joint_study_cells():
    cells = ld.cells('J')
    assert len(cells) == 36 and {c[4] for c in cells} == {ld.JOINT_DESIGN}
    assert [c[0] for c in cells] == sorted(c[0] for c in cells) and {c[0] for c in cells} == set(ld.JOINT_N)
    assert ld.JOINT_DESIGN not in ld.DESIGNS and len(ld.cells('U')) == 270
