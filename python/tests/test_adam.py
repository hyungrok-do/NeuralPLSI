import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from neuralplsi import NeuralPLSI
from neuralplsi.native import NativeModel, bootstrap_indices, outcome_loss_gradient
from neuralplsi.simulation import simulate_data


def baseline(family, **options):
    settings = dict(optimizer='adam_exact_gamma', max_iter=60, batch_size=16, patience=3, hidden_units=4,
                    n_hidden_layers=1, add_intercept=family != 'cox')
    settings.update(options)
    return NeuralPLSI(family=family, **settings)


class AdamTest(unittest.TestCase):
    def test_early_stopping_restores_the_best_epoch(self):
        for family in ('continuous', 'binary', 'cox'):
            with self.subTest(family=family):
                x, z, y, *_ = simulate_data(150, outcome=family, seed=8)
                stopped = baseline(family).fit(x, z, y, random_state=2)
                d = stopped.fit_diagnostics
                self.assertTrue(0 < d['best_epoch'] <= d['iterations'] <= 60)
                if d['iterations'] < 60:
                    self.assertEqual(d['iterations']-d['best_epoch'], 3)
                # Training only to the selected epoch follows the same trajectory,
                # so its last epoch is also its best checkpoint.
                truncated = baseline(family, max_iter=d['best_epoch'], patience=1000).fit(x, z, y, random_state=2)
                np.testing.assert_array_equal(stopped.net.weights, truncated.net.weights)
                self.assertEqual(d['objective'], truncated.fit_diagnostics['objective'])
                self.assertEqual(truncated.fit_diagnostics['best_epoch'], d['best_epoch'])

    def test_initialization_only_and_settings_round_trip(self):
        x, z, y, *_ = simulate_data(80, outcome='continuous', seed=3)
        model = baseline('continuous', max_iter=0).fit(x, z, y, random_state=5)
        initial = NativeModel(x.shape[1], z.shape[1], hidden_units=4, n_hidden_layers=1,
                              add_intercept=True, random_state=5)
        initial.resolve_sign_ambiguity()
        np.testing.assert_array_equal(model.net.weights, initial.weights)
        self.assertEqual((model.fit_diagnostics['iterations'], model.fit_diagnostics['best_epoch']), (0, 0))
        model = baseline('continuous', learning_rate=3e-3, weight_decay=1e-2).fit(x, z, y, random_state=5)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'model.nplsi'
            model.save(path)
            restored = NeuralPLSI.load(path)
        # The native state stores the rates in float32.
        params, loaded = model.get_params(), restored.get_params()
        for name in ('learning_rate', 'weight_decay'):
            self.assertEqual(np.float32(loaded.pop(name)), np.float32(params.pop(name)))
        self.assertEqual(loaded, params)
        self.assertEqual(restored.fit_diagnostics, model.fit_diagnostics)
        np.testing.assert_array_equal(restored.predict(x, z), model.predict(x, z))
        np.testing.assert_array_equal(pickle.loads(pickle.dumps(model)).predict(x, z), model.predict(x, z))

    def test_bootstrap_refits_use_the_same_procedure(self):
        for family, optimizer in (('continuous', 'adam_exact_gamma'), ('binary', 'adam_frozen'), ('cox', 'adam_frozen')):
            with self.subTest(family=family, optimizer=optimizer):
                x, z, y, *_ = simulate_data(120, outcome=family, seed=5)
                model = baseline(family, optimizer=optimizer).fit(x, z, y, random_state=4)
                before = model.net.to_bytes()
                a = model.inference_bootstrap(x, z, y, n_samples=3, random_state=9, n_jobs=1, g_grid=[-1., 0., 1.])
                b = model.inference_bootstrap(x, z, y, n_samples=3, random_state=9, n_jobs=3, g_grid=[-1., 0., 1.])
                for key in ('beta_samples', 'gamma_samples', 'g_samples'):
                    np.testing.assert_array_equal(a[key], b[key])
                for r in range(3):
                    rows = bootstrap_indices(len(x), 9, r)
                    fitted = NativeModel.from_bytes(before)
                    fitted.fit(x[rows], z[rows], y[rows], random_state=9+1337+r)
                    beta, gamma, _ = fitted.coefficients()
                    np.testing.assert_array_equal(a['beta_samples'][r], beta)
                    np.testing.assert_array_equal(a['gamma_samples'][r], gamma)

    def test_exact_gamma_and_frozen_correction_share_the_adamw_fit(self):
        grid = np.linspace(-2, 2, 9)
        for family in ('continuous', 'binary', 'cox'):
            with self.subTest(family=family):
                x, z, y, *_ = simulate_data(200, outcome=family, seed=4)
                x, z, y = (a.astype('float32') for a in (x, z, y))
                exact = baseline(family).fit(x, z, y, random_state=2)
                frozen = baseline(family, optimizer='adam_frozen').fit(x, z, y, random_state=2)
                # The AdamW fit is shared, and neither correction changes the link network.
                np.testing.assert_array_equal(exact.g_function(grid), frozen.g_function(grid))
                d, e = frozen.fit_diagnostics, exact.fit_diagnostics
                self.assertEqual((e['iterations'], e['best_epoch'], e['objective']),
                                 (d['iterations'], d['best_epoch'], d['objective']))
                self.assertGreater(e['gamma_iterations'], 0)
                # The frozen correction moves beta, which the exact gamma fit leaves alone.
                self.assertGreater(d['correction_iterations'], 0)
                self.assertFalse(np.allclose(frozen.beta, exact.beta, atol=1e-4))
                self.assertAlmostEqual(float(np.linalg.norm(frozen.net.weights[:x.shape[1]])), 1., places=5)
                if family != 'cox':
                    # Corrected to convergence: no Newton step remains.
                    after = frozen.inference_sandwich(x, z, y, adjust='none', method='frozen')
                    self.assertLess(max(after['newton_beta'], after['newton_gamma']), 1e-3)
                # Gamma and the intercept are the exact fit on all rows, given the index and link.
                g = exact.predict_gxb(x).astype(float)
                coefficients = np.append(exact.gamma, exact.intercept_val if family != 'cox' else [])
                if family == 'continuous':
                    design = np.column_stack([z, np.ones(len(x))])
                    expected = np.linalg.lstsq(design, y-g, rcond=None)[0]
                    np.testing.assert_allclose(coefficients, expected, atol=1e-5)
                else:
                    _, delta = outcome_loss_gradient(exact.predict(x, z), y, family)
                    design = z if family == 'cox' else np.column_stack([z, np.ones(len(x))])
                    np.testing.assert_allclose(design.T@delta.astype(float), 0., atol=1e-5)
                # Bootstrap refits follow the same procedure.
                before = exact.net.to_bytes()
                draws = exact.inference_bootstrap(x, z, y, n_samples=3, random_state=9, n_jobs=2)
                for r in range(3):
                    rows = bootstrap_indices(len(x), 9, r)
                    fitted = NativeModel.from_bytes(before)
                    fitted.fit(x[rows], z[rows], y[rows], random_state=9+1337+r)
                    self.assertGreater(fitted.fit_diagnostics['gamma_iterations'], 0)
                    np.testing.assert_array_equal(draws['gamma_samples'][r], fitted.coefficients()[1])

    def test_frozen_correction_is_checked_and_restarted(self):
        # Every AdamW + frozen fit records the convergence test of its frozen correction,
        # which agrees with the frozen sandwich of the returned fit.
        for family in ('continuous', 'binary', 'cox'):
            with self.subTest(family=family):
                x, z, y, *_ = simulate_data(200, outcome=family, seed=3)
                model = baseline(family, optimizer='adam_frozen').fit(x, z, y, random_state=2)
                d = model.fit_diagnostics
                self.assertIn(d['restarts'], range(4))
                self.assertTrue(d['refinement_converged'] and d['positive_definite'])
                self.assertGreaterEqual(d['damped_steps'], 0)
                sandwich = model.inference_sandwich(x, z, y, adjust='none')
                self.assertLess(max(d['remaining_newton_beta'], d['remaining_newton_gamma']), .01)
                self.assertAlmostEqual(d['remaining_newton_beta'], sandwich['newton_beta'], delta=1e-9)
                self.assertAlmostEqual(d['remaining_newton_gamma'], sandwich['newton_gamma'], delta=1e-9)
                # The check describes the fit, not a loaded copy or one given new weights.
                self.assertNotIn('restarts', NativeModel.from_bytes(model.net.to_bytes()).fit_diagnostics)
                model.net.set_weights(model.net.weights)
                self.assertNotIn('restarts', model.net.fit_diagnostics)
        # A duplicated covariate leaves gamma unidentified: no restart can pass, so the
        # last attempt is kept, with a warning, after three restarts.
        x, z, y, *_ = simulate_data(200, outcome='continuous', seed=3)
        z = np.c_[z[:, :1], z]
        with self.assertWarnsRegex(RuntimeWarning, 'did not converge after 3 restarts'):
            model = baseline('continuous', optimizer='adam_frozen').fit(x, z, y, random_state=2)
        d = model.fit_diagnostics
        self.assertEqual(d['restarts'], 3)
        self.assertFalse(d['refinement_converged'] or d['positive_definite'])
        again = baseline('continuous', optimizer='adam_frozen').fit(x, z, y, random_state=2)
        self.assertEqual(again.net.to_bytes(), model.net.to_bytes())

    def test_invalid_settings(self):
        for options in (dict(optimizer='sgd'), dict(optimizer='adam'), dict(optimizer='adam_gamma'), dict(learning_rate=0.), dict(patience=0), dict(batch_size=0)):
            with self.subTest(**options):
                with self.assertRaises(ValueError):
                    baseline('continuous', **options)


class SandwichTest(unittest.TestCase):
    def test_full_and_frozen_sandwich(self):
        from statistics import NormalDist
        for family in ('continuous', 'binary'):
            with self.subTest(family=family):
                x, z, y, *_ = simulate_data(300, outcome=family, seed=6)
                model = NeuralPLSI(family=family, hidden_units=4, n_hidden_layers=1, add_intercept=True).fit(x, z, y, random_state=1)
                full = model.inference_sandwich(x, z, y, adjust='none', ci=.9, n_jobs=1)
                self.assertEqual(full['method'], 'full')
                for block in ('beta', 'gamma', 'intercept'):
                    se = full[block+'_se']
                    self.assertTrue(np.all(np.isfinite(se)) and np.all(se > 0))
                    estimate = np.atleast_1d(full[block+'_hat'])
                    np.testing.assert_allclose(full[block+'_lb'], estimate-NormalDist().inv_cdf(.95)*se)
                np.testing.assert_array_equal(model.beta_se, full['beta_se'])
                # Threads split the Hessian's columns without changing it.
                np.testing.assert_array_equal(model.inference_sandwich(x, z, y, adjust='none', ci=.9, n_jobs=3)['beta_se'], full['beta_se'])
                # At an L-BFGS fit, little of a Newton step remains.
                self.assertLess(full['newton_beta'], .1)
                frozen = model.inference_sandwich(x, z, y, adjust='none', method='frozen')
                self.assertTrue(np.all(frozen['beta_se'] > 0))
                corrected = baseline(family, optimizer='adam_frozen').fit(x, z, y, random_state=2)
                self.assertEqual(corrected.inference_sandwich(x, z, y, adjust='none')['method'], 'frozen')

    def test_cox_sandwich_and_large_networks(self):
        x, z, y, *_ = simulate_data(300, outcome='cox', seed=6)
        model = NeuralPLSI(family='cox', hidden_units=4, n_hidden_layers=1).fit(x, z, y, random_state=1)
        for method in ('full', 'frozen'):
            se = model.inference_sandwich(x, z, y, adjust='none', method=method, n_jobs=1)['beta_se']
            self.assertTrue(np.all(np.isfinite(se)) and np.all(se > 0))
        x, z, y, *_ = simulate_data(100, outcome='continuous', seed=6)
        model = NeuralPLSI(hidden_units=100, n_hidden_layers=2, max_iter=1).fit(x, z, y)  # 10,413 weights
        with self.assertRaisesRegex(RuntimeError, 'at most 8000'):
            model.inference_sandwich(x, z, y, adjust='none')
        self.assertTrue(np.all(model.inference_sandwich(x, z, y, adjust='none', method='frozen')['beta_se'] > 0))


if __name__ == '__main__':
    unittest.main()
