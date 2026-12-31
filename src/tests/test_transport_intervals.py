"""Independent sums, sensitivity and harmonic-limit checks."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.constants import angstrom, atomic_mass, electron_volt

from canvas.anharmonic import conductivity_decomposition
from canvas.core.builder import StructureBuilder
from canvas.core.structure import Structure
from canvas.phonon.force_constants import StrictForceConstants
from canvas.sscha import SSCHAEngine, seed_intervals


class ModeChecks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_modal_sums_and_channel_off(self):
        path = self.root / "modal.npz"
        freq = np.array([[1., 2.], [2., 4.]])
        tensors = freq[None, :, :, None, None] * np.eye(3)
        data = dict(temperatures=[300], solver="rta", frequencies_thz=freq,
                    mode_kappa_tensors=tensors, kappa_tensors=[9 * np.eye(3)],
                    normal_linewidths_thz=np.ones((1, 2, 2)),
                    umklapp_linewidths_thz=2 * np.ones((1, 2, 2)),
                    boundary_linewidths_thz=np.zeros((2, 2)),
                    isotope_linewidths_thz=np.zeros((2, 2)))
        np.savez(path, **data)
        report = conductivity_decomposition(path, [2., 4.])
        np.testing.assert_array_equal(report["bands"][0, :, 0, 0], [1, 4, 4])
        np.testing.assert_array_equal(report["branches"][0, :, 1, 1], [3, 6])
        np.testing.assert_array_equal(report["residual"], 0)
        change = report["channel_off_delta"]
        for name, gamma in (("normal", 2.), ("umklapp", 1.)):
            # Recompute using a fixed numerator kappa * Gamma, total Gamma=3.
            expected = np.sum(freq * 3 / gamma) - 9
            np.testing.assert_allclose(change[name]["delta"][0], expected * np.eye(3))
        data["umklapp_linewidths_thz"] *= 0
        np.savez(path, **data)
        result = conductivity_decomposition(path, [2.])
        self.assertTrue(result["channel_off_delta"]["normal"]["ballistic"][0])
        np.savez(path, **dict(data, solver="iterative"))
        self.assertFalse(conductivity_decomposition(path, [2.])["channel_off_delta"])

    def test_seed_interval_rejects_stale_and_unconverged(self):
        paths = [self.root / f"{i}.npz" for i in range(3)]
        kwargs = dict(pool_identity="same", converged=True, temperature_k=300.,
                      max_mean_force_ev_a=.01)
        for i, path in enumerate(paths):
            np.savez(path, **kwargs, seed=i, freqs_sscha_thz=[0., 0., 0., i-1., 2., 3.])
        self.assertEqual(seed_intervals(paths[:1])["status"], "insufficient_sampling")
        result = seed_intervals(paths)["intervals"]["soft_thz"]
        self.assertAlmostEqual(result["lower"], -4.3026527297 / np.sqrt(3))
        self.assertAlmostEqual(result["upper"], -result["lower"])
        with self.assertRaisesRegex(ValueError, "distinct"):
            seed_intervals([paths[0], paths[0]])
        for extra in (dict(converged=False), dict(pool_identity="changed")):
            np.savez(paths[2], **dict(kwargs, **extra), seed=4,
                     freqs_sscha_thz=[0., 0., 0., 1., 2., 3.])
            if "converged" in extra:
                self.assertEqual(seed_intervals(paths)["status"], "not_converged")
            else:
                with self.assertRaisesRegex(ValueError, "mismatched"):
                    seed_intervals(paths)

    def test_two_seed_harmonic_limit(self):
        primitive = Structure(lattice=np.eye(3) * 8,
                              coords=[[.1, .2, .3], [.3, .2, .3]], species=["C", "Si"])
        sc, ids, shifts = StructureBuilder.make_supercell(primitive, [1, 1, 1])
        stiffness = np.diag([.5, 2., 3.])
        hessian = np.kron([[1., -1.], [-1., 1.]], stiffness).reshape(2, 3, 2, 3)
        constants = StrictForceConstants(primitive, sc, np.eye(3, dtype=int), ids,
                                         shifts, hessian)
        origin = sc.cartesian_coords.copy()

        class Harmonic:
            checkpoint_fingerprint = "harmonic-.5-2-3"

            def compute(self, cell):
                u = cell.cartesian_coords - origin
                delta = u[1] - u[0]
                grad = stiffness @ delta
                return .5 * (delta @ grad), np.stack((grad, -grad)), np.zeros((3, 3))

        files = []
        for seed in [10, 56]:
            prefix = str(self.root / str(seed))
            params = dict(seed=seed, output_prefix=prefix, auto_plot=False,
                          num_samples=10, max_iters=3, supercell_matrix=[1, 1, 1],
                          extract_fc3=False, calculate_scattering=False)
            SSCHAEngine(primitive, Harmonic(), params, fc2_0k_data=constants).run()
            files.append(prefix + "_force_constants_2nd.npz")
        report = seed_intervals(files)
        self.assertEqual(report["status"], "estimated")
        reduced_mass = atomic_mass / np.sum(1. / np.asarray(sc.masses))
        expected = np.sqrt(.5 * electron_volt / angstrom**2 / reduced_mass) / (2e12 * np.pi)
        self.assertAlmostEqual(report["intervals"]["soft_thz"]["mean"], expected, places=6)
        self.assertLess(report["intervals"]["max_mean_force_ev_a"]["mean"], 1e-12)
