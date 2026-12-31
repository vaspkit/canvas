"""Analytic zero-mode and BM4 regression controls without force evaluation."""

import unittest

import numpy as np

from canvas.core.builder import StructureBuilder
from canvas.core.structure import Structure
from canvas.eos.models import (
    _fit_bm4_polynomial,
    eos_bm4_energy,
    eos_bm4_pressure,
    get_eos_bounds,
)
from canvas.phonon.force_constants import StrictForceConstants
from canvas.phonon.gamma import translation_eigensystem
from canvas.phonon.solver import StrictPhononSolver
from canvas.unfolding.dynmat import SupercellDynamicalMatrixSolver
from canvas.unfolding.mapper import UnfoldingMapper


class GammaTests(unittest.TestCase):
    def test_negative_optical_mode_is_retained(self):
        masses = np.array([2., 7.])
        u = np.sqrt(masses / masses.sum())
        optical = np.kron(np.array([-u[1], u[0]])[:, None], np.eye(3))
        matrix = optical @ np.diag([-1.e-4, 0.5, 1.]) @ optical.T
        expected_translation = np.kron(u[:, None], np.eye(3))
        values, vectors = translation_eigensystem(matrix, masses, 1., 2)
        self.assertLess(values[0], 0)
        np.testing.assert_array_equal(values[1:4], 0)
        np.testing.assert_allclose(vectors[:, 1:4], expected_translation)
        residual = matrix + 1.e-6 * expected_translation @ expected_translation.T
        self.assertIsNone(translation_eigensystem(residual, masses, 1., 2))

    def test_gamma_does_not_suppress_nearby_physical_frequencies(self):
        cell = Structure(lattice=np.diag([2., 8., 8.]), coords=[[0, 0, 0]],
                         species=["Si"])
        matrix = np.diag([3, 1, 1])
        sc, idx, shifts = StructureBuilder.make_supercell(cell, matrix)
        ifc = np.zeros((1, 3, 3, 3))
        for j, shift in enumerate(shifts):
            ifc[0, :, j, :] = (2. if np.all(shift == 0) else -1.) * np.eye(3)
        fc = StrictForceConstants(cell, sc, matrix, idx, shifts, ifc)
        fc.apply_asr("simple")
        solver = StrictPhononSolver(fc)
        points = np.array([[0., 0., 0.], [1.e-4, 0., 0.], [0., 0., 0.]])
        np.testing.assert_array_equal(solver.solve_eigenvalues(points[0])[0], 0)
        np.testing.assert_array_equal(solver._solve_frequencies(points[2]), 0)
        frequencies = np.concatenate([values for _, values, _ in
                                      solver._iter_eigensolutions(points, False)])
        np.testing.assert_array_equal(frequencies[0], 0)
        self.assertTrue(np.all(frequencies[1] > 0))
        unfold = SupercellDynamicalMatrixSolver(
            UnfoldingMapper(fc, supercell_matrix=[3, 1, 1]),
        )
        folded, _ = unfold.solve(np.zeros(3))
        self.assertEqual(np.count_nonzero(folded == 0), 3)
        self.assertEqual(np.count_nonzero(folded > 0), 6)
        fc.apply_asr("none")
        fc.ifc[0, :, 0, :] -= 1e-12 * np.eye(3)
        self.assertTrue(np.all(solver.solve_eigenvalues(points[0])[0] < 0))


class BM4Tests(unittest.TestCase):
    def test_exact_model_recovers_parameters_and_pressure(self):
        known = (-3., 75., 4.4, -0.03, 17.)
        volumes = np.linspace(15., 19., 9)
        energies = eos_bm4_energy(volumes, *known)
        fitted = _fit_bm4_polynomial(
            volumes, energies, get_eos_bounds(volumes, energies, "bm4"),
        )
        np.testing.assert_allclose(fitted, known, atol=1e-10, rtol=1e-8)
        np.testing.assert_allclose(eos_bm4_pressure(volumes, *fitted[1:]),
                                   eos_bm4_pressure(volumes, *known[1:]),
                                   atol=1e-10, rtol=1e-8)

    def test_guard_rejects_out_of_window_and_rank_deficient(self):
        volumes = np.linspace(18., 21., 7)
        out_of_window = eos_bm4_energy(volumes, -3., 75., 4.4, -0.03, 17.)
        with self.assertRaisesRegex(ValueError, "interior"):
            _fit_bm4_polynomial(volumes, out_of_window,
                                get_eos_bounds(volumes, out_of_window, "bm4"))
        volumes = np.repeat(17., 7)
        with self.assertRaisesRegex(ValueError, "distinct"):
            _fit_bm4_polynomial(volumes, np.zeros(7), (None, None))


if __name__ == "__main__":
    unittest.main()
