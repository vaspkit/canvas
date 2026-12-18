"""Analytic, periodic and atomic-term tests for the native Lennard-Jones backend."""

from itertools import product
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from canvas.core.structure import Structure
from canvas.potentials import _lj_kernel
from canvas.potentials.lennard_jones import LennardJonesPotential


def _reference_cluster(coords, epsilon, sigma, cutoff):
    """Explicit O(N^2) pair loop used as the reference for small clusters."""
    coords = np.asarray(coords, dtype=float)
    n = len(coords)
    energy = 0.0
    forces = np.zeros_like(coords)
    virial = np.zeros((3, 3))
    shift = 4.0 * epsilon * ((sigma / cutoff) ** 12 - (sigma / cutoff) ** 6)
    for i in range(n):
        for j in range(i + 1, n):
            delta = coords[i] - coords[j]
            r2 = float(delta @ delta)
            if r2 >= cutoff * cutoff or r2 <= 1e-20:
                continue
            sixth = (sigma * sigma / r2) ** 3
            pair_energy = 4.0 * epsilon * (sixth * sixth - sixth) - shift
            pair_force = 24.0 * epsilon * (2.0 * sixth * sixth - sixth) / r2 * delta
            energy += pair_energy
            forces[i] += pair_force
            forces[j] -= pair_force
            virial += np.outer(delta, pair_force)
    return energy, forces, virial


class LennardJonesTests(unittest.TestCase):
    def setUp(self):
        self.potential = LennardJonesPotential(
            epsilon=1.0, sigma=2.4, cutoff=6.0
        )
        rng = np.random.default_rng(7)
        points = []
        while len(points) < 12:
            candidate = rng.uniform(-5.0, 5.0, 3)
            if all(np.linalg.norm(candidate - p) >= 2.5 for p in points):
                points.append(candidate)
        points = np.asarray(points)
        self.coords = points
        self.cluster = Structure(
            lattice=20.0 * np.eye(3),
            species=["Ar"] * len(points),
            coords=points,
            coords_are_cartesian=True,
            pbc=[False, False, False],
        )

    def test_cluster_matches_explicit_pair_loop(self):
        energy, forces, stress = self.potential.compute(self.cluster)
        ref_energy, ref_forces, ref_virial = _reference_cluster(
            self.coords,
            self.potential.epsilon,
            self.potential.sigma,
            self.potential.cutoff,
        )
        np.testing.assert_allclose(energy, ref_energy, atol=1e-10, rtol=1e-11)
        np.testing.assert_allclose(forces, ref_forces, atol=1e-11, rtol=1e-11)
        self.assertIsNone(stress)

    def test_periodic_orthogonal_and_triclinic_match_supercell_reference(self):
        cell = np.diag([10.0, 10.0, 10.0])
        coords = np.array([[1.0, 1.0, 1.0], [4.2, 1.0, 1.0], [1.0, 4.2, 1.0]])
        for lattice in (cell, np.array([[10.0, 0.0, 0.0], [1.2, 10.0, 0.0], [0.5, 0.8, 10.0]])):
            with self.subTest(lattice=lattice):
                struct = Structure(
                    lattice=lattice,
                    species=["Ar"] * len(coords),
                    coords=coords,
                    coords_are_cartesian=True,
                    pbc=[True, True, True],
                )
                energy, forces, stress = self.potential.compute(struct)
                # Compare against explicit image sum in a 3x3x3 supercell.
                ref_energy = 0.0
                ref_forces = np.zeros_like(coords)
                ref_virial = np.zeros((3, 3))
                shift = 4.0 * self.potential.epsilon * (
                    (self.potential.sigma / self.potential.cutoff) ** 12
                    - (self.potential.sigma / self.potential.cutoff) ** 6
                )
                for i in range(len(coords)):
                    for j in range(len(coords)):
                        for image in product((-1, 0, 1), repeat=3):
                            if i == j and image == (0, 0, 0):
                                continue
                            delta = coords[i] - coords[j] + np.asarray(image) @ lattice
                            r2 = float(delta @ delta)
                            if r2 >= self.potential.cutoff ** 2 or r2 <= 1e-20:
                                continue
                            sixth = (self.potential.sigma ** 2 / r2) ** 3
                            pair_energy = 4.0 * self.potential.epsilon * (
                                sixth * sixth - sixth
                            ) - shift
                            pair_force = (
                                24.0
                                * self.potential.epsilon
                                * (2.0 * sixth * sixth - sixth)
                                / r2
                                * delta
                            )
                            ref_energy += 0.5 * pair_energy
                            ref_forces[i] += pair_force
                            ref_virial += 0.5 * np.outer(delta, pair_force)
                np.testing.assert_allclose(energy, ref_energy, atol=1e-10, rtol=1e-11)
                np.testing.assert_allclose(forces, ref_forces, atol=1e-11, rtol=1e-11)
                expected_stress = -ref_virial / struct.volume
                np.testing.assert_allclose(stress, expected_stress, atol=1e-10, rtol=1e-11)

    def test_atomic_energy_virial_sums_to_total(self):
        sites, tensors = self.potential.atomic_energy_virial(self.cluster)
        energy, forces, stress = self.potential.compute(self.cluster)
        self.assertAlmostEqual(float(np.sum(sites)), energy, places=10)
        self.assertEqual(sites.shape, (len(self.coords),))
        self.assertEqual(tensors.shape, (len(self.coords), 3, 3))

    def test_energy_shift_and_overlap_validation(self):
        struct = Structure(
            lattice=20.0 * np.eye(3),
            species=["Ar", "Ar"],
            coords=[[0.0, 0.0, 0.0], [2.4 * 2 ** (1 / 6), 0.0, 0.0]],
            coords_are_cartesian=True,
            pbc=[False, False, False],
        )
        energy, _, _ = self.potential.compute(struct)
        expected = -self.potential.epsilon - self.potential.v_shift
        self.assertAlmostEqual(energy, expected, places=11)

        overlap = Structure(
            lattice=20.0 * np.eye(3),
            species=["Ar", "Ar"],
            coords=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            coords_are_cartesian=True,
            pbc=[False, False, False],
        )
        with self.assertRaisesRegex(ValueError, "Coincident atoms"):
            self.potential.compute(overlap)

    def test_nonfinite_coordinates_raise_value_error(self):
        class BrokenGeometry:
            elements = ["Ar", "Ar"]
            num_atoms = 2
            pbc = np.array([False, False, False])
            lattice = 20.0 * np.eye(3)
            cartesian_coords = np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0]])
            volume = 8000.0

        with self.assertRaisesRegex(ValueError, "Expected finite"):
            self.potential.compute(BrokenGeometry())

    def test_float32_compute(self):
        potential = LennardJonesPotential(
            epsilon=1.0, sigma=2.4, cutoff=6.0, tensor_dtype="float32"
        )
        energy, forces, _ = potential.compute(self.cluster)
        self.assertIsInstance(energy, float)
        self.assertEqual(forces.dtype, np.float32)
        np.testing.assert_allclose(forces, self.potential.compute(self.cluster)[1], atol=1e-5)

    def test_optional_c_kernel_matches_numpy_and_falls_back(self):
        with mock.patch.dict(os.environ, {"CANVAS_LJ_KERNEL": "0"}):
            _lj_kernel.reset_kernel_cache()
            try:
                available, _ = _lj_kernel.kernel_status()
                self.assertFalse(available)
                e_numpy, f_numpy, _ = self.potential.compute(self.cluster)
            finally:
                _lj_kernel.reset_kernel_cache()

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CANVAS_LJ_KERNEL", None)
            os.environ["CANVAS_LJ_CACHE_DIR"] = tmp
            _lj_kernel.reset_kernel_cache()
            try:
                available, _ = _lj_kernel.kernel_status()
                if available:
                    with mock.patch.object(
                        _lj_kernel, "energy_forces", wraps=_lj_kernel.energy_forces
                    ) as spy:
                        e_c, f_c, _ = self.potential.compute(self.cluster)
                    self.assertGreaterEqual(spy.call_count, 1)
                    np.testing.assert_allclose(e_c, e_numpy, atol=1e-10, rtol=1e-11)
                    np.testing.assert_allclose(f_c, f_numpy, atol=1e-11, rtol=1e-11)
                else:
                    # No compiler in this environment: the NumPy fallback still works.
                    e_c, f_c, _ = self.potential.compute(self.cluster)
                    np.testing.assert_allclose(e_c, e_numpy, atol=1e-10, rtol=1e-11)
                    np.testing.assert_allclose(f_c, f_numpy, atol=1e-11, rtol=1e-11)
            finally:
                _lj_kernel.reset_kernel_cache()


    def test_c_kernel_uses_numpy_for_pairs_at_cutoff_boundary(self):
        potential = LennardJonesPotential(epsilon=1.0, sigma=1.0, cutoff=2.5)
        # This oblique pair rounds to exactly the cutoff in NumPy on x86-64.
        vectors = [
            [np.nextafter(2.5, 0.0), 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [np.nextafter(2.5, np.inf), 0.0, 0.0],
            [-1.636342550643748, 1.8539799611554608, 0.36761577847898314],
        ]
        with tempfile.TemporaryDirectory() as cache, mock.patch.dict(
            os.environ, {"CANVAS_LJ_KERNEL": "1", "CANVAS_LJ_CACHE_DIR": cache}
        ):
            available, reason = _lj_kernel.kernel_status()
            if not available:
                self.skipTest(reason)
            try:
                for vector in vectors:
                    with self.subTest(vector=vector):
                        struct = Structure(
                            lattice=np.eye(3),
                            species=["Ar", "Ar"],
                            coords=[[0., 0., 0.], vector],
                            coords_are_cartesian=True,
                            pbc=[False, False, False],
                        )
                        self.assertIsNone(_lj_kernel.energy_forces(
                            struct.cartesian_coords, potential.epsilon,
                            potential.sigma, potential.cutoff, potential.v_shift,
                        ))
                        energy, forces, _ = potential.compute(struct)
                        with mock.patch.dict(os.environ, {"CANVAS_LJ_KERNEL": "0"}):
                            expected, ref_forces, _ = potential.compute(struct)
                        self.assertEqual(energy, expected)
                        np.testing.assert_array_equal(forces, ref_forces)
            finally:
                _lj_kernel.reset_kernel_cache()


    def test_stale_cached_kernel_is_rebuilt_when_compiler_available(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CANVAS_LJ_KERNEL", None)
            os.environ["CANVAS_LJ_CACHE_DIR"] = tmp
            target = _lj_kernel._cache_path(_lj_kernel._SOURCE_PATH.read_bytes())
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"not a shared library")
            _lj_kernel.reset_kernel_cache()
            try:
                available, reason = _lj_kernel.kernel_status()
                if _lj_kernel._find_compiler() is None:
                    self.assertFalse(available)
                else:
                    self.assertTrue(available, reason)
                    self.assertNotEqual(target.read_bytes(), b"not a shared library")
            finally:
                _lj_kernel.reset_kernel_cache()


if __name__ == "__main__":
    unittest.main()
