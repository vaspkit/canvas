"""Contract tests for the optional HyFF potential adapter.

The ``hyff`` package is optional and not installed in the CI environment, so a
minimal fake module exercises loading, inputs and the energy/force/stress
contract without Torch.
"""

import hashlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from canvas.core.structure import Structure
from canvas.potentials import get_potential, list_available_potentials
from canvas.potentials.capabilities import check_potential
from canvas.potentials.hyff import HyFFPotential


class FakeHyFFModel:
    """Record calls and return deterministic arrays."""

    def __init__(self, stress=None):
        self.calls = []
        self.stress = (
            np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
            if stress is None
            else np.asarray(stress, dtype=float)
        )

    def energy_forces(self, positions, numbers, cell=None, charge=0, multiplicity=1):
        self.calls.append(("ef", positions.copy(), numbers.copy(), cell, charge, multiplicity))
        n = len(numbers)
        energy = -2.5 - 0.1 * n
        forces = np.arange(n * 3, dtype=float).reshape(n, 3) * 0.01
        return energy, forces

    def energy_forces_stress(self, positions, numbers, cell, charge=0, multiplicity=1, *, voigt=True):
        self.calls.append(("efs", positions.copy(), numbers.copy(), np.asarray(cell).copy(),
                           charge, multiplicity, voigt))
        n = len(numbers)
        energy = -3.5 - 0.1 * n
        forces = np.arange(n * 3, dtype=float).reshape(n, 3) * 0.02
        return energy, forces, self.stress.copy()


def _fake_module(inner, loaded):
    module = types.ModuleType("hyff")
    module.__version__ = "1.5.0"

    def load(*, weights, device):
        loaded.append((weights, device))
        return inner

    module.load = load
    return module


class HyFFPotentialTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model_file = Path(self.tmp.name) / "weights.safetensors"
        self.model_file.write_bytes(b"hyff-checkpoint-bytes")
        lattice = 10.0 * np.eye(3)
        self.periodic = Structure(
            lattice=lattice,
            species=["Si", "Si"],
            coords=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            coords_are_cartesian=True,
            pbc=[True, True, True],
        )
        self.cluster = Structure(
            lattice=lattice,
            species=["Si", "O"],
            coords=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            coords_are_cartesian=True,
            pbc=[False, False, False],
        )

    def _load(self, inner=None, loaded=None):
        inner = FakeHyFFModel() if inner is None else inner
        loaded = [] if loaded is None else loaded
        module = _fake_module(inner, loaded)
        context = mock.patch.dict(sys.modules, {"hyff": module})
        context.start()
        self.addCleanup(context.stop)
        potential = HyFFPotential(model_path=self.model_file, device="cpu")
        return potential, inner, loaded

    def test_factory_and_registry(self):
        self.assertIn("hyff", list_available_potentials())
        inner = FakeHyFFModel()
        loaded = []
        with mock.patch.dict(sys.modules, {"hyff": _fake_module(inner, loaded)}):
            potential = get_potential(
                "hyff", model_path=str(self.model_file), device="cpu"
            )
            self.assertIsInstance(potential, HyFFPotential)
            self.assertEqual(loaded, [(str(self.model_file.resolve()), "cpu")])
            with self.assertRaisesRegex(ValueError, "tensor_dtype must be auto"):
                get_potential(
                    "hyff", model_path=str(self.model_file), tensor_dtype="float32"
                )
        self.assertEqual(potential.device, "cpu")
        self.assertEqual(potential.package_version, "1.5.0")
        self.assertIsNone(getattr(potential, "cutoff", None))

    def test_periodic_energy_forces_stress(self):
        potential, inner, _ = self._load()
        energy, forces, stress = potential.compute(self.periodic)
        self.assertAlmostEqual(energy, -3.7)
        np.testing.assert_allclose(
            forces, np.arange(6, dtype=float).reshape(2, 3) * 0.02
        )
        expected = inner.stress.copy()
        np.testing.assert_allclose(stress, 0.5 * (expected + expected.T))
        self.assertEqual(stress.shape, (3, 3))
        kind, positions, numbers, cell, charge, multiplicity, voigt = inner.calls[0]
        self.assertEqual(kind, "efs")
        self.assertFalse(voigt)
        np.testing.assert_allclose(positions, self.periodic.cartesian_coords)
        np.testing.assert_array_equal(numbers, [14, 14])
        np.testing.assert_allclose(cell, self.periodic.lattice)
        self.assertEqual((charge, multiplicity), (0.0, 1))

        energy, forces, stress = potential.compute(
            self.periodic, compute_forces=False, compute_stress=False
        )
        self.assertIsNone(forces)
        self.assertIsNone(stress)
        self.assertEqual(inner.calls[-1][0], "ef")
        self.assertEqual(len(inner.calls), 2)

    def test_isolated_cluster_uses_cell_none(self):
        potential, inner, _ = self._load()
        energy, forces, stress = potential.compute(self.cluster)
        self.assertAlmostEqual(energy, -2.7)
        self.assertIsNone(stress)
        np.testing.assert_allclose(
            forces, np.arange(6, dtype=float).reshape(2, 3) * 0.01
        )
        kind, _, numbers, cell, _, _ = inner.calls[0]
        self.assertEqual(kind, "ef")
        self.assertIsNone(cell)
        np.testing.assert_array_equal(numbers, [14, 8])

    def test_mixed_periodicity_is_rejected(self):
        potential, inner, _ = self._load()
        mixed = Structure(
            lattice=10.0 * np.eye(3),
            species=["Si"],
            coords=[[1.0, 1.0, 1.0]],
            coords_are_cartesian=True,
            pbc=[True, True, False],
        )
        with self.assertRaisesRegex(ValueError, "isolated .* fully periodic"):
            potential.compute(mixed)
        self.assertEqual(inner.calls, [])

    def test_missing_checkpoint_fails_before_import(self):
        missing = Path(self.tmp.name) / "absent.safetensors"
        with mock.patch.dict(sys.modules, {"hyff": None}):
            with self.assertRaises(FileNotFoundError):
                HyFFPotential(model_path=missing)

    def test_missing_hyff_package_reports_install_hint(self):
        with mock.patch.dict(sys.modules, {"hyff": None}):
            with self.assertRaisesRegex(ImportError, "hyff"):
                HyFFPotential(model_path=self.model_file)

    def test_empty_checkpoint_is_rejected(self):
        empty = Path(self.tmp.name) / "empty.safetensors"
        empty.write_bytes(b"")
        loaded = []
        with mock.patch.dict(sys.modules, {"hyff": _fake_module(FakeHyFFModel(), loaded)}):
            with self.assertRaisesRegex(ValueError, "Empty HyFF checkpoint"):
                HyFFPotential(model_path=empty)

    def test_checkpoint_change_during_load_is_rejected(self):
        module = types.ModuleType("hyff")
        module.__version__ = "1.5.0"

        def load(*, weights, device):
            Path(weights).write_bytes(b"changed-during-load")
            return FakeHyFFModel()

        module.load = load
        with mock.patch.dict(sys.modules, {"hyff": module}):
            with self.assertRaisesRegex(ValueError, "changed while the model was loading"):
                HyFFPotential(model_path=self.model_file)

    def test_capabilities_record_checkpoint_and_properties(self):
        potential, _, _ = self._load()
        digest = hashlib.sha256(self.model_file.read_bytes()).hexdigest()
        info = check_potential(potential, self.periodic)
        self.assertEqual(info["backend"], "HyFFPotential")
        self.assertEqual(info["device"], "cpu")
        self.assertEqual(info["files"]["model"]["sha256"], digest)
        self.assertIn("stress", info["properties"])
        self.assertIn("virial", info["properties"])
        self.assertEqual(info["settings"]["potential_type"], "hyff")
        self.assertNotIn("heat_current", info["properties"])

        isolated = check_potential(potential, self.cluster)
        self.assertNotIn("stress", isolated["properties"])
        self.assertNotIn("virial", isolated["properties"])

        self.model_file.write_bytes(b"tampered-after-load")
        with self.assertRaisesRegex(ValueError, "HyFF checkpoint changed"):
            check_potential(potential, self.periodic)


if __name__ == "__main__":
    unittest.main()
