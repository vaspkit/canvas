"""GPW interface checks only. Physical Si validation uses examples/gpw_si."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from canvas.cli import run_task
from canvas.core.structure import Structure
from canvas.potentials import GPWPotential, check_potential, get_potential
from canvas.potentials.factory import build_potential


class GPWAdapterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.structure = Structure(5 * np.eye(3), ["Si"], [[0.1, 0.2, 0.3]])
        self.structure.to_file(self.root / "POSCAR")
        self.params = dict(gpw_basis_file=self.root / "basis",
                           gpw_potential_file=self.root / "pseudo", gpw_cutoff=144.)
        for key in ("gpw_basis_file", "gpw_potential_file"):
            self.params[key].write_text("Interface test only")
        self.gpw = Mock()
        stub = patch.dict(sys.modules, {"adonis.methods.gpw": self.gpw})
        stub.start()
        self.addCleanup(stub.stop)

    def test_preflight_has_no_solver_side_effect(self):
        options = dict(potential_type="gpw", gpw_basis_file="basis",
                       gpw_potential_file="pseudo")
        result = run_task("single_point", base_dir=self.root,
                          potential=options, validate_only=True)
        self.assertEqual(result["status"], "validated")
        with self.assertRaisesRegex(ValueError, "3D periodic"):
            run_task("single_point", base_dir=self.root, potential=options,
                     system={"lattice_dim": "2D"}, validate_only=True)
        self.gpw.Calculator.assert_not_called()

    def test_kmesh(self):
        for value in ("2 3 4", [2, 3, 4], (2, 3, 4)):
            model = get_potential("gpw", **self.params, gpw_kmesh=value)
            self.assertEqual(self.gpw.Calculator.call_args.kwargs["kmesh"], (2, 3, 4))
            self.assertEqual(model.config["kpoints"], "Monkhorst-Pack")
        for value in ("-1 1 1", "1.0 2 2", "1 1", (0, 2, 3), (True, 2, 2), 2):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "gpw_kmesh"):
                GPWPotential.inputs(dict(self.params, gpw_kmesh=value))
        model = get_potential("gpw", **self.params)
        self.assertNotIn("kmesh", self.gpw.Calculator.call_args.kwargs)
        self.assertEqual(model.config["kpoints"], "Gamma")

    def test_carbon_requires_explicit_element(self):
        obj = Structure(4*np.eye(3), ["C", "C"], [[0, 0, 0], [.25, .25, .25]])
        adapter = get_potential("gpw", gpw_element="C", **self.params)
        self.assertEqual(self.gpw.Calculator.call_args.kwargs["element"], "C")
        adapter.validate_structure(obj)
        with self.assertRaises(ValueError):
            adapter.validate_structure(self.structure)
        with self.assertRaises(ValueError):
            adapter.validate_structure(Structure(4*np.eye(3), ["Si", "C"], obj.frac_coords))
        with self.assertRaisesRegex(ValueError, "gpw_element"):
            get_potential("gpw", gpw_element="Ge", **self.params)
        obj.to_file(self.root / "POSCAR")
        options = dict(potential_type="gpw", gpw_element="C", gpw_basis_file="basis",
                       gpw_potential_file="pseudo")
        result = run_task("single_point", base_dir=self.root,
                          potential=options, validate_only=True)
        self.assertEqual(result["status"], "validated")

    def test_kinds_and_spin_options(self):
        table = '{"FeA":{"element":"Fe","basis":"dz","potential":"p"}}'
        model = get_potential("gpw", **self.params, gpw_kinds=table, gpw_site_kinds="FeA",
                              gpw_temperature=3000., gpw_magnetization="free", gpw_moments="2",
                              gpw_kpoints="[[0,0,0,1]]", gpw_warm_start="previous")
        model.validate_structure(Structure(4*np.eye(3), ["Fe"], [[0., 0., 0.]]))
        with self.assertRaisesRegex(ValueError, "KIND|gpw_site_kinds"):
            model.validate_structure(self.structure)
        args = self.gpw.Calculator.call_args.kwargs
        self.assertEqual(args["kpoints"], [[0, 0, 0, 1]])
        self.assertEqual(args["moments"], [2.])
        self.assertEqual(args["warm_start"], "previous")
        self.assertEqual(args["kinds"]["FeA"]["element"], "Fe")
        with self.assertRaises(ValueError):
            get_potential("gpw", **self.params, gpw_kinds=table, gpw_site_kinds="FeB")

    def test_ini_scalar_spin_seed(self):
        for value in (2, -1.5, "2", [2.0]):
            model = get_potential("gpw", **self.params, gpw_temperature=3000.,
                                  gpw_magnetization="free", gpw_moments=value)
            model.validate_structure(self.structure)
            self.assertEqual(self.gpw.Calculator.call_args.kwargs["moments"],
                             [-1.5] if value == -1.5 else [2.0])

    def test_mcp_long_kpoints_and_real_symlink(self):
        from canvas.mcp import _Server
        server = _Server(self.root, allow_execute=False, allowed=[], vasp_executable=None)
        server._check_paths({"gpw_kpoints": "[" + "[0,0,0,0.01],"*99 + "[0,0,0,0.01]]"}, self.root)
        link = self.root / "outside"
        link.symlink_to(self.root.parent)
        with self.assertRaisesRegex(ValueError, "outside"):
            server._check_paths({"gpw_basis_file": "outside"}, self.root)

    def test_contract(self):
        backend = get_potential("gpw", **self.params)
        self.assertIsInstance(backend, GPWPotential)
        model = self.gpw.Calculator.return_value
        forces = np.array([[1., -2., 3.]])
        stress = np.array([[1., 4., 5.], [4., 2., 6.], [5., 6., 3.]])
        model.compute.return_value = (-1., forces, stress)
        energy, returned, tensor = backend.compute(self.structure)
        self.assertEqual(energy, -1.)
        np.testing.assert_equal(tensor, stress)
        np.testing.assert_equal(returned, forces)
        cell, pos, z = model.compute.call_args.args
        np.testing.assert_equal(cell, self.structure.lattice)
        np.testing.assert_allclose(pos, [[0.5, 1., 1.5]])
        np.testing.assert_equal(z, [14])
        self.assertEqual(backend.compute(self.structure, False, False), (-1., None, None))
        info = check_potential(backend, self.structure, forces=True, stress=True)
        self.assertEqual(set(info["files"]), {"basis", "potential"})
        self.assertEqual(info["precision"], "float64")
        self.assertIn("virial", info["properties"])
        self.params["gpw_basis_file"].write_text("changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            backend.compute(self.structure)

    def test_unsupported_requests(self):
        for key, value in (("compute_device", "cuda"), ("tensor_dtype", "float32"),
                           ("zbl_outer", 2.), ("gpw_cutoff", float("inf"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                get_potential("gpw", **{**self.params, key: value})
        with self.assertRaisesRegex(FileNotFoundError, "gpw_potential_file"):
            get_potential("gpw", gpw_basis_file=self.params["gpw_basis_file"])
        self.gpw.Calculator.assert_not_called()

    def test_invalid_structure_and_missing_derivatives(self):
        backend = build_potential(dict(self.params, potential_type="gpw"))
        for struct in (Structure(np.eye(3), ["C"], [[0, 0, 0]]),
                       Structure(np.eye(3), ["Si"], [[0, 0, 0]], pbc_dimension=2)):
            with self.assertRaises(ValueError):
                check_potential(backend, struct)
        model = self.gpw.Calculator.return_value
        model.compute.assert_not_called()
        model.compute.return_value = (1., np.ones((1, 3)), None)
        with self.assertRaisesRegex(ValueError, "stress"):
            backend.compute(self.structure)
        model.compute.side_effect = RuntimeError("SCF did not converge")
        with self.assertRaisesRegex(RuntimeError, "SCF"):
            backend.compute(self.structure)
