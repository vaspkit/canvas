"""Phase-one contract regressions on isolated, deterministic structures."""

import ast
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from canvas import Structure, StructureBuilder, from_config, read_poscar
from canvas.cli.discovery import operations
from canvas.controller import CalculateController
from canvas.core.structure import read_extxyz, write_extxyz
from canvas.core.task_policy import OFFLINE_TASKS, _UNFOLDING_TASKS
from canvas.eos.engine import EOSEngine
from canvas.io.checkpoint import reconstruct_structure, sanitize_for_json
from canvas.io.extxyz import read_frames
from canvas.io.json_config import task_specs
from canvas.io.plot_data import record_outputs, record_task
from canvas.md.result import MDResult
from canvas.md.trajectory import concat_extxyz_files
from canvas.potentials.factory import build_potential
from canvas.relax.engine import RelaxEngine
from canvas.train.dataset import unpack
from canvas.workflow.adapters import _result_data, input_ports, output_ports
from canvas.workflow.engine import WorkflowEngine


class ArchitectureTests(unittest.TestCase):
    """Verify known counterexamples without running MD or training."""

    def setUp(self):
        cwd = Path.cwd()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        os.chdir(directory.name)
        self.addCleanup(os.chdir, cwd)
        self.path = Path("atoms.extxyz")
        self.cell = Structure(np.eye(3) * 15, ["Ar", "Ar"],
                              [[.1, .1, .1], [.35, .1, .1]])
        self.cell.to_poscar("POSCAR")
        self.settings = dict(potential_type="lj", lj_epsilon=.01032,
                             lj_sigma=3.405, lj_cutoff=5.5)
        self.potential = build_potential(self.settings)

    def test_zbl_workflow(self):
        for i, radii in enumerate(({}, dict(zbl_inner=3.5, zbl_outer=4.5))):
            model = dict(self.settings, **radii)
            task = dict(schema_version="1.0", system=dict(
                task_type="single_point", input_structure="POSCAR"), potential=model)
            Path("task.json").write_text(json.dumps(task))
            reference = from_config("task.json").calculate.run()
            node = dict(id="pt", node_type="calculation", task_type="single_point",
                        potential=model, inputs=dict(structure="@inputs.structure"))
            graph = dict(workflow_version="1.0", output_directory=f"wf{i}",
                         inputs=dict(structure=dict(file="POSCAR", pbc_dimension=3)),
                         nodes=[node], outputs=dict(point="@pt.single_point_result"))
            result = WorkflowEngine(graph).run().outputs["point"]
            self.assertAlmostEqual(reference["energy"],
                                   (-.007975989310310938, .0523135076975287)[i], 13)
            for key in ("energy", "forces", "stress"):
                np.testing.assert_array_equal(result[key], reference[key])
        with self.assertRaises(ValueError):
            build_potential(dict(self.settings, zbl_inner=4., zbl_outer=3.))

    def test_snapshot(self):
        for backend in ("native", "bundled"):
            mask = np.ones((2, 3), bool)
            s = Structure(self.cell.lattice, self.cell.elements, self.cell.frac_coords,
                          backend=backend, selective_mask=mask)
            mask[0] = False
            self.assertTrue(s.selective_mask.all())
            calc = s.calculate.setup(potential=self.potential, quiet=True)
            first = calc.run()["energy"]
            s.frac_coords = [[.1, .1, .1], [.4, .1, .1]]
            self.assertNotEqual(first, calc.run()["energy"])
            self.assertEqual(calc.run()["energy"], self.potential.compute(s)[0])
            s.pbc = [True] * 3
            if backend == "bundled":
                s.pbc[1] = False
                self.assertEqual(s.pbc_dimension, 2)
            s.io_metadata = {"original": 42}
            restored = reconstruct_structure(sanitize_for_json(s))
            self.assertEqual(restored.io_metadata, s.io_metadata)
            np.testing.assert_array_equal(s.pbc, restored.pbc)

    def test_labels_and_velocities(self):
        self.cell.to_extxyz(self.path)
        self.assertTrue(np.isnan(unpack(next(read_frames(self.path)))[1]))
        self.cell.info["energy"] = -7.25
        self.cell.velocities = np.full((2, 3), .0123)
        self.cell.selective_mask[0] = False
        for kwargs, energy in (({}, -7.25), ({"energy": 0}, 0), ({"energy": -11}, -11)):
            self.cell.to_file(self.path, backend="native", **kwargs)
            cell, actual, *_ = unpack(next(read_frames(self.path)))
            self.assertEqual(actual, energy)
            np.testing.assert_allclose(cell.velocities, self.cell.velocities, atol=1e-15)
            np.testing.assert_array_equal(cell.selective_mask, self.cell.selective_mask)
            np.testing.assert_array_equal(cell.velocities, read_extxyz(self.path).velocities)
        self.cell.add_site_property("REF_forces", np.ones((2, 3)))
        self.cell.to_extxyz(self.path, forces=np.zeros((2, 3)))
        np.testing.assert_array_equal(unpack(next(read_frames(self.path)))[2], 0)
        expanded = StructureBuilder.make_supercell(self.cell, [2, 1, 1])[0]
        self.assertNotIn("energy", expanded.info)
        self.assertNotIn("REF_forces", expanded.site_properties)
        self.assertEqual(self.cell.info["energy"], -7.25)

    def test_poscar_boundaries(self):
        self.cell.frac_coords = [[.1, .1, -.1], [.35, .1, 1.2]]
        self.cell.selective_mask[0] = False
        self.cell.to_poscar("POSCAR")
        for key in ("dimension=2", "pbc_dimension=2", "lattice_dim='2D'",
                    "[system]\nlattice_dim='2D'"):
            Path("task.in").write_text("task_type=single_point\npotential_type=lj\n"+key)
            s = from_config("task.in")
            self.assertEqual(tuple(s.pbc), (True, True, False))
            np.testing.assert_allclose(s.frac_coords[:, 2], [-.1, 1.2])
        text = Path("POSCAR").read_text().splitlines()
        for flags in ("F F", "Y N ."):
            text[9] = "0 0 0 " + flags
            Path("POSCAR").write_text("\n".join(text) + "\n")
            with self.assertRaisesRegex(ValueError, "T/F"):
                read_poscar()

    @staticmethod
    def frame(t, reverse=False):
        rows = ["Ar 1 0 0 1 1 2 3\n", "Ar 4 0 0 2 4 5 6\n"]
        return ('2\nLattice="10 0 0 0 10 0 0 0 10" Unwrapped=T pbc="T T T" '
                f'Time={t} Properties=species:S:1:pos:R:3:id:I:1:forces:R:3\n'
                + "".join(rows[::-1] if reverse else rows))

    def test_identity(self):
        self.path.write_text("".join(self.frame(i, i % 2) for i in range(4)))
        md = MDResult.from_extxyz(self.path)
        np.testing.assert_array_equal(md.trajectory_coords[:, 0, 0], 1)
        np.testing.assert_array_equal(md.trajectory_forces[:, 0, 0], 1)
        for invalid in (self.frame(1).replace("T T T", "T Y T"),
                        self.frame(1).replace("0 2 4", "0 1 4"),
                        self.frame(1).replace("0 2 4", "0 3 4")):
            self.path.write_text(self.frame(0) + invalid)
            with self.assertRaises(ValueError):
                MDResult.from_extxyz(self.path)

    def test_atomic_and_overlap(self):
        a, b = Path("a"), Path("b")
        a.write_text(self.frame(0) + self.frame(1))
        for t in [1, 2]:
            b.write_text(self.frame(t, True) + self.frame(t+1))
            concat_extxyz_files([a, b], self.path)
            self.assertEqual(len(list(read_frames(self.path))), t+2)
        old = self.path.read_bytes()
        b.write_text("1\nTime=2\nAr 1\n")
        with self.assertRaises((ValueError, EOFError)):
            concat_extxyz_files([a, b], self.path)
        self.assertEqual(old, self.path.read_bytes())
        for invalid in (self.frame(1).replace("Ar 1 ", "Ar 2 "),
                        self.frame(1).replace("Time=1 ", ""), self.frame(0), ""):
            b.write_text(invalid)
            with self.assertRaises(ValueError):
                concat_extxyz_files([a, b], self.path)
            self.assertEqual(old, self.path.read_bytes())
        bad = self.cell.copy()
        bad.add_site_property("note", ["a b", "c"])
        with self.assertRaises(ValueError):
            write_extxyz(self.path, [self.cell, bad])
        self.assertEqual(old, self.path.read_bytes())

    def test_no_constructor_writes(self):
        path = Path("history.log")
        for p in (path, self.path):
            p.write_text("reserved")
        engine = RelaxEngine(self.cell, self.potential, output_logfile=str(path),
                             output_trajectory=str(self.path), print_interval=1,
                             traj_interval=1, overwrite_results=False, relax_cell=False)
        self.assertEqual(path.read_text(), "reserved")
        with self.assertRaises(FileExistsError):
            engine.run()
        for p in (path, self.path):
            self.assertEqual(p.read_text(), "reserved")

    def test_split_plot_preflight(self):
        for prop in ("pressure_volume", "energy_volume"):
            path = Path(f"x_eos_curve_{prop}.pdf")
            path.write_text("reserved")
            engine = EOSEngine(self.cell, self.potential, output_prefix="x",
                               overwrite_results=False, auto_plot=True)
            with patch.object(engine, "solve", side_effect=AssertionError):
                with self.assertRaises(FileExistsError):
                    engine.run()
            self.assertEqual(path.read_text(), "reserved")
            path.unlink()

    def test_retry_publication(self):
        engine = EOSEngine(self.cell, self.potential, output_prefix="x",
                           auto_plot=False, compare_all=False, relax_atoms=False,
                           eos_model="bm3")
        with patch("canvas.eos.result.EOSResult.save_dat", side_effect=OSError):
            with self.assertRaises(OSError):
                engine.run()
        self.assertIsNotNone(engine.result)
        self.assertEqual(engine.delivery, {"report": "completed", "data": "failed"})
        with patch.object(self.potential, "compute", side_effect=AssertionError), \
                patch.object(engine.result, "save_report", side_effect=AssertionError), \
                patch.object(engine.result, "plot", side_effect=AssertionError):
            engine.publish()
        self.assertTrue(Path("x_eos_data.dat").is_file())
        self.assertFalse(list(Path.cwd().glob("*.pdf")))

    def test_failed_delivery_receipt(self):
        from canvas.cli import run_task

        with patch("canvas.eos.result.EOSResult.save_dat", side_effect=OSError("disk")):
            with self.assertRaisesRegex(OSError, "disk"):
                run_task("eos", potential=self.settings, result_file="failure.json",
                         eos=dict(eos_model="bm3", compare_all=False, relax_atoms=False))
        receipt = json.loads(Path("failure.json").read_text())
        self.assertEqual(receipt["status"], "failed")
        row = receipt["data"]["tasks"][0]
        self.assertEqual(row["solve_status"], "completed")
        self.assertEqual(row["delivery"]["data"], "failed")
        self.assertIn("v0_ang3", row["scalars"])

    def test_plot_file_and_format(self):
        Path("PLOT.in").write_text("auto_plot = .FALSE.\nfigure_format = png\n")
        self.assertFalse(EOSEngine(self.cell, self.potential)._auto_plot)
        self.assertFalse(RelaxEngine(self.cell, self.potential)._auto_plot)
        target = Path("x_eos_curve_pressure_volume.png")
        target.write_bytes(b"reserved")
        engine = EOSEngine(self.cell, self.potential, output_prefix="x",
                           overwrite_results=False, auto_plot=True)
        with patch.object(engine, "solve", side_effect=AssertionError):
            with self.assertRaises(FileExistsError):
                engine.run()
        self.assertEqual(target.read_bytes(), b"reserved")

    def test_retry_report_and_plot(self):
        engine = EOSEngine(self.cell, self.potential, output_prefix="x",
                           auto_plot=True, compare_all=False, relax_atoms=False,
                           eos_model="bm3")
        before = set(Path.cwd().iterdir())
        result = engine.solve()
        self.assertEqual(before, set(Path.cwd().iterdir()))
        with patch.object(self.potential, "compute", side_effect=AssertionError):
            with patch.object(result, "save_report", side_effect=OSError):
                with self.assertRaises(OSError):
                    engine.publish()
            self.assertEqual(engine.delivery, {"report": "failed"})
            with patch.object(result, "plot", side_effect=OSError):
                with self.assertRaises(OSError):
                    engine.publish()
            self.assertEqual(engine.delivery["plot"], "failed")
            with patch.object(result, "save_dat", side_effect=AssertionError):
                engine.publish()
        self.assertEqual(set(engine.delivery.values()), {"completed"})
        self.assertEqual(len(list(Path.cwd().glob("*.pdf"))), 2)

    def test_failed_relaxation_blocks_chain(self):
        from types import SimpleNamespace

        failed = SimpleNamespace(converged=False, structure=self.cell)
        calc = self.cell.calculate.setup(potential=self.potential, quiet=True)
        with patch("canvas.relax.engine.RelaxEngine.run", return_value=failed):
            with self.assertRaisesRegex(RuntimeError, "did not converge"):
                calc.run(["relax", "single_point"], return_structure=True)

    def test_summary_is_explicit(self):
        data = dict(steps=[{"index": 1}], bad=float("nan"), x=np.ones(2))
        with record_outputs() as records:
            record_task("battery", data)
            data["x"][0] = 4
        self.assertEqual(set(records["tasks"][0]["omitted_fields"]), {"steps", "bad"})
        self.assertEqual(records["_arrays"]["0_x"][0], 1)
        self.assertIn("items", _result_data(dict(items=[object()]))["_omitted_fields"])

    def test_catalog(self):
        source = Path(sys.modules[CalculateController.__module__].__file__)
        tree = ast.parse(source.read_text())
        dispatch = next(n for n in ast.walk(tree)
                        if isinstance(n, ast.FunctionDef) and n.name == "_dispatch_task")
        names = set()
        for node in ast.walk(dispatch):
            if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
                continue
            test = node.test
            if getattr(test.left, "id", None) != "task":
                continue
            target = test.comparators[0]
            if getattr(target, "id", None) == "_UNFOLDING_TASKS":
                names.update(_UNFOLDING_TASKS)
            elif getattr(target, "id", None) == "OFFLINE_TASKS":
                for name in OFFLINE_TASKS:
                    module = import_module(f"canvas.{name}")
                    self.assertTrue(callable(getattr(module, f"run_{name}")))
                names.update(OFFLINE_TASKS)
            else:
                names.update(n.value for n in ast.walk(target)
                             if isinstance(n, ast.Constant))
        for task, op in operations().items():
            if op["family"] == "calculation":
                self.assertIn(task, names)
                self.assertIsNotNone(task_specs(task))
                self.assertIsInstance(input_ports(task), set)
                self.assertIn(task + "_result", output_ports(task))

    def test_import_side_effects(self):
        subprocess.run([sys.executable, "-c", """
import logging, sys
import canvas
assert logging.getLogger('mace').level == 0
assert 'matplotlib.pyplot' not in sys.modules
before = canvas.Structure.get_spacegroup_info
import canvas.phonon.engine
assert canvas.Structure.get_spacegroup_info is before
"""], check=True)
