"""Scientific invariants for task gates, planning, portable restart and bands."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from canvas.active_learning import planning
from canvas.active_learning.stopping import audit_rounds
from canvas.core.structure import Structure
from canvas.io.json_files import atomic_write
from canvas.potentials.empirical.lennard_jones import LennardJonesPotential
from canvas.validation.intervals import intervals
from canvas.validation.online import validate_online
from canvas.validation.recovery import restore_inputs
from canvas.validation.registry import _digest
from canvas.validation.schema import resolve_validation_params
from canvas.validation.suite import PANELS, run_suite
from canvas.validation.task_evidence import TASKS, evaluate_tasks, model_card


class TestReliability(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cell = Structure._from_native(
            np.eye(3) * 8,
            elements=["Ar", "Ar"],
            coords=[[0.0, 0.0, 0.0], [1.12, 0, 0]],
            coords_are_cartesian=True,
            pbc=(True,) * 3,
        )
        self.lj = LennardJonesPotential(0.1, 1.0, 2.5)

    def test_assessment_alias(self):
        from canvas.validation import run_assessment, run_validation
        from canvas.validation.doctor import run_doctor

        self.assertIs(run_doctor, run_assessment)
        expected = None
        for name in ("assess", "doctor"):
            for key in ("model_action", "automation"):
                settings = {
                    key: name if key == "model_action" else {"action": name},
                    "preset": "phonon",
                    "output_dir": str(self.root / name / key),
                    "auto_plot": False,
                }
                result = run_validation(self.cell, self.lj, settings)["automation"]
                self.assertEqual(result.pop("action"), name)
                self.assertEqual(result["verdict"], "INSUFFICIENT_EVIDENCE")
                if expected is None:
                    expected = result
                self.assertEqual(result, expected)
                if key == "automation":
                    self.assertEqual(settings[key], {"action": name})
            for other in ("doctor", "assess"):
                config = dict(model_action=name, automation={"action": other})
                resolve_validation_params(config)
                config["automation"]["preset"] = "phonon"
                with self.assertRaisesRegex(ValueError, "one preset"):
                    resolve_validation_params(dict(config, preset="gsfe"))
            with self.assertRaisesRegex(ValueError, "assessment request"):
                resolve_validation_params(
                    dict(model_action=name, automation={"action": "physical"})
                )

    def test_gate(self):
        cases = []
        data = dict(
            host=dict(
                elements=["Ar", "Ar"],
                positions=self.cell.cartesian_coords.tolist(),
                pbc=[True] * 3,
                lattice=self.cell.lattice.tolist(),
            ),
            models=dict(candidate=model_card(self.lj)),
            cases=cases,
        )
        for task, spec in TASKS.items():
            for key, unit in spec.items():
                if isinstance(unit, tuple):
                    unit = unit[0]
                x = {
                    "frequency": [-0.01, 4.0],
                    "relative_energies": [0.0, 0.1],
                    "soec": np.eye(6).tolist(),
                    "toec": np.zeros((6, 6, 6)).tolist(),
                    "group_velocity": [[1, 2, 3], [4, 5, 6]],
                    "fault_energy": [0.0, -0.4],
                }.get(key, [0.3, 0.4])
                axis = list(range(len(x)))
                cases.append(
                    dict(
                        task=task,
                        id=key,
                        property=key,
                        axis=axis,
                        material="Ar",
                        elements=["Ar"],
                        dimension="3D",
                        unit=unit,
                        crystal="test",
                        conditions="test",
                        reference=x,
                        source="synthetic",
                        evidence="gate only",
                        atol=1e-8,
                        predictions=dict(
                            candidate=dict(
                                values=x,
                                unit=unit,
                                axis=axis,
                                converged=True,
                                saddle_verified=True,
                            )
                        ),
                    )
                )

        def run():
            f = self.root / "tasks.json"
            atomic_write(f, data)
            cfg = dict(suite=f, name="all", missing=[])
            return evaluate_tasks(self.cell, self.lj, cfg), cfg["missing"]

        result, missing = run()
        self.assertFalse(missing or result["failures"])
        self.assertEqual(len(result["rows"]), len(cases))
        by = {c["property"]: c["predictions"]["candidate"] for c in cases}
        by["frequency"]["values"] = [0.01, 4.0]
        by["soec"]["values"] = (-np.eye(6)).tolist()
        by["relative_energies"]["values"] = [0.02, 0.01]
        by["enthalpy_barriers"]["saddle_verified"] = False
        result, missing = run()
        self.assertEqual(
            set(result["failures"]), {"frequency", "soec", "relative_energies"}
        )
        self.assertIn("enthalpy_barriers saddle verification", missing)
        by["frequency"]["axis"] = [1, 0]
        with self.assertRaises(ValueError):
            run()
        data["models"]["candidate"]["sigma"] = 2
        with self.assertRaisesRegex(ValueError, "model"):
            run()

    def test_intervals(self):
        f = self.root / "members.json"
        c = self.root / "held.json"
        axis = dict(alternatives=["a", "b"])
        members = [
            dict(
                id=str(i),
                source=f"m{i}",
                properties=dict(phase=dict(unit="eV/atom", values=[i, 1], axes=axis)),
            )
            for i in range(3)
        ]
        atomic_write(f, dict(members=members))
        held = dict(
            training_sources=["train"],
            member_ids=["0", "1", "2"],
            records=[
                dict(
                    source="s",
                    properties=dict(
                        phase=dict(
                            axes=axis,
                            unit="eV/atom",
                            reference=[1, 1],
                            predictions=[[0, 1], [1, 1], [2, 1]],
                        )
                    ),
                )
            ],
        )
        atomic_write(c, held)
        args = dict(members_file=f, bands=dict(calibration_file=c))
        result = intervals(args)["properties"]["phase"]
        self.assertEqual(result["calibration"]["status"], "insufficient_sources")
        np.testing.assert_array_equal(result["lowest_fraction"], [0.5, 0.5])
        held["records"][0]["source"] = "train"
        atomic_write(c, held)
        with self.assertRaisesRegex(ValueError, "source"):
            intervals(args)

    def test_budget(self):
        cfg = dict(seconds_budget=100, initial_seconds_per_label=20)
        self.assertEqual(planning.capacity(cfg, [], 20)["labels"], 5)
        old = [dict(measured_cost=dict(job_seconds=60), count=2)]
        self.assertEqual(planning.capacity(cfg, old, 20)["labels"], 1)
        self.assertEqual(planning.capacity(cfg, [{}], 20)["labels"], 0)
        cfg = dict(
            goals=dict(limits=dict(force_rmse=0.2)),
            planning=dict(targets={"limits.force_rmse": "X"}, patience=2),
        )
        sel = dict(property_acquisition=dict(adaptive=True, probes=[dict(name="X")]))
        planning.validate(cfg, sel, False)
        gain = dict(next_weights=dict(X=1, Y=1), realized=-0.2)
        first = planning.propose(
            cfg, dict(failed=["limits.force_rmse"], missing=[]), gain, []
        )
        self.assertEqual(first["priority"], "coverage")
        self.assertAlmostEqual(first["weights"]["X"], 4 / 3)
        self.assertFalse(first["stop"])
        self.assertTrue(
            planning.propose(
                cfg, dict(failed=[], missing=[]), gain, [dict(plan=first)]
            )["stop"]
        )

    def test_positive_and_veto(self):
        f = self.root / "observations.json"
        cfg = dict(
            rounds=2,
            min_random_audits=30,
            max_hit_rate=0.1,
            goals=dict(limits=dict(force_rmse=0.31), max_audit_upper=0.2),
        )
        row = dict(
            accepted=True,
            metrics=dict(limits=dict(force_rmse=0.3)),
            audits=30,
            hits=0,
            quarantined=0,
            remaining_candidates=0,
        )
        for n, status in [(0, "converged_within_scope"), (1, "continue")]:
            atomic_write(
                f, dict(convergence=cfg, rounds=[row, dict(row, quarantined=n)])
            )
            self.assertEqual(
                audit_rounds(None, None, dict(observations_file=f), self.root)[
                    "status"
                ],
                status,
            )

    def test_identity(self):
        steps = [dict(task="md", params={})]
        cfg = validate_online(dict(force_ev_a=0.5, portable=True), steps, self.cell)
        f = self.root / "resume.json"
        data = dict(
            task="md",
            version=1,
            index=0,
            scope="host",
            identity=dict(driver="a", members=["a"], settings={}),
            files={},
        )
        atomic_write(f, dict(data, checksum=_digest(data)))
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            restore_inputs(f, "changed", steps, ["a"], cfg)
        with self.assertRaisesRegex(ValueError, "Changed driver"):
            restore_inputs(f, "host", steps, ["b"], cfg)
        with self.assertRaisesRegex(ValueError, "boolean"):
            validate_online(dict(force_ev_a=0.5, portable=1), steps, self.cell)

    def test_panels(self):
        for name in PANELS:
            if name in {"standard", "all"}:
                continue
            p = resolve_validation_params(dict(model_action="benchmark", suite=name))
            self.assertEqual(p["automation"], dict(action="materials", panel=name))
            result = run_suite(None, None, dict(panel=name), self.root)
            self.assertIsNone(result["recommendation"]["selected"])
            self.assertTrue(result["property_validation"])
            self.assertTrue(
                all(
                    c["property"] in PANELS[name] for c in result["property_validation"]
                )
            )
        with self.assertRaises(ValueError):
            resolve_validation_params(dict(suite="unknown"))


if __name__ == "__main__":
    unittest.main()
