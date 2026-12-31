"""Small analytic checks for live assessment, replay, holdouts and training."""

from tempfile import TemporaryDirectory
import unittest
from pathlib import Path

import numpy as np

from canvas.active_learning import planning
from canvas.core.structure import Structure
from canvas.potentials.empirical.lennard_jones import LennardJonesPotential
from canvas.potentials.ensemble import EnsemblePotential
from canvas.validation import holdout
from canvas.validation.extended import run_extended
from canvas.validation.intervals import reduce_bands
from canvas.validation.live import benchmark
from canvas.validation.online import validate_online
from canvas.validation.recovery import Evaluations
from canvas.validation.schema import resolve_validation_params


class ReliabilityTest(unittest.TestCase):
    def setUp(self):
        self.model = LennardJonesPotential(0.1, 1.0, 2.5)
        self.cell = Structure._from_native(
            np.eye(3) * 8, ["Ar", "Ar"], [[0.0, 0.0, 0.0], [1.12, 0.0, 0.0]], True
        )

    def test_live_and_archive(self):
        legacy = dict(action="materials", panel="standard")
        self.assertEqual(
            resolve_validation_params(dict(suite="standard"))["automation"], legacy
        )
        req = resolve_validation_params(dict(suite="quick"))
        self.assertEqual(
            resolve_validation_params(req)["automation"], req["automation"]
        )
        with self.assertRaises(ValueError):
            resolve_validation_params(dict(live=True, suite="phonon"))
        r = 1.12
        x = r**-6
        f = 2.4 * (2 * x * x - x) / r
        target = dict(
            source="analytic pair", value=[[-f, 0, 0], [f, 0, 0]], atol=1.0e-10
        )
        opts = dict(targets=dict(input=dict(force=dict(forces_ev_a=target))))
        result = benchmark(self.cell, self.model, opts)
        row = result["cases"][0]
        self.assertLess(row["values"]["derivative_error_ev_a"], 1.0e-5)
        self.assertEqual(
            row["model_id"], result["recommendations"]["force"]["selected"]
        )
        for settings in ({}, dict(opts, max_seconds=1.0e-15)):
            self.assertIsNone(
                benchmark(self.cell, self.model, settings)["recommendations"]["force"][
                    "selected"
                ]
            )
        target["value"] = [f]
        with self.assertRaises(ValueError):
            benchmark(self.cell, self.model, opts)

    def test_molecular_hessian_does_not_depend_on_optional_compiler(self):
        from unittest.mock import patch

        from canvas.potentials.empirical import _lj_kernel

        cfg = dict(panel="standard", materials=["H2O"], tasks=["phonon"])
        with patch.object(_lj_kernel, "energy_forces", side_effect=AssertionError):
            report = benchmark(self.cell, self.model, cfg)
        modes = report["cases"][0]["values"]["gamma_thz"]
        self.assertEqual(len(modes), 9)
        self.assertLess(modes[0], -1.)
        self.assertGreater(modes[-1], 1.)

    def test_ordered_recovery(self):
        history = Evaluations([])
        args = dict(struct=self.cell)
        calls = []

        def compute(struct):
            calls.append(1)
            return self.model.compute(struct)

        e, f, s = history.evaluate("compute", compute, args)
        f[:] = 0.0
        replay = Evaluations(history.entries)
        with self.assertRaises(ValueError):
            replay.finish()
        for name, changed in (
            ("compute_batch", args),
            ("compute", dict(args, compute_forces=False)),
        ):
            with self.assertRaisesRegex(ValueError, "Changed scan"):
                replay.evaluate(name, compute, changed)
        actual = replay.evaluate("compute", compute, args)
        np.testing.assert_array_equal(actual[1], self.model.compute(self.cell)[1])
        self.assertEqual(actual[0], e)
        self.assertEqual((len(calls), replay.finish()), (1, 1))
        with self.assertRaises(ValueError):
            validate_online(
                dict(reuse_evaluations=True, force_ev_a=0.1),
                [dict(task="relax", params={})],
                self.cell,
            )

    def test_source_blocking_and_rates(self):
        audit = dict(
            training_sources=["base"],
            bank_sources=["base"],
            minimum_sources=2,
            max_false_alarm=0.1,
            max_miss=0.1,
            coordination_cutoff=2.0,
            distance_limit=1.0,
        )
        with self.assertRaises(ValueError):
            holdout.validate(
                audit, dict(calibration_groups=["cal"], test_groups=["base"])
            )
        rows = [
            dict(source="a", error=0.25, raw=False),
            dict(source="a", error=0.21, raw=True),
            dict(source="b", error=0.05, raw=True),
        ]
        score = holdout._rates(rows, audit, 0.2, "raw")
        self.assertFalse(score["accepted"])
        for key in ("miss", "false_alarm"):
            self.assertEqual(score[key]["count"], 1)
            self.assertEqual(score[key]["exceedances"], 1)

    def test_live_dispersion(self):
        # A monomer pair at the LJ equilibrium separation has one nonzero
        # radial mode. Compare its reduced-mass curvature and retain all modes.
        from canvas.constants import EV_AMU_ANG2_TO_THZ

        r = 2 ** (1 / 6)
        self.cell.cartesian_coords = np.array([[0.0, 0.0, 0.0], [r, 0.0, 0.0]])
        models = EnsemblePotential([self.model, LennardJonesPotential(0.2, 1.0, 2.5)])
        with TemporaryDirectory() as tmp:
            report = run_extended(
                self.cell,
                models,
                dict(
                    properties=dict(
                        phonon=dict(qpoints=[[0.0, 0.0, 0.0]], degen_tol=1.0e-5)
                    ),
                    increments=dict(phonon_supercell=[1, 1, 1], finite_disp=0.0001),
                    bands=dict(level=0.9),
                ),
                Path(tmp),
            )
        obs = report["properties"]["phonon"]
        actual = np.asarray(obs["values"])
        self.assertEqual(actual.shape, (2, 1, 6))
        expected = (
            np.sqrt(2 * 72 * np.array([0.1, 0.2]) / r**2 / self.cell.masses[0])
            * EV_AMU_ANG2_TO_THZ
        )
        # Leading curvature truncation at h=1e-4 Å is O(1e-6) relative.
        np.testing.assert_allclose(
            actual[:, 0, -1], expected, rtol=2.0e-6, atol=1.0e-10
        )
        np.testing.assert_allclose(
            obs["member_quantiles"], np.quantile(actual, [0.05, 0.95], axis=0)
        )

    def test_derived(self):
        rates = np.array([[1.0e12], [2.0e12]])

        def reduce():
            result = dict(
                member_ids=["a", "b"],
                properties=dict(
                    scattering_rate=dict(values=rates, unit="s^-1", axes=dict(mode=[0]))
                ),
            )
            return reduce_bands(result, dict(derived=dict(lifetime=True)))

        obs = reduce()["properties"]["lifetime"]
        self.assertEqual(float(obs["mean"][0]), 0.75)
        rates[0] = 0.0
        with self.assertRaises(ValueError):
            reduce()

    def test_adapt(self):
        plan = dict(
            targets={"limits.force_rmse": "E"},
            adapt=dict(
                learning_rate=[0.01, 0.05],
                total_epochs=[1, 4],
                forces_weight=[1.0, 3.0],
                objective_costs={"limits.force_rmse": 2.0},
            ),
        )
        knobs = planning.controls(
            plan, dict(learning_rate=0.015, total_epochs=4, forces_weight=2.0)
        )
        metrics = dict(limits=dict(force_rmse=0.6))
        cfg = dict(planning=plan, goals=dict(limits=dict(force_rmse=0.3)))
        for accepted in (False, True):
            proposal = dict(weights={"E": 1.0, "B": 1.0})
            planning.adapt(
                cfg,
                proposal,
                dict(metrics=metrics, failed=["limits.force_rmse"], missing=[]),
                dict(realized_per_cost=-1.0),
                knobs,
                accepted,
            )
            new = proposal["next_training"]
            self.assertEqual(new["total_epochs"], 4)
            self.assertEqual(new["forces_weight"], 2.5 if accepted else 2.0)
            self.assertAlmostEqual(new["learning_rate"], 0.012 if accepted else 0.01)
            self.assertAlmostEqual(proposal["weights"]["E"], 1.2)
        self.assertEqual(knobs["forces_weight"], 2.0)


if __name__ == "__main__":
    unittest.main()
