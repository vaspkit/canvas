"""Exercise transactional event propagation using real, short LJ searches."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from canvas.akmc import AKMCEngine, AKMCResult
from canvas.core.structure import Structure
from canvas.potentials.empirical.lennard_jones import LennardJonesPotential


def setup():
    atoms = Structure(
        np.eye(3) * 10, ["Ar"] * 3, [[3.4, 5, 5], [6.6, 5, 5], [5.47, 5, 5]],
        pbc=[True] * 3, coords_are_cartesian=True, backend="native",
        selective_mask=np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0]], bool),
    )
    atoms.add_site_property("id", [101, 45, 98])
    return atoms, LennardJonesPotential(epsilon=.2, sigma=1., cutoff=3.)


def params(root, **kwargs):
    return dict(dict(
        random_seed=4, min_searches=2, repeat_window=1, max_searches=12,
        initial_displacement=.2, kmc_steps=3, force_tol=1e-5,
        cpu_threads=1, max_iters=100, output_dir=str(root),
    ), **kwargs)


class RestartTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)

    def run_case(self, subpath, **kwargs):
        return AKMCEngine(*setup(), params(self.tmp / subpath, **kwargs)).run()

    def assert_same(self, reference, recovered):
        self.assertEqual(reference.events, recovered.events)
        self.assertEqual(reference.catalog["channels"], recovered.catalog["channels"])
        np.testing.assert_array_equal(reference.displacements, recovered.displacements)
        self.assertEqual(reference.status, recovered.status)
        self.assertEqual(reference.time_s, recovered.time_s)

    def test_real_censor_extension_and_multiple_workers(self):
        ref = self.run_case("full")
        self.assertIsInstance(ref, AKMCResult)
        self.assertEqual(ref.status, "completed")
        self.assertEqual(ref.steps, 3)
        self.assertEqual(ref.state_ids, ["s0", "s1", "s0", "s1"])
        np.testing.assert_array_equal(ref.atom_ids, [101, 45, 98])
        self.assertEqual(len(ref.catalog["states"]["s0"]["history"]), 2)
        horizon = ref.time_s / 1.e4
        truncated = self.run_case("extend", kmc_steps=1, max_time_s=horizon)
        self.assertEqual(truncated.status, "time_limit")
        self.assertEqual(truncated.steps, 0)
        self.assertEqual(truncated.time_s, horizon)
        one = self.run_case("extend", resume_calc=True, kmc_steps=1)
        self.assertEqual(one.events, ref.events[:1])
        self.assert_same(ref, self.run_case("extend", resume_calc=True, num_workers=2))
        self.assert_same(ref, self.run_case("extend", resume_calc=True))
        parallel = self.run_case("pool", num_workers=2)
        self.assert_same(ref, parallel)
        self.assertEqual(ref.catalog, parallel.catalog)
        print("Workers & horizon:", ref.events, flush=True)

    def test_ineligible_checkpoint(self):
        folder = self.tmp / "identity"
        initial, potential = setup()
        model = self.tmp / "fingerprint"
        model.write_text("original")
        potential.model_path = str(model)
        potential.dataset_type = "head-A"
        options = params(folder, kmc_steps=1)
        AKMCEngine(initial, potential, options).run()
        options["resume_calc"] = True
        for changes in (dict(temperature_k=300.), dict(prefactor_mode="vineyard"),
                        dict(select_atoms="3"), dict(random_seed=99),
                        dict(force_tol=2.e-5), dict(max_searches=10)):
            with self.assertRaises(ValueError):
                AKMCEngine(initial, potential, dict(options, **changes)).run()
        for field, value in (("cartesian_coords", initial.cartesian_coords + .01),
                             ("lattice", initial.lattice * 1.01),
                             ("selective_mask", np.ones((3, 3), bool))):
            other = initial.copy()
            setattr(other, field, value)
            with self.assertRaises(ValueError):
                AKMCEngine(other, potential, options).run()
        other = initial.copy()
        other.add_site_property("id", [101, 45, 99])
        with self.assertRaises(ValueError):
            AKMCEngine(other, potential, options).run()
        potential.dataset_type = "head-B"
        with self.assertRaises(ValueError):
            AKMCEngine(initial, potential, options).run()
        potential.dataset_type = "head-A"
        model.write_text("changed weights")
        with self.assertRaises(ValueError):
            AKMCEngine(initial, potential, options).run()

    def test_budget_and_vineyard(self):
        # Two failed searches must leave physical time at zero. This synthetic
        # failure isolates the budget path from the randomized Dimer outcomes.
        def fail(*args):
            return dict(attempt=args[4], status="disconnected", center=2,
                        force_calls=0, reason="controlled missing return")

        with patch("canvas.akmc.engine.search_attempt", side_effect=fail):
            pause = self.run_case("resume", max_searches=2, prefactor_mode="vineyard")
        self.assertEqual(pause.status, "no_verified_event")
        self.assertEqual(pause.time_s, 0)
        resumed = self.run_case("resume", resume_calc=True, max_searches=20,
                                prefactor_mode="vineyard")
        self.assertEqual(resumed.status, "completed")
        self.assertEqual(len(resumed.report["budgets"]), 2)
        np.testing.assert_allclose(resumed.prefactors, 8130643314623.846, rtol=1.e-3)
        self.assertEqual(len(resumed.catalog["channels"]), 2)

    def test_integrity(self):
        folder = self.tmp / "tamper"
        self.run_case("tamper", kmc_steps=1)
        root = json.loads((folder / "checkpoint.json").read_text())
        head = folder / "checkpoint.json.akmc" / (root["head"] + ".json")
        head.write_text("{}")
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            self.run_case("tamper", resume_calc=True)


if __name__ == "__main__":
    unittest.main()
