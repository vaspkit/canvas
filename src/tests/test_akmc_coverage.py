"""Coverage, filtering and signed connectivity gates for adaptive KMC."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from canvas.akmc.catalog import (
    new_catalog, record_attempt, search_diagnostics, search_status,
)
from canvas.akmc.schema import resolve_akmc_params
from canvas.akmc.search import _same_connection, search_attempt
from canvas.core.structure import Structure


CELL = SimpleNamespace(lattice=np.eye(3)*6., pbc=(True, True, False))
ACTIVE = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0]], bool)
X = np.eye(3)
P = resolve_akmc_params(dict(min_searches=2, repeat_window=1, max_searches=20))


def minimum(x, energy=0.):
    return dict(status="minimum", xyz=x.tolist(), energy_eV=energy)


def proposal(n, barrier=.3, final=0., center=None, sign=1):
    move = np.zeros_like(X)
    move[0, 0] = .5 * sign
    return dict(status="connected", center=n % 2 if center is None else center,
                attempt=n, displacement_A=move, saddle_displacement_A=move/2,
                saddle=dict(status="first_order", energy_eV=barrier),
                target=minimum(X + move, final))


class PeriodicBarrier:
    def compute(self, image):
        theta = np.pi * np.diff(image.cartesian_coords[:, 0]).item()
        f = -np.pi * np.sin(theta)
        return 1.-np.cos(theta), np.array([[-f, 0., 0.], [f, 0., 0.]])


class CoverageTests(unittest.TestCase):
    def test_options_and_legacy_defaults(self):
        self.assertIsNone(P["search_confidence"])
        self.assertIsNone(P["max_barrier_ev"])
        self.assertFalse(P["verify_connectivity"])
        for bad in (dict(max_barrier_ev=-1.), dict(max_barrier_ev=float("nan")),
                    dict(search_confidence=0), dict(search_confidence=1),
                    dict(search_confidence=True), dict(verify_connectivity=1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve_akmc_params(bad)

    def test_symmetric_window_does_not_add_or_count_excluded_channels(self):
        c = new_catalog(minimum(X))
        p = dict(P, max_barrier_ev=.3)
        for hit in (proposal(0, .31), proposal(1, .25, -.1)):
            row = record_attempt(c, "s0", hit, CELL, ACTIVE, p)
            self.assertEqual(row["status"], "outside_barrier_window")
            self.assertGreater(max(row["barrier_ev"], row["reverse_barrier_ev"]), .3)
            self.assertEqual((row["valid_hits"], row["repeats"], c["version"]),
                             (0, 0, 0))
            self.assertEqual(len(c["states"]), 1)
        record_attempt(c, "s0", proposal(2), CELL, ACTIVE, p)
        self.assertEqual(len(c["channels"]), 2)
        state = c["states"]["s0"]
        self.assertEqual(search_diagnostics(state, ACTIVE)["excluded_attempts"], 2)
        self.assertEqual(search_status(state, ACTIVE, dict(p, max_searches=3)),
                         "search_incomplete")
        self.assertEqual(search_diagnostics(c["states"]["s1"], ACTIVE)
                         ["unconfirmed_reverse"], ["c1"])

    def test_balanced_repeats_failures_and_reverse_insertion(self):
        c = new_catalog(minimum(X))
        s = c["states"]["s0"]
        p = dict(P, search_confidence=.8)
        record_attempt(c, "s0", proposal(0), CELL, ACTIVE, p)
        for i in range(1, 6):
            record_attempt(c, "s0", proposal(i, center=0), CELL, ACTIVE, p)
        miss = dict(attempt=6, status="downhill_failed", center=1)
        record_attempt(c, "s0", miss, CELL, ACTIVE, p)
        self.assertEqual(search_status(s, ACTIVE, P), "repeat_window_met")
        self.assertEqual(search_status(s, ACTIVE, p), "searching")
        info = search_diagnostics(s, ACTIVE)
        self.assertEqual(info["repeat_score"], .8)
        self.assertEqual(info["unseen_hit_upper_95"], 1.)
        record_attempt(c, "s0", proposal(7), CELL, ACTIVE, p)
        self.assertEqual(search_status(s, ACTIVE, p), "repeat_window_met")
        info = search_diagnostics(s, ACTIVE)
        self.assertEqual(info["balanced_repeats"], 1)
        self.assertAlmostEqual(info["unseen_hit_upper_95"], 1.-np.sqrt(.05/4))
        # A newly discovered reverse edge invalidates prior evidence at s0.
        hit = proposal(0, .4, sign=-1)
        hit["target"] = minimum(X)
        record_attempt(c, "s1", hit, CELL, ACTIVE, p, [dict(step=1, source="s0")])
        self.assertEqual(s["repeats"], 0)
        self.assertEqual(search_diagnostics(s, ACTIVE)["unseen_hit_upper_95"], 1.)
        self.assertEqual(search_status(s, ACTIVE, p), "searching")
        self.assertEqual(c["revisions"][0]["affected_steps"], [1])

    def test_changed_winding_energy_or_sign_cannot_pass(self):
        p = dict(P, verify_connectivity=True)
        d = dict(status="connected", source_branch=0, displacement_A=[[2., 0., 0.]],
                 saddle_displacement_A=[[1., 0., 0.]], target=minimum(X))
        self.assertTrue(_same_connection(d, d, p))
        for change in (dict(source_branch=1), dict(displacement_A=[[0., 0., 0.]]),
                       dict(saddle_displacement_A=[[-1., 0., 0.]]),
                       dict(target=minimum(X, .05)), dict(status="downhill_failed")):
            self.assertFalse(_same_connection(d, dict(d, **change), p))

    def test_verified_winding_and_uphill_release(self):
        mask = np.array([[0, 0, 0], [1, 0, 0]], bool)
        atoms = Structure(2.*np.eye(3), ["Ar", "Ar"], [[0., 1., 0.], [0., 0., 0.]],
                          coords_are_cartesian=True, fixed_atoms=~mask,
                          pbc=(True, False, False))
        controls = dict(P, verify_connectivity=True, initial_displacement=1.)
        with TemporaryDirectory() as folder:
            hit = search_attempt(atoms, PeriodicBarrier(), mask, controls,
                                 0, 4, Path(folder)/"ok")
            self.assertEqual(hit["status"], "connected")
            self.assertAlmostEqual(abs(hit["displacement_A"][1][0]), 2., places=5)
            self.assertEqual(hit["branch_status"], [["minimum"]*2]*2)
            blocked = search_attempt(
                atoms, PeriodicBarrier(), mask, dict(controls, downhill_step=2.),
                0, 4, Path(folder)/"blocked",
            )
            self.assertNotEqual(blocked["status"], "connected")
            self.assertEqual(blocked["branch_status"][0], ["non_descending"]*2)


if __name__ == "__main__":
    unittest.main()
