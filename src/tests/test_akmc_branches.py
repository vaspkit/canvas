"""Multi-direction AKMC, periodic proposals and one-flux accounting."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from canvas.akmc.branches import periodic_starts
from canvas.akmc.catalog import new_catalog, record_attempt
from canvas.akmc.schema import resolve_akmc_params
from canvas.akmc.search import (
    _Search, _params, _select_path, _split, _stationary, _verify_connection,
)
from canvas.core.structure import Structure


class TwoBasins:
    """U = (x² - 1)² + y² + z² in eV for the mobile site in Å."""

    def compute(self, image):
        x, y, z = image.cartesian_coords[1]
        f = np.array([-4*x*(x*x - 1.), -2*y, -2*z])
        return (x*x - 1.)**2 + y*y + z*z, np.array([np.zeros(3), f])


class BranchTests(unittest.TestCase):
    def test_control_bounds_and_legacy_defaults(self):
        original = resolve_akmc_params()
        self.assertIsNone(original["branch_angle_deg"])
        self.assertFalse(original["periodic_seeds"])
        self.assertFalse(original["verify_connectivity"])
        for angle in (True, 0., -3., 90., 91., float("nan")):
            with self.subTest(angle=angle), self.assertRaises(ValueError):
                resolve_akmc_params(dict(branch_angle_deg=angle))
        with self.assertRaises(ValueError):
            resolve_akmc_params(dict(periodic_seeds=1))
        p = resolve_akmc_params(dict(branch_angle_deg=7.))
        self.assertTrue(p["verify_connectivity"])

    def test_periodic_rows_and_frozen_component(self):
        cell = SimpleNamespace(lattice=np.array([[4., 1., 0.], [0., 3., 0.],
                                                 [0., 0., 8.]]),
                               pbc=(True, False, True))
        active = np.array([[1, 0, 1], [1, 1, 0]], bool)
        self.assertEqual(periodic_starts(cell, active), [(0, 2), (1, 0)])
        with self.assertRaises(ValueError):
            periodic_starts(cell, np.array([[1, 0, 0]], bool))

    def test_one_saddle_one_flux_and_conflicting_products(self):
        p = resolve_akmc_params(dict(branch_angle_deg=7.))
        for dim, count in [(1, 1), (2, 5), (3, 9)]:
            active = np.zeros((2, 3), bool)
            active[1, :dim] = True
            cell = Structure(
                np.eye(3)*10., ["Ar", "Ar"], [[2., 2., 2.], [1., 0., 0.]],
                coords_are_cartesian=True, selective_mask=active,
                pbc=(True, True, True),
            )
            top = cell.copy()
            top.cartesian_coords = [[2., 2., 2.], [0., 0., 0.]]
            probe = _Search(cell, TwoBasins(), _params(p))
            saddle = _stationary(probe, top, 1, 1e-5)
            with self.subTest(dim=dim), tempfile.TemporaryDirectory() as folder:
                hit = _verify_connection(probe, cell, saddle, 0., p, Path(folder))
                self.assertEqual(hit["status"], "connected")
                self.assertFalse(hit["bifurcation"])
                self.assertEqual(len(hit["direction_checks"]), count)
                self.assertEqual(hit["selected_direction"], 0)
                for row in hit["direction_checks"]:
                    self.assertEqual(row["status"], "connected")
                np.testing.assert_allclose(hit["displacement_A"][1], [-2, 0, 0],
                                           atol=1e-5, rtol=0)
                c = new_catalog(_stationary(probe, cell, 0, 1e-5))

                def add(n, **change):
                    data = dict(hit, attempt=n, center=1)
                    data.update(change)
                    return record_attempt(c, "s0", data, cell, active, p)

                first = add(0)
                again = add(1, periodic_axis=0)
                self.assertEqual(first["total_rate"], again["total_rate"])
                self.assertEqual(again["repeats"], 0)
                self.assertEqual(again["unique"], 1)
                jump = np.array(hit["displacement_A"])
                jump[1, 0] += 10.
                bad = add(2, displacement_A=jump)
                self.assertEqual(bad["status"], "rate_invalid")
                self.assertIn("conflicting", bad["reason"])
                self.assertEqual(len(c["channels"]), 2)

    def test_split_winding_and_angular_confirmation(self):
        p = resolve_akmc_params(dict(branch_angle_deg=7.))
        miss = dict(status="downhill_failed", _minima=[None, None])
        a = dict(status="connected", saddle_displacement_A=[[1., 0., 0.]],
                 displacement_A=[[2., 0., 0.]], target=dict(energy_eV=0.),
                 _minima=[[[0., 0., 0.]], [[2., 0., 0.]]])
        b = dict(a, displacement_A=[[12., 0., 0.]],
                 _minima=[[[0., 0., 0.]], [[12., 0., 0.]]])
        self.assertIs(_select_path([miss, a, a, miss, miss], p), a)
        separate = [miss, a, miss, a, miss]
        self.assertEqual(_select_path(separate, p)["status"], "angle_sensitive")
        self.assertFalse(_split(separate, p))
        conflict = [a, a, a, b, b]
        self.assertTrue(_split(conflict, p))
        self.assertEqual(_select_path(conflict, p)["status"], "branch_ambiguous")


if __name__ == "__main__":
    unittest.main()
