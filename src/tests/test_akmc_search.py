"""Fixed-cell saddle searches against independent analytic potentials."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.constants import atomic_mass, electron_volt

from canvas.akmc.rates import paired_rates
from canvas.akmc.search import (
    _classify,
    match_residual,
    search_attempt,
    validate_initial,
)
from canvas.core.structure import Structure


MASK = np.array([[False, False, False], [True, False, False]])
PARAMS = dict(initial_displacement=.35, force_tol=1e-6, max_iters=220)


def pair(x=1., mask=MASK, lattice=None):
    if lattice is None:
        lattice = np.array([[8., 0., 0.], [1., 3., 0.], [.2, .3, 4.]])
    return Structure(
        lattice, ["Ar", "Ar"], [[0., 1., 0.], [x, 0., 0.]],
        coords_are_cartesian=True, fixed_atoms=~mask, pbc=(True, False, False),
    )


class DoubleWell:
    """Relative x is the reaction coordinate. Minima ±1 Å, barrier 1 eV."""

    def compute(self, image):
        x = np.diff(image.cartesian_coords[:, 0]).item()
        f = -4*x*(x*x-1.)
        return (x*x-1.)**2, np.array([[-f, 0., 0.], [f, 0., 0.]])


class Cosine:
    """A periodic hop of length 2 Å returns to identical wrapped coordinates."""

    def compute(self, image):
        theta = np.pi * np.diff(image.cartesian_coords[:, 0]).item()
        f = -np.pi * np.sin(theta)
        return 1. - np.cos(theta), np.array([[-f, 0., 0.], [f, 0., 0.]])


class SearchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.workdir = Path(temp.name)

    def test_well_and_vineyard(self):
        tmp_path = self.workdir
        p = dict(PARAMS, workdir=tmp_path)
        v = DoubleWell()
        s = pair(.8)
        b = validate_initial(s, v, MASK, p)
        assert b["status"] == "minimum"
        np.testing.assert_allclose(b["xyz"][1][0], 1., rtol=0, atol=1e-5)
        np.testing.assert_allclose(s.cartesian_coords[1][0], .8, rtol=0, atol=1e-10)
        s.cartesian_coords = np.array(b["xyz"])
        hit = search_attempt(s, v, MASK, p, 0, 4, tmp_path)
        assert hit["status"] == "connected" and hit["center"] == 1
        target, saddle = hit["target"], hit["saddle"]
        assert len(saddle["spectrum"]) == 1 and saddle["spectrum"][0] < 0.
        assert not saddle["frequencies_hz"] and saddle["imaginary_hz"] < 0.
        for row, x, e in ((b, 1., 0.), (saddle, 0., 1.), (target, -1., 0.)):
            assert row["force_eV_A"] <= 1e-6
            assert abs(row["energy_eV"] - e) < 1e-8
            assert abs(row["xyz"][1][0] - x) < 1e-5
            fixed = (np.array(row["xyz"]) - s.cartesian_coords)[~MASK]
            np.testing.assert_allclose(fixed, 0., atol=1e-10)
        rates = paired_rates(
            b, target, saddle,
            dict(temperature_k=600., energy_tol=1e-5, prefactor_mode="vineyard"),
        )
        # The mass is that of the moving atom. The other Ar is pinned.
        nu = np.sqrt(8 * electron_volt / (39.948*atomic_mass*1e-20)) / (2*np.pi)
        for rate in rates:
            assert abs(rate["prefactor_hz"]/nu - 1.) < 1e-4
            assert abs(rate["barrier_ev"] - 1.) < 1e-8
        print("Quartic", hit["force_calls"]+b["force_calls"],
              "calls, saddle", saddle["xyz"][1][0], "barrier", rates[0]["barrier_ev"],
              "Vineyard rel.", abs(rates[0]["prefactor_hz"]/nu - 1.))

    def test_forward_hop(self):
        self.check_unwrapped_hop(1, 1.)

    def test_reverse_hop(self):
        self.check_unwrapped_hop(4, -1.)

    def check_unwrapped_hop(self, seed, sign):
        tmp_path = self.workdir
        hit = search_attempt(
            pair(0., lattice=2*np.eye(3)), Cosine(), MASK,
            dict(PARAMS, initial_displacement=1.),
            0, seed, tmp_path,
        )
        assert hit["status"] == "connected"
        assert abs(hit["displacement_A"][1][0] - 2*sign) < 1e-5
        assert abs(hit["saddle_displacement_A"][1][0] - sign) < 1e-5
        audit = json.loads((tmp_path / "branches.json").read_text())
        src = audit["source_branch"]
        branches = audit["branches_A"]
        trace = branches[src][::-1] + [audit["saddle"]["xyz"]] + branches[1-src]
        x = (np.array(trace) + audit["shift_A"])[:, 1, 0]
        assert abs(x[0]) < 1e-5 and abs(x[-1] - 2*sign) < 1e-5
        assert np.max(abs(np.diff(x))) < .05000001

    def test_second_step_and_checkpoint(self):
        tmp_path = self.workdir
        # A residual of 1e-7 Å at unit extension has |F| < 1e-6 eV/Å.
        # It lies inside the matching threshold, but exceeds half that threshold.
        s = pair(1. + 1e-7)
        p = dict(PARAMS, initial_displacement=1. + 1e-7, position_tol=1.5e-7)
        ckpt = tmp_path / "checkpoint.json"
        ckpt.write_text("{")
        hit = search_attempt(s, DoubleWell(), MASK, p, 0, 4, tmp_path)
        assert hit["status"] == "connected" and ckpt.read_text() == "{"
        audit = json.loads((tmp_path / "retry-1" / "branches.json").read_text())
        assert audit["second_result"]["status"] == "connected"
        again = search_attempt(s, DoubleWell(), MASK, p, 0, 4, tmp_path)
        assert again["target"] == hit["target"] and again["saddle"] == hit["saddle"]
        assert again["force_calls"] < hit["force_calls"]
        with self.assertRaises(ValueError):
            search_attempt(s, DoubleWell(), MASK, p, 0, 1, tmp_path)

    def test_two_negative_modes_rejected(self):
        tmp_path = self.workdir

        class Hill:
            def compute(self, image):
                q = image.cartesian_coords[1]
                return -np.dot(q, q), np.array([[0., 0., 0.], 2*q])

        mask = MASK.copy()
        mask[1, 1] = True
        s = pair(0., mask)
        # Orient the offset so that Dimer starts on the index-two stationary point.
        axis = np.random.default_rng(4).normal(size=3)*mask[1]
        xyz = s.cartesian_coords
        xyz[1] = -.35*axis/np.linalg.norm(axis)
        s.cartesian_coords = xyz
        hit = search_attempt(s, Hill(), mask, PARAMS, 0, 4, tmp_path)
        assert hit["status"] == "higher_order" and "target" not in hit

    def test_reject_nonbasins_and_invalid_selection(self):
        tmp_path = self.workdir

        class Soft:
            def compute(self, image):
                return 0., np.zeros((2, 3))

        assert validate_initial(pair(0.), DoubleWell(), MASK, PARAMS)[
            "status"
        ] == "wrong_index"
        assert validate_initial(pair(), Soft(), MASK, PARAMS)["status"] == "unresolved"
        p = dict(PARAMS, max_iters=1)
        basin = validate_initial(pair(.8), DoubleWell(), MASK, p)
        assert basin["status"] == "unconverged"
        assert search_attempt(pair(), DoubleWell(), MASK, p, 0, 4, tmp_path)[
            "status"
        ] == "unconverged"
        bad = np.ones_like(MASK)
        for mask in (bad, ~bad):
            with self.assertRaises(ValueError):
                validate_initial(pair(), DoubleWell(), mask, PARAMS)

    def test_internal_frequency_and_rotation(self):
        class Bond:
            def compute(self, image):
                d = np.diff(image.cartesian_coords, axis=0)[0]
                r = np.linalg.norm(d)
                return (r-1.)**2, 2*(r-1.) * np.array([d, -d])/r

        s = Structure(
            9*np.eye(3), ["H", "F"], [[0., 0., 0.], [.6, .8, 0.]],
            coords_are_cartesian=True, pbc=(False, False, False),
        )
        b = validate_initial(s, Bond(), np.ones_like(MASK), PARAMS)
        assert b["status"] == "minimum" and len(b["frequencies_hz"]) == 1
        # The five allowed rigid modes of a free linear molecule drop out.
        inv_mass = np.sum(1/s.masses)
        nu = np.sqrt(2*electron_volt*inv_mass/(1e-20*atomic_mass)) / (2*np.pi)
        assert abs(b["frequencies_hz"][0]/nu - 1.) < 1e-4

    def test_zero_drift_and_centers(self):
        tmp_path = self.workdir
        active = MASK.copy()
        active[:, 0] = True
        s = pair(1., active, lattice=6*np.eye(3))
        p = dict(PARAMS, initial_displacement=1/np.sqrt(2.))
        for i, seed in enumerate((1, 4)):
            hit = search_attempt(s, DoubleWell(), active, p, i, seed, tmp_path/str(i))
            assert hit["center"] == i and hit["status"] == "connected"
            np.testing.assert_allclose(
                hit["displacement_A"], [[1, 0, 0], [-1, 0, 0]], atol=1e-5, rtol=0
            )
        delta = np.array([[2.999999, 0., 0.], [3.000001, 0., 0.]])
        _, distance = match_residual(delta, s, active, 1e-4)
        assert distance < 1.1e-6
        _, distance = match_residual(delta, s, MASK, 1e-4)
        assert distance > 2.99

    def test_invalid_mass_and_nonfinite_force(self):
        class Broken:
            def compute(self, image):
                return 0., np.full((2, 3), np.nan)

        with self.assertRaisesRegex(ValueError, "Invalid dimer"):
            validate_initial(pair(), Broken(), MASK, PARAMS)
        s = Structure(
            10*np.eye(3), ["Ar", "Vac"], [[0., 1., 0.], [1., 0., 0.]],
            coords_are_cartesian=True, fixed_atoms=~MASK,
        )
        with self.assertRaisesRegex(ValueError, "mass"):
            validate_initial(s, DoubleWell(), MASK, PARAMS)

    def test_interrupted_dimer(self):
        class Interrupted(DoubleWell):
            def __init__(self, stop_after=None):
                self._stop_after = stop_after
                self._calls = 0

            def compute(self, image):
                if self._calls == self._stop_after:
                    raise KeyboardInterrupt()
                self._calls += 1
                return super().compute(image)

        def attempt(v, path):
            return search_attempt(pair(), v, MASK, PARAMS, 0, 4, self.workdir / path)

        with self.assertRaises(KeyboardInterrupt):
            attempt(Interrupted(13), "resume")
        saved = json.loads((self.workdir/"resume"/"checkpoint.json").read_text())
        assert saved["step"] == 4 and not saved["rows"]
        resumed = attempt(Interrupted(), "resume")
        uninterrupted = attempt(Interrupted(), "clean")
        assert resumed["status"] == "connected"
        assert uninterrupted.pop("force_calls") - resumed.pop("force_calls") == 12
        assert resumed == uninterrupted

    def test_disconnected_and_return(self):
        s = pair(1., lattice=10*np.eye(3))

        def at(x, e=0.):
            return dict(xyz=pair(x, lattice=s.lattice).cartesian_coords, energy_eV=e)

        for minima, reason in [
            ([at(1.), at(1.)], "same_basin"),
            ([at(3.), at(4.)], "disconnected"),
            ([at(1., .1), at(-1.)], "ambiguous"),
        ]:
            assert _classify(s, at(0.), minima, 0., PARAMS)["status"] == reason


if __name__ == "__main__":
    unittest.main()

