"""Analytic invariants and rejection rules for heat and model assessment."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from canvas import Structure
from canvas.atomistic.schema import resolve_atomistic_params
from canvas.md.driven_heat import heat_drive
from canvas.md.heat_response import constrained_response
from canvas.md.heat_spectrum import heat_spectrum
from canvas.validation.deployment import _scope
from canvas.validation.model_statistics import holdout_risk, property_spread


class TransportTests(unittest.TestCase):
    def test_work_conjugacy(self):
        masses = np.array([[1.0], [2.0]])
        velocity = np.array([[-2.0, 4.0, 0.0], [1.0, -2.0, 0.0]])
        drive = np.array([0.5, 1.0, 2.0])
        tensors = np.arange(18.0).reshape(2, 3, 3)
        f, j = heat_drive(np.array([2.0, 1.0]), tensors, velocity, masses, drive)
        np.testing.assert_allclose(f.sum(0), 0.0, rtol=0, atol=1e-12)
        self.assertAlmostEqual(np.sum(f * velocity), drive @ j)

    def test_nyquist(self):
        sign = (-1.0) ** np.arange(10)
        velocity = np.zeros((10, 1, 3))
        virial = np.zeros((10, 1, 3, 3))
        velocity[:, 0, 1] = 100 * sign
        virial[:, 0, 0, 1] = -2 * sign
        row = heat_spectrum(velocity, virial, 1.0)
        bins = row["current_ev_a_ps_per_thz"] * row["bin_width_thz"]
        np.testing.assert_allclose(bins[-1], [-2.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(bins[:-1], 0.0, atol=1e-12)

    def test_singular_species_current(self):
        cell = Structure(np.eye(3) * 9, ["Al", "Ni"], [[0, 0, 0], [0.25, 0.25, 0.25]])
        j = np.arange(36.0).reshape(12, 3)
        row = constrained_response(j, {"Al": j * 0}, cell, 1.0, 300.0, 3, 0.0)
        self.assertFalse(row["resolved_mass_block"].any())
        self.assertTrue(np.isnan(row["cumulative_kappa_w_m_k"]).all())

    def test_driven_guards(self):
        for changes in (
            {"heat_drives_per_a": [0.0]},
            {"heat_direction": [0, 0, 0]},
            {"heat_reverse": True},
            {"resume_calc": True},
        ):
            p = dict(method="hnemd", heat_drives_per_a=[0.001])
            with self.assertRaises(ValueError):
                resolve_atomistic_params({**p, **changes})


class ValidationTests(unittest.TestCase):
    def test_training_overlap(self):
        row = dict(
            material="Ar",
            phase="gas",
            unit="eV",
            source="train",
            predictions=dict(a=1.0, b=2.0),
            reference=1.0,
        )
        with self.assertRaises(ValueError):
            holdout_risk([row], ["train"], 0.1, 0.2, "eV")
        with self.assertRaises(ValueError):
            property_spread([1.0, 2.0], ["a", "a"], "eV")

    def test_label_coverage(self):
        cell = Structure(np.eye(3) * 9, ["Si", "C"], [[0, 0, 0], [0.25, 0.25, 0.25]])
        with TemporaryDirectory() as d:
            path = Path(d) / "training.extxyz"
            path.write_text(
                "1\nProperties=species:S:1:pos:R:3 energy=1.0 "
                "temperature_k=300\nSi 0 0 0\n"
            )
            p = dict(
                reference_file=str(path),
                model_conditions=dict(temperature_k=400.0, pressure_gpa=0.0),
            )
            obj = _scope(None, p, cell)
            self.assertEqual(obj["absent_from_labels"], ["C"])
            self.assertEqual(obj["conditions"]["temperature_k"]["status"], "outside")
            self.assertEqual(obj["conditions"]["pressure_gpa"]["status"], "unverified")


if __name__ == "__main__":
    unittest.main()
