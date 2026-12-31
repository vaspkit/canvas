"""Exercise native work, reference decisions and restoration on the same CPU."""

from contextlib import ExitStack
from itertools import product
import os
import unittest
from unittest.mock import patch

import numpy as np

from canvas.core import _native
from canvas.core.execution import available_cpus, execution_context
from canvas.core.neighborlist import buffered_neighbors
from canvas.core.structure import Structure
from canvas.md.structural import _radial_histogram, _trajectory_coordination
from canvas.md.transport import _msd_components, _power_spectrum
from canvas.potentials.empirical import _lj_kernel


class DispatchTest(unittest.TestCase):
    def test_default_and_unavailable_compiler(self):
        with patch.object(_native, "_load", side_effect=AssertionError):
            self.assertIsNone(_native.select("lj"))
            with execution_context({"cpu_threads": 1}):
                self.assertIsNone(_native.select("lj"))
        with patch.dict(os.environ, CC="canvas-missing-compiler"):
            log = []
            with execution_context({"cpu_threads": 1}):
                with _native.observe_native(log.append, require=True):
                    with self.assertRaisesRegex(RuntimeError, "compiler unavailable"):
                        _native.select("lj")
            self.assertEqual(log[0]["effective"], 0)
            if available_cpus() >= 2:
                with execution_context({"cpu_threads": 2}):
                    self.assertIsNone(_native.select("lj"))
        self.assertEqual(_native.thread_budget(), 0)


@unittest.skipUnless(available_cpus() >= 2, "requires two CPUs")
class KernelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with execution_context({"cpu_threads": 2}):
            events = []
            with _native.observe_native(events.append):
                if not _native.select("lj"):
                    raise unittest.SkipTest(events[0]["reason"])

    def setUp(self):
        self.events = []
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(execution_context({"cpu_threads": 2}))
        stack.enter_context(_native.observe_native(self.events.append, require=True))

    def test_lj_strips_and_ulp_guard(self):
        xyz = np.indices((9, 9, 9)).reshape(3, -1).T * 1.21
        args = (.012, 1., 2.83, -.000093)
        e, f = _lj_kernel.energy_forces(xyz, *args)
        work = self.events[-1]["work"]
        self.assertEqual(sum(work), len(xyz)*(len(xyz)-1)//2)
        self.assertTrue(all(work))
        with execution_context({"cpu_threads": 1}):
            energy, force = _lj_kernel.energy_forces(xyz, *args)
        self.assertEqual(energy, e)
        np.testing.assert_array_equal(force, f)
        np.testing.assert_allclose(f.sum(axis=0), 0., atol=1.e-12)
        for d in (2.83, np.nextafter(2.83, 0), np.nextafter(2.83, np.inf)):
            pair = np.array([[0., 0., 0.], [d, 0., 0.]])
            self.assertIsNone(_lj_kernel.energy_forces(pair, *args))
            self.assertEqual(self.events[-1]["status"], 2)
        with self.assertRaisesRegex(ValueError, "Coincident"):
            _lj_kernel.energy_forces(np.zeros((2, 3)), *args)

    def test_images_and_coordination(self):
        cell = np.array([[2., 0., 0.], [.35, 2., 0.], [-.2, .22, 2.]])
        coords = np.array([[.1, .1, .1], [.6, .1, .1], [.7, .4, .6]]) @ cell
        elements = ["Si"]*3
        for flags in product((False, True), repeat=3):
            s = Structure(cell, elements, coords, True, pbc=list(flags))
            cache, i, j, dr = buffered_neighbors(s, 2.15, None)
            _, u, v, delta = buffered_neighbors(s, 2.15, cache)
            np.testing.assert_array_equal((i, j), (u, v))
            np.testing.assert_allclose(dr, delta, atol=1.e-13, rtol=1.e-13)
            item = (coords, cell, np.array([0, 1]), np.array([1, 2]),
                    np.linspace(0., 2.15, 30), flags)
            args = (np.stack([coords, coords]), np.stack([cell, 1.03*cell]),
                    elements, [0, 1], [1, 2])
            opts = dict(cutoff=2.15, stride=1, pbc=flags)
            with execution_context():
                hist = _radial_histogram(item)
                curve = _trajectory_coordination(*args, **opts)
            np.testing.assert_array_equal(hist, _radial_histogram(item))
            np.testing.assert_array_equal(curve, _trajectory_coordination(*args, **opts))
        self.assertEqual({e["name"] for e in self.events}, {"images", "radial"})

    def test_all_time_origins_and_overflow(self):
        x = np.random.default_rng(307).normal(size=(49, 31, 3))
        for separate in (True, False):
            with execution_context():
                ref = _msd_components(x, "direct", per_atom=separate)
            result = _msd_components(x, "direct", per_atom=separate)
            np.testing.assert_allclose(result, ref, atol=1.e-11, rtol=1.e-11)
            self.assertEqual(sum(self.events[-1]["work"]), 49*48//2)
        fortran = np.asfortranarray(np.fft.rfft(x, axis=0))
        expected = fortran*fortran.conj()
        np.testing.assert_allclose(_power_spectrum(fortran), expected, atol=1.e-11)
        with self.assertRaises(ArithmeticError):
            _power_spectrum(np.array([1.e200 + 0j]))
        with self.assertRaises(ArithmeticError):
            _msd_components(np.array([[[0.]*3], [[1.e200]*3]]), "direct")
