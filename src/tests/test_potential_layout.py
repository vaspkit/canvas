"""Regression checks for backend relocation and legacy Python object graphs."""

import importlib
import pickle
import unittest

from canvas.potentials import get_potential
from canvas.potentials._compat import checkpoint_class, checkpoint_digest


class PotentialLayoutTests(unittest.TestCase):
    def test_old_and_new_imports_share_one_module(self):
        for family, modules in (
            ("empirical", ("lennard_jones", "_lj_kernel", "eam", "eam_reader",
                           "eam_spline", "manybody", "meam", "meam_tables", "sw",
                           "tersoff", "zbl")),
            ("dft", ("gpw", "vasp", "vasp_static")),
            ("mlip", ("mace", "mace_field", "ml", "native_ml", "mace_core",
                      "mace_core.modules", "networks", "networks.mattersim.__version__")),
        ):
            for module in modules:
                with self.subTest(module=module):
                    old = importlib.import_module("canvas.potentials." + module)
                    name = f"canvas.potentials.{family}.{module}"
                    self.assertIs(old, importlib.import_module(name))
                    self.assertEqual(old.__spec__.name, name)

    def test_legacy_pickle_and_checkpoint_identity(self):
        from canvas.potentials.empirical import LennardJonesPotential

        legacy = b"ccanvas.potentials.lennard_jones\nLennardJonesPotential\n."
        self.assertIs(pickle.loads(legacy), LennardJonesPotential)
        self.assertIs(type(get_potential("lj")), LennardJonesPotential)
        self.assertEqual(
            checkpoint_class(LennardJonesPotential),
            "canvas.potentials.lennard_jones.LennardJonesPotential",
        )
        self.assertEqual(checkpoint_class(type(self)), __name__ + ".PotentialLayoutTests")
        self.assertEqual(checkpoint_digest("a" * 64), "a" * 64)

