"""Check native and upstream FC2/FC3 exchange without an atomistic calculator."""

import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from canvas.anharmonic.engine import AnharmonicEngine
from canvas.anharmonic.result import AnharmonicResult
from canvas.anharmonic.scattering import ThreePhononScatteringEngine
from canvas.core.structure import Structure, write_poscar
from canvas.phonon.interchange import read_force_constants, read_third_order_force_constants
from canvas.phonon.solver import StrictPhononSolver

try:
    import h5py
    from phonopy import Phonopy
    from phonopy.file_IO import (
        parse_FORCE_CONSTANTS,
        read_force_constants_hdf5,
        write_FORCE_CONSTANTS,
        write_force_constants_to_hdf5,
    )
    from phonopy.structure.atoms import PhonopyAtoms
except ImportError:
    Phonopy = None

try:
    from phono3py import Phono3py
    from phono3py.file_IO import read_fc2_from_hdf5, read_fc3_from_hdf5, write_fc3_to_hdf5
except ImportError:
    Phono3py = None


def native(atoms):
    return Structure(
        atoms.cell, list(atoms.symbols), atoms.scaled_positions, backend="native",
    )


@unittest.skipUnless(Phonopy, "Phonopy and h5py are required for the independent check")
class ForceConstantExchangeTests(unittest.TestCase):
    matrix = np.array([[2, 1, 0], [0, 2, 0], [0, 0, 1]])

    def test_inconsistent_full_text_and_incompatible_npz(self):
        primitive = Structure(np.eye(3)*4, ["Si"], [[0, 0, 0]], backend="native")
        matrix = np.diag([2, 1, 1])
        supercell = Structure(matrix @ primitive.lattice, ["Si", "Si"],
                              [[0, 0, 0], [.5, 0, 0]], backend="native")
        text = self.root / "FORCE_CONSTANTS"
        blocks = np.zeros((2, 2, 3, 3))
        blocks[1, 1, 0, 0] = 9
        write_FORCE_CONSTANTS(blocks, filename=text)
        with self.assertRaisesRegex(ValueError, "inconsistent under translation"):
            read_force_constants(text, primitive, supercell, matrix)
        blocks[0, 0, 0, 0] = 9
        write_FORCE_CONSTANTS(blocks, filename=text)
        lines = text.read_text().splitlines()
        rows = [lines[i:i + 4] for i in range(1, len(lines), 4)]
        text.write_text(lines[0] + "\n" + "\n".join(
            line for row in reversed(rows) for line in row
        ) + "\n")
        fc2 = read_force_constants(text, primitive, supercell, matrix)
        np.testing.assert_equal(fc2.ifc[0, 0, 0, 0], 9.)
        wrong_primitive = Structure(primitive.lattice, ["Ge"], primitive.frac_coords)
        wrong_supercell = Structure(
            supercell.lattice, ["Ge", "Ge"], supercell.frac_coords,
        )
        path = self.root / "fc2.npz"
        fc2.save_npz(path)
        with self.assertRaisesRegex(ValueError, "elements"):
            read_force_constants(path, wrong_primitive, wrong_supercell, matrix)
        old_path = self.root / "legacy_fc2.npz"
        with np.load(path) as source:
            np.savez_compressed(old_path, **{key: source[key] for key in (
                "ifc", "supercell_matrix", "prim_indices", "r_lattice_shifts",
                "primitive_lattice", "supercell_lattice",
            )})
        with self.assertWarnsRegex(UserWarning, "Legacy IFC NPZ"):
            legacy = read_force_constants(old_path, primitive, supercell, matrix)
        np.testing.assert_array_equal(legacy.ifc, fc2.ifc)
        fc3 = AnharmonicResult(
            primitive=primitive, supercell=supercell, supercell_matrix=matrix,
            prim_indices=fc2.prim_indices, r_shifts=fc2.r_lattice_shifts,
            ifc3=np.arange(108.).reshape(1, 3, 2, 3, 2, 3),
        )
        path = fc3.save_ifc3_npz(self.root / "fc3.npz")
        with self.assertRaisesRegex(ValueError, "elements"):
            read_third_order_force_constants(path, wrong_primitive, wrong_supercell, matrix)


    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        primitive = Structure(
            [[3., 0., 0.], [.6, 3.6, 0.], [.4, .2, 4.]], ["Si", "Ge"],
            [[.72, .11, .2], [.23, .31, .45]], backend="native",
        )
        self.atoms = PhonopyAtoms(
            symbols=primitive.elements, scaled_positions=primitive.frac_coords,
            cell=primitive.lattice, masses=primitive.masses,
        )
        self.reference = Phonopy(
            self.atoms, supercell_matrix=self.matrix.T, primitive_matrix=np.eye(3),
            is_symmetry=False,
        )
        self.primitive = primitive
        self.supercell = native(self.reference.supercell)
        np.testing.assert_allclose(self.supercell.lattice, self.matrix @ primitive.lattice)
        self.anchors = self.reference.primitive.p2s_map
        self.site = np.searchsorted(self.anchors, self.reference.primitive.s2p_map)
        fractional = self.supercell.frac_coords @ self.matrix
        shifts = np.rint(fractional - primitive.frac_coords[self.site])
        image = shifts @ np.linalg.inv(self.matrix)
        repeats = round(np.linalg.det(self.matrix))
        self.images = np.rint(image * repeats).astype(int) % repeats
        self.ns = self.supercell.num_atoms

    def fc2(self, size=None):
        size = self.ns if size is None else size
        spring = np.array([[3., .11, .4], [.11, 4., .19], [.4, .19, 5.]])
        return (size * np.eye(size) - 1)[:, :, None, None] * spring

    def fc3(self):
        # Translationally invariant, permutation-symmetric cubic intra-cell term.
        same_image = np.equal(self.images[:, None], self.images).all(axis=2)
        signs = 1. - 2. * self.site
        group = same_image[:, :, None] & same_image[:, None, :]
        coefficient = np.einsum("i,j,k->ijk", signs, signs, signs) * group
        polar = [1.2, .47, .85]
        tensor = np.einsum("ijk,a,b,c->ijkabc", coefficient, polar, polar, polar)
        return np.ascontiguousarray(tensor)

    def import_fc2(self, path, supercell=None, matrix=None):
        return read_force_constants(
            path, self.primitive, self.supercell if supercell is None else supercell,
            self.matrix if matrix is None else matrix,
        )

    def test_fc2_phonopy_both_layouts_and_dispersion(self):
        fc2 = self.fc2()
        self.reference.force_constants = fc2
        q = np.array([[0., 0., 0.], [.5, 0., 0.], [.13, .37, .22]])
        expected = self.reference.run_qpoints(q).frequencies
        for compact in (True, False):
            for suffix in ("text", "hdf5"):
                with self.subTest(compact=compact, suffix=suffix):
                    reference = fc2[self.anchors] if compact else fc2
                    target = self.root / f"original.{suffix}"
                    if suffix == "text":
                        write_FORCE_CONSTANTS(reference, filename=target, p2s_map=self.anchors)
                    else:
                        write_force_constants_to_hdf5(
                            reference, filename=target, p2s_map=self.anchors,
                            physical_unit="eV/angstrom^2",
                        )
                    loaded = self.import_fc2(target)
                    np.testing.assert_array_equal(loaded.prim_indices, self.site)
                    raw = loaded.ifc.transpose(0, 2, 1, 3)
                    if suffix == "text":
                        parsed = parse_FORCE_CONSTANTS(target, p2s_map=self.anchors)
                        np.testing.assert_array_equal(raw, parsed if compact else
                                                      parsed[self.anchors])
                        np.testing.assert_allclose(raw, fc2[self.anchors], atol=6e-16,
                                                   rtol=0)
                        reference = parsed
                    else:
                        np.testing.assert_array_equal(raw, fc2[self.anchors])
                    solver = StrictPhononSolver(loaded)
                    actual = [solver.solve_eigenvalues(k)[0]
                              for k in q @ self.primitive.reciprocal_lattice]
                    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0)

                    out = self.root / f"roundtrip.{suffix}"
                    loaded.save_phonopy(out, compact=compact)
                    reader = parse_FORCE_CONSTANTS if suffix == "text" else (
                        read_force_constants_hdf5
                    )
                    restored = reader(out, p2s_map=self.anchors)
                    np.testing.assert_array_equal(restored, reference)

        legacy_text = self.root / "force_constants.txt"
        legacy_npz = self.root / "phonon_fc.npz"
        loaded.save_phonopy_format(legacy_text)
        loaded.save_npz(legacy_npz)
        np.testing.assert_allclose(self.import_fc2(legacy_text).ifc, loaded.ifc,
                                   atol=6e-16, rtol=0)
        np.testing.assert_array_equal(self.import_fc2(legacy_npz).ifc, loaded.ifc)

    def test_fc2_site_permutation_compact_anchors_and_validation(self):
        # Reorder target sites within each species and choose translated anchors.
        permutation = np.array([2, 0, 3, 1, 6, 4, 7, 5])
        reordered = Structure(
            self.supercell.lattice, list(np.array(self.supercell.elements)[permutation]),
            self.supercell.frac_coords[permutation], backend="native",
        )
        fc2 = self.fc2()
        # Use a nonsymmetric, translation-covariant probe to detect either axis error.
        for i in range(self.ns):
            for j in range(self.ns):
                delta = (self.images[j] - self.images[i]) % 4
                fc2[i, j] = np.arange(9).reshape(3, 3) + (
                    100 * self.site[i] + 20 * self.site[j] + delta @ [1, 4, 16]
                )
        transformed = fc2[permutation][:, permutation]
        anchors = np.array([0, 4])
        expected_home = np.argsort(permutation)[self.anchors]
        path = self.root / "translated.hdf5"
        write_force_constants_to_hdf5(
            transformed[anchors], filename=path, p2s_map=anchors,
            physical_unit="eV/angstrom^2",
        )
        loaded = self.import_fc2(path, reordered)
        np.testing.assert_array_equal(loaded.ifc.transpose(0, 2, 1, 3),
                                      transformed[expected_home])
        native_path = self.root / "native.hdf5"
        loaded.save_phonopy(native_path)
        with self.assertRaisesRegex(ValueError, "geometry|positions|order"):
            self.import_fc2(native_path)
        with self.assertRaisesRegex(ValueError, "transformation"):
            self.import_fc2(path, reordered, self.matrix.T)
        with h5py.File(path, "r+") as out:
            out["physical_unit"][0] = "Ry/au^2"
        with self.assertRaisesRegex(ValueError, "physical unit"):
            self.import_fc2(path, reordered)

    @unittest.skipUnless(Phono3py, "Phono3py is required for IFC3 validation")
    def test_fc3_phono3py_both_layouts_and_scattering(self):
        harmonic_matrix = np.diag([2, 1, 1])
        harmonic = Phonopy(
            self.atoms, supercell_matrix=harmonic_matrix.T, primitive_matrix=np.eye(3),
        )
        harmonic_cell = native(harmonic.supercell)
        harmonic_anchors = harmonic.primitive.p2s_map
        fc2 = self.fc2(harmonic_cell.num_atoms)
        fc3 = self.fc3()
        fc2_path = self.root / "fc2.hdf5"
        write_force_constants_to_hdf5(fc2, filename=fc2_path, p2s_map=harmonic_anchors)
        fc2_native = self.import_fc2(fc2_path, harmonic_cell, harmonic_matrix)
        written_fc2 = self.root / "canvas-fc2.hdf5"
        fc2_native.save_phonopy(written_fc2)
        external_fc2 = read_fc2_from_hdf5(written_fc2, p2s_map=harmonic_anchors)
        np.testing.assert_array_equal(external_fc2, fc2[harmonic_anchors])

        def linewidths(ifc3, ifc2=fc2):
            reference = Phono3py(
                self.atoms, supercell_matrix=self.matrix.T, primitive_matrix=np.eye(3),
                is_symmetry=False, phonon_supercell_matrix=harmonic_matrix.T,
            )
            reference.fc2 = ifc2
            reference.fc3 = ifc3
            reference.mesh_numbers = [3, 3, 1]
            reference.sigmas = [.8]
            reference.init_phph_interaction()
            return reference.run_imag_self_energy(
                [0, 1], [300.], frequency_points_at_bands=True,
            ).gammas

        expected = linewidths(fc3)
        self.assertTrue(np.isfinite(expected).all())
        self.assertGreater(float(np.max(expected)), 0.)
        for compact in (True, False):
            tensor = fc3[self.anchors] if compact else fc3
            original = self.root / "phono-fc3.hdf5"
            mask = np.any(tensor != 0, axis=(3, 4, 5)).astype(np.int8)
            write_fc3_to_hdf5(
                tensor, filename=original, p2s_map=self.anchors,
                fc3_nonzero_indices=mask,
            )
            restored, sites, shifts = read_third_order_force_constants(
                original, self.primitive, self.supercell, self.matrix,
            )
            np.testing.assert_array_equal(restored.transpose(0, 2, 4, 1, 3, 5),
                                          fc3[self.anchors])
            result = AnharmonicResult(
                self.primitive, self.supercell, self.matrix, sites, shifts, restored,
                triplet_cutoff=2.0,
            )
            reexport = self.root / "canvas-fc3.hdf5"
            result.save_phono3py(reexport, compact=compact)
            upstream = read_fc3_from_hdf5(reexport, p2s_map=self.anchors)
            np.testing.assert_array_equal(upstream, tensor)
            np.testing.assert_allclose(
                linewidths(upstream, external_fc2), expected, atol=1e-13, rtol=1e-12,
            )
            npz = result.save_ifc3_npz(self.root / "legacy.npz")
            np.testing.assert_array_equal(read_third_order_force_constants(
                npz, self.primitive, self.supercell, self.matrix,
            )[0], restored)

        supercell_path = self.root / "SPOSCAR"
        write_poscar(self.supercell, supercell_path)
        harmonic_path = self.root / "FC2-SPOSCAR"
        write_poscar(harmonic_cell, harmonic_path)
        params = {
            "supercell_matrix": self.matrix.tolist(),
            "qpoint_mesh": [3, 3, 1], "temperatures": [300.],
            "input_fc3_file": str(reexport), "fc3_supercell_file": str(supercell_path),
            "ifc2_supercell": harmonic_matrix.tolist(),
            "input_fc2_file": str(fc2_path), "fc2_supercell_file": str(harmonic_path),
            "output_prefix": str(self.root / "import"),
        }
        with contextlib.redirect_stdout(io.StringIO()), patch.object(
            AnharmonicResult, "plot",
        ):
            output = AnharmonicEngine(self.primitive, None, params).run()
            direct = ThreePhononScatteringEngine(
                fc2_native, restored, sites, shifts, self.supercell,
                q_mesh=(3, 3, 1), temperatures=(300.,), triplet_cutoff=2.0,
            ).run()
        np.testing.assert_array_equal(output.ifc3, restored)
        self.assertEqual(output.triplet_cutoff, 2.0)
        self.assertGreater(float(np.max(direct["linewidths_thz"])), 0.)
        for key in ("frequencies_thz", "linewidths_thz", "kappa_tensors"):
            np.testing.assert_allclose(getattr(output, key), direct[key], rtol=1e-12,
                                       atol=1e-13)

    @unittest.skipUnless(Phono3py, "Phono3py is required for IFC3 validation")
    def test_fc3_translates_both_columns_with_reordered_atoms(self):
        order = np.array([2, 0, 3, 1, 6, 4, 7, 5])
        reordered = Structure(
            self.supercell.lattice, list(np.asarray(self.supercell.elements)[order]),
            self.supercell.frac_coords[order], backend="native",
        )
        full = self.fc3()[order][:, order][:, :, order]
        # Reverse the primitive-row order and anchor in translated images.
        anchors = np.array([4, 0])
        home = np.argsort(order)[self.anchors]
        path = self.root / "translated-fc3.hdf5"
        write_fc3_to_hdf5(full[anchors], filename=path, p2s_map=anchors)
        loaded, sites, _ = read_third_order_force_constants(
            path, self.primitive, reordered, self.matrix,
        )
        np.testing.assert_array_equal(sites, self.site[order])
        np.testing.assert_array_equal(loaded.transpose(0, 2, 4, 1, 3, 5), full[home])

        bad = self.root / "inconsistent-full.hdf5"
        full[0, 0, 0, 0, 0, 0] += .1
        write_fc3_to_hdf5(full, filename=bad)
        with self.assertRaisesRegex(ValueError, "inconsistent under translation"):
            read_third_order_force_constants(
                bad, self.primitive, reordered, self.matrix,
            )

    @unittest.skipUnless(Phono3py, "Phono3py is required for the BTE comparison")
    def test_compute_same_mesh_in_both_programs(self):
        fc2, fc3 = self.fc2(), self.fc3()
        path2, path3 = self.root / "fc2.hdf5", self.root / "fc3.hdf5"
        write_force_constants_to_hdf5(fc2, filename=path2)
        write_fc3_to_hdf5(fc3, filename=path3)
        native_fc2 = self.import_fc2(path2)
        native_fc3, sites, shifts = read_third_order_force_constants(
            path3, self.primitive, self.supercell, self.matrix,
        )

        mesh = (3, 3, 1)
        reference = Phono3py(
            self.atoms, supercell_matrix=self.matrix.T, primitive_matrix=np.eye(3),
            is_symmetry=False, is_mesh_symmetry=False, cutoff_frequency=.05,
        )
        reference.fc2 = fc2
        reference.fc3 = fc3
        reference.mesh_numbers = mesh
        reference.sigmas = [.8]
        reference.init_phph_interaction()
        indices = reference.grid.grg2bzg
        ref_gamma = reference.run_imag_self_energy(
            indices, [300.], frequency_points_at_bands=True,
        ).gammas[0, 0]
        reference.run_thermal_conductivity(temperatures=[300.], is_LBTE=False)
        with contextlib.redirect_stdout(io.StringIO()):
            actual = ThreePhononScatteringEngine(
                native_fc2, native_fc3, sites, shifts, self.supercell,
                q_mesh=mesh, temperatures=[300.], smearing_width=.8,
            ).run()

        order = []
        for q in reference.grid.addresses[indices] / np.asarray(mesh):
            offsets = actual["q_frac"] - q
            offsets -= np.rint(offsets)
            match = np.flatnonzero(np.max(np.abs(offsets), axis=1) < 1e-10)
            self.assertEqual(len(match), 1)
            order.append(match[0])
        self.assertEqual(len(set(order)), len(indices))
        np.testing.assert_allclose(
            actual["frequencies_thz"][order], reference.get_phonon_data()[0][indices],
            atol=5e-7, rtol=0,
        )
        self.assertGreater(float(np.max(ref_gamma)), 1e-5)
        np.testing.assert_allclose(
            actual["linewidths_thz"][0, order], ref_gamma, atol=2e-12, rtol=1e-6,
        )
        xx = [0, 1, 2, 1, 0, 0]
        yy = [0, 1, 2, 2, 2, 1]
        kappa = actual["kappa_tensors"][0, xx, yy]
        upstream = reference.thermal_conductivity.kappa.reshape(-1, 6)[0]
        np.testing.assert_allclose(kappa, upstream, atol=5e-10, rtol=2e-6)


if __name__ == "__main__":
    unittest.main()
