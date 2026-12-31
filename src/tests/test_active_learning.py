"""Analytic and integration checks for offline active-learning selection."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from canvas.active_learning import ActiveLearningEngine, force_disagreement
from canvas.active_learning.__main__ import main
from canvas.active_learning.engine import _descriptor_distance
from canvas.active_learning.result import FrameAssessment
from canvas.core.structure import Structure, write_extxyz
from canvas.io.extxyz import read_frames
from canvas.workflow.artifacts import digest_file


class AnalyticPotential:
    def __init__(self, amplitude):
        self.amplitude = amplitude

    def compute(self, structure, compute_forces=True, compute_stress=True):
        assert compute_forces and not compute_stress
        distance = np.linalg.norm(np.diff(structure.cartesian_coords, axis=0))
        forces = np.zeros((structure.num_atoms, 3))
        forces[:, 0] = self.amplitude * distance
        return 0.0, forces, None


class ActiveLearningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.params = {
            "trajectories": ["pool.extxyz"], "model_paths": ["a.model", "b.model"],
            "output_dir": "result", "lower_threshold": 0.5, "upper_threshold": 3.5,
            "budget": 3, "min_frame_spacing": 2, "audit_fraction": 0.34,
            "descriptor_cutoff": 5.0, "descriptor_bins": 10,
        }
        for name in self.params["model_paths"]:
            (self.directory / name).write_text(name, encoding="utf-8")
        frames = [
            Structure(np.eye(3) * 12, coords=[[0, 0, 0], [distance, 0, 0]],
                      coords_are_cartesian=True, species=["Si", "Si"],
                      pbc=(True, False, True), info={"step": 100 * index})
            for index, distance in enumerate([0.4, 2.0, 1.1, 3.0, 3.0, 4.0, 0.2])
        ]
        write_extxyz(self.directory / "pool.extxyz", frames, energies=[9.0]*len(frames))
        self.load = patch("canvas.potentials.mace.MACEPotential", side_effect=[
            AnalyticPotential(1), AnalyticPotential(-1),
        ])

    def test_input_deck_matches_json_and_check_does_not_load_models(self):
        from canvas.cli import main as canvas_main

        deck = self.directory / "INPUT.in"
        write_extxyz(self.directory / "train.extxyz", [
            Structure(np.eye(3) * 12, [[0, 0, 0], [1, 0, 0]], ["Si", "Si"],
                      coords_are_cartesian=True)
        ])
        params = dict(self.params, balance_trajectories=True, training_reference="train.extxyz",
                      descriptor_type="radial_angular")
        deck.write_text("[SYSTEM]\ntask_type = active_learning\n[ACTIVE_LEARNING]\n"
                        + "\n".join(f"{key} = {value!r}" for key, value in params.items()))
        with self.load as loader:
            self.assertEqual(canvas_main(["--run", str(deck), "--validate-only"]), 0)
            loader.assert_not_called()
            self.assertFalse((self.directory / "result").exists())
            self.assertEqual(canvas_main(["--run", str(deck)]), 0)
        settings = self.directory / "selection.json"
        settings.write_text(json.dumps({
            "active_learning_version": 2, "command": "select",
            "parameters": {**params, "output_dir": "json_result"},
        }))
        with patch("canvas.potentials.mace.MACEPotential", side_effect=[
            AnalyticPotential(1), AnalyticPotential(-1),
        ]):
            self.assertEqual(main(["--run", str(settings)]), 0)
        report = lambda name: json.loads((self.directory / name / "selection.json").read_text())
        self.assertEqual(report("result")["selected"], report("json_result")["selected"])
        self.assertEqual(report("result")["candidates_sha256"], report("json_result")["candidates_sha256"])

    def test_vector_population_disagreement(self):
        forces = np.array([[[1, 2, 2], [0, 0, 0]], [[-1, -2, -2], [0, 0, 0]]])
        np.testing.assert_allclose(force_disagreement(forces), [3, 0])
        np.testing.assert_allclose(force_disagreement(forces[:, ::-1]), [0, 3])
        np.testing.assert_allclose(force_disagreement(np.repeat(forces[:1], 3, axis=0)), 0)
        forces = forces.astype(float)
        forces[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            force_disagreement(forces)

    def test_offline_cli_selection_and_export(self):
        config = self.directory / "selection.json"
        config.write_text(json.dumps({
            "active_learning_version": 2, "command": "select", "parameters": self.params,
        }), encoding="utf-8")
        with self.load:
            self.assertEqual(main(["--run", str(config)]), 0)
        output = self.directory / "result"
        report = json.loads((output / "selection.json").read_text())
        self.assertEqual([r["frame_index"] for r in report["selected"][:2]], [3, 1])
        self.assertIn(report["selected"][2]["frame_index"], [0, 6])
        self.assertEqual(report["selected"][0]["step"], 300)
        self.assertEqual(report["frames"][4]["selection_status"], "duplicate")
        self.assertEqual(report["frames"][5]["classification"], "high_uncertainty")
        frames = list(read_frames(output / "candidates.extxyz"))
        self.assertEqual(len(frames), 3)
        self.assertEqual(frames[0]["pbc"], (True, False, True))
        self.assertNotIn("energy", frames[0]["info"])
        self.assertNotIn("forces", frames[0]["properties"])
        self.assertEqual(frames[0]["info"]["candidate_id"], report["selected"][0]["candidate_id"])
        self.assertEqual(main(["--run", str(config)]), 2)

    def test_reproducibility_and_minimum_distance_guard(self):
        params = {**self.params, "min_distance_angstrom": 0.3}
        results = []
        for _ in range(2):
            with patch("canvas.potentials.mace.MACEPotential", side_effect=[
                AnalyticPotential(1), AnalyticPotential(-1),
            ]):
                result = ActiveLearningEngine(params, base_dir=self.directory).run()
            results.append(result.selected)
            self.assertEqual(result.frames[6].classification, "invalid_geometry")
        self.assertEqual(results[0], results[1])

    def test_reject_identical_checkpoint_contents_before_model_loading(self):
        (self.directory / "b.model").write_bytes((self.directory / "a.model").read_bytes())
        with self.load as loader:
            with self.assertRaisesRegex(ValueError, "distinct model contents"):
                ActiveLearningEngine(self.params, base_dir=self.directory).run()
            loader.assert_not_called()

    def test_balanced_selection_prioritizes_underrepresented_trajectories(self):
        for name, distances in (("a.extxyz", [0.2, 2.9, 3.1, 4.0]),
                                ("b.extxyz", [0.3, 1.2]),
                                ("c.extxyz", [0.4, 4.5])):
            write_extxyz(self.directory / name, [
                Structure(np.eye(3) * 12, [[0, 0, 0], [distance, 0, 0]],
                          ["Si", "Si"], coords_are_cartesian=True)
                for distance in distances
            ])
        params = {**self.params, "trajectories": ["a.extxyz", "b.extxyz", "c.extxyz"],
                  "budget": 5, "audit_fraction": 0.4, "min_frame_spacing": 1}
        with patch("canvas.potentials.mace.MACEPotential", side_effect=[
            AnalyticPotential(1), AnalyticPotential(-1),
        ] * 2):
            result = ActiveLearningEngine(dict(params, balance_trajectories=True),
                                          base_dir=self.directory).run()
            repeat = ActiveLearningEngine(dict(params, balance_trajectories=True),
                                          base_dir=self.directory).run()
        self.assertEqual(result.selected, repeat.selected)
        names = [Path(frame.trajectory).name for frame in result.selected]
        self.assertEqual(len(set(names[-2:])), 2)
        self.assertEqual(set(names), {"a.extxyz", "b.extxyz", "c.extxyz"})
        self.assertTrue(all(frame.classification != "high_uncertainty"
                            for frame in result.selected))
        self.assertEqual(len(result.selected), params["budget"])

    def test_property_budget_and_unlabeled_events(self):
        sources = ["strain", "neb", "wall"]
        for i, name in enumerate(sources):
            frames = [Structure(np.eye(3)*(11+i), [[0., 0., 0.], [d, 0., 0.]],
                                ["Si", "Si"], coords_are_cartesian=True,
                                info={"target_property": name})
                      for d in (.2, 1.1, 2.9)]
            write_extxyz(self.directory / name, frames)
        params = dict(self.params, trajectories=sources, budget=4, audit_fraction=.25,
                      random_audit_fraction=1., property_budget=dict.fromkeys(sources, 1))
        with self.load:
            result = ActiveLearningEngine(params, base_dir=self.directory).run()
        self.assertEqual({row.target_property for row in result.selected[:3]}, set(sources))
        self.assertEqual(result.selected[-1].audit_strategy, "random")
        labels = {row.candidate_id: True for row in result.frames}
        labels[result.frames[0].candidate_id] = None
        report = result.coverage(labels)
        self.assertEqual(sum(r["unknown"] for r in report.values()), 1)
        self.assertEqual(sum(r["high_error"] for r in report.values()), 8)
        with self.assertRaisesRegex(ValueError, "property_budget"):
            ActiveLearningEngine(dict(params, budget=5), base_dir=self.directory)

    def test_strata_cover_rare_channel_without_adjacent_frames(self):
        records = []
        for index, distance in enumerate([3.1, 2.5, 1.2, 3.05]):
            records.append(Structure(
                np.eye(3) * 12, [[0, 0, 0], [distance, 0, 0]], ["Si", "Si"],
                coords_are_cartesian=True,
                info=dict(defect_environment="vacancy", strain_bin="low",
                          reaction_channel="rare" if index == 3 else "common")))
        write_extxyz(self.directory / "tagged.extxyz", records)
        params = dict(self.params, trajectories=["tagged.extxyz"], budget=2,
                      audit_fraction=0., descriptor_bins=5,
                      stratify_by=["defect_environment", "strain_bin", "reaction_channel"])
        with self.load:
            result = ActiveLearningEngine(params, base_dir=self.directory).run()
        self.assertEqual([row.frame_index for row in result.selected], [0, 3])
        self.assertEqual(result.selected[1].stratum, ("vacancy", "low", "rare"))
        self.assertEqual(result.structures[1].info["reaction_channel"], "rare")
        with self.assertRaisesRegex(ValueError, "stratify_by"):
            ActiveLearningEngine(dict(params, stratify_by=["invalid"]),
                                 base_dir=self.directory)

    def test_balancing_changes_coverage_at_equal_budget(self):
        for name, distances in (("a.extxyz", [3.1, 1.2]), ("b.extxyz", [3.05])):
            write_extxyz(self.directory / name, [
                Structure(np.eye(3) * 12, [[0, 0, 0], [distance, 0, 0]],
                          ["Si", "Si"], coords_are_cartesian=True)
                for distance in distances
            ])
        params = {**self.params, "trajectories": ["a.extxyz", "b.extxyz"],
                  "budget": 2, "audit_fraction": 0.0, "descriptor_bins": 5, "min_frame_spacing": 1}
        for balance, expected in ((False, ["a.extxyz", "a.extxyz"]),
                                  (True, ["a.extxyz", "b.extxyz"])):
            with patch("canvas.potentials.mace.MACEPotential", side_effect=[
                AnalyticPotential(1), AnalyticPotential(-1),
            ]):
                result = ActiveLearningEngine(dict(params, balance_trajectories=balance),
                                              base_dir=self.directory).run()
            self.assertEqual([Path(row.trajectory).name for row in result.selected], expected)

    def test_training_coverage_prioritizes_novel_geometry_and_audit(self):
        def frame(distance, shift=0):
            return Structure(np.eye(3) * 12, [[shift, 0, 0], [distance + shift, 0, 0]],
                             ["Si", "Si"], coords_are_cartesian=True)

        write_extxyz(self.directory / "train.extxyz", [frame(0.3), frame(3.2)])
        write_extxyz(self.directory / "coverage.extxyz", [
            frame(0.3, 12), frame(0.4), frame(1.1), frame(1.9),
            frame(2.6), frame(3.1), frame(4.0),
        ])
        params = {**self.params, "trajectories": ["coverage.extxyz"],
                  "training_reference": "train.extxyz", "lower_threshold": 1.2,
                  "descriptor_bins": 5, "budget": 2, "audit_fraction": 0.5,
                  "min_frame_spacing": 1}
        with self.load:
            result = ActiveLearningEngine(params, base_dir=self.directory).run()
        # Frame 2 is a novel audit. Its histogram already covers frame 3.
        self.assertEqual([row.frame_index for row in result.selected], [4, 2])
        self.assertEqual(result.selected[1].selection_status, "selected_audit")
        self.assertEqual(result.frames[0].selection_status, "already_labeled")
        self.assertEqual(result.frames[5].training_descriptor_distance, 0.0)
        self.assertEqual(result.frames[6].classification, "high_uncertainty")
        report = json.loads(result.save().read_text())
        self.assertEqual(report["training_reference_sha256"],
                         digest_file(self.directory / "train.extxyz"))
        self.assertGreater(report["selected"][0]["training_descriptor_distance"], 0.0)

    def test_training_coverage_combines_signals_and_updates_ranking(self):
        # The training descriptor is zero. A has the greatest disagreement,
        # D has the greatest distance, and B has the greatest combined score.
        records = [
            FrameAssessment(name, "pool.extxyz", i, None, name, "candidate", force)
            for i, (name, force) in enumerate((("A", 10), ("B", 8), ("C", 9), ("D", 3)))
        ]
        values = {"A": 4.0, "B": 6.0, "C": 5.0, "D": 9.0}
        features = {name: {("Si", "Si", 0): value} for name, value in values.items()}
        (self.directory / "train.extxyz").touch()
        engine = ActiveLearningEngine(dict(
            self.params, training_reference="train.extxyz", budget=2,
            min_frame_spacing=1, audit_fraction=0.0, upper_threshold=11.0,
        ), base_dir=self.directory)
        distances = {name: value**2 for name, value in values.items()}
        selected, _, _ = engine._select(records, features, distances)
        # C was second before selection. B covers it, so A moves ahead of C.
        self.assertEqual(selected, ["B", "A"])
        self.assertEqual(distances["C"], 1.0)

    def test_radial_angular_distinguishes_angles_and_respects_geometry_invariances(self):
        params = dict(self.params, descriptor_cutoff=2.5, descriptor_bins=12)
        radial = ActiveLearningEngine(params, base_dir=self.directory)
        angular = ActiveLearningEngine(dict(params, descriptor_type="radial_angular"),
                                       base_dir=self.directory)

        def describe(engine, structure):
            return engine._describe(structure, engine._neighbors(structure))

        cell = np.eye(3) * 12
        linear = Structure(cell, [[0, 0, 0], [2, 0, 0], [-2, 0, 0]],
                           ["Si", "O", "O"], coords_are_cartesian=True)
        bent = Structure(cell, [[0, 0, 0], [2, 0, 0], [0, 2, 0]],
                         ["Si", "O", "O"], coords_are_cartesian=True)
        self.assertEqual(describe(radial, linear), describe(radial, bent))
        baseline = describe(angular, bent)
        self.assertGreater(_descriptor_distance(describe(angular, linear), baseline), 0.0)
        rotation = np.array([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]])
        coords = bent.cartesian_coords[[2, 0, 1]] @ rotation + [0.2, 0.4, 0.1]
        rotated_cell = cell @ rotation
        coords[0] += rotated_cell[0]
        transformed = Structure(rotated_cell, coords, ["O", "Si", "O"],
                                coords_are_cartesian=True)
        self.assertLess(_descriptor_distance(describe(angular, transformed), baseline), 1e-24)

    def test_radial_angular_is_continuous_at_radial_bin_boundary_and_cutoff(self):
        params = dict(self.params, descriptor_cutoff=2.5, descriptor_bins=10)
        radial = ActiveLearningEngine(params, base_dir=self.directory)
        angular = ActiveLearningEngine(dict(params, descriptor_type="radial_angular"),
                                       base_dir=self.directory)

        def describe(engine, distance):
            structure = Structure(np.eye(3) * 12, [[0, 0, 0], [distance, 0, 0]],
                                  ["Si", "Si"], coords_are_cartesian=True)
            return engine._describe(structure, engine._neighbors(structure))

        self.assertGreater(_descriptor_distance(describe(radial, 1.24999),
                                                describe(radial, 1.25001)), 1.0)
        self.assertLess(_descriptor_distance(describe(angular, 1.24999),
                                             describe(angular, 1.25001)), 1e-8)
        self.assertLess(_descriptor_distance(describe(angular, 2.49999),
                                             describe(angular, 2.50001)), 1e-18)

    def test_local_coverage_retains_a_local_geometric_change_after_replication(self):
        from itertools import product
        from canvas.active_learning.local_coverage import EnvironmentBank, top_k_mean

        def crystal(n, displaced=False):
            positions = 2.0 * np.array(list(product(range(n), repeat=3)), dtype=float)
            if displaced:
                positions[0] += [0.125, 0.0, 0.0]
            return Structure(np.eye(3) * 2 * n, positions, ["Si"] * len(positions),
                             coords_are_cartesian=True)

        settings = dict(self.params, descriptor_type="radial_angular",
                        descriptor_cutoff=2.5, descriptor_bins=12)
        write_extxyz(self.directory / "train.extxyz", [crystal(3)])
        local = ActiveLearningEngine(dict(settings, training_reference="train.extxyz",
                                          local_coverage_top_k=3), base_dir=self.directory)
        frame = ActiveLearningEngine(settings, base_dir=self.directory)

        def describe(engine, structure):
            return engine._describe(structure, engine._neighbors(structure))

        bank = EnvironmentBank(describe(local, crystal(3)))
        scores = [top_k_mean(bank.nearest(describe(local, crystal(n, True))), 3)
                  for n in (3, 4)]
        self.assertGreater(scores[0], 0.0)
        self.assertAlmostEqual(scores[0], scores[1], places=12)
        frame_scores = [_descriptor_distance(describe(frame, crystal(n, True)),
                                             describe(frame, crystal(n))) for n in (3, 4)]
        self.assertGreater(frame_scores[0], frame_scores[1])
        self.assertTrue(np.allclose(bank.nearest(describe(local, crystal(4))), 0, atol=1e-12))

    def test_local_batch_coverage_combines_reference_environments_per_atom(self):
        engine = ActiveLearningEngine(dict(
            self.params, training_reference="pool.extxyz", descriptor_type="radial_angular",
            local_coverage_top_k=2, budget=2, audit_fraction=0.0, min_frame_spacing=1,
        ), base_dir=self.directory)
        records = [FrameAssessment(name, "pool", i, None, name, "candidate", 1.0)
                   for i, name in enumerate(("A", "B", "C"))]
        features = {"A": (("Si", {"x": 1.0}), ("O", {"x": 0.0})),
                    "B": (("Si", {"x": 1.0}), ("O", {"x": 1.0})),
                    "C": (("Si", {"x": 3.0}), ("O", {"x": 1.0}))}
        nearest = {"A": np.array([0.8, 0.8]), "B": np.array([0.8, 0.0]),
                   "C": np.array([0.7, 0.0])}
        distances = {key: float(values.mean())**2 for key, values in nearest.items()}
        selected, _, _ = engine._select(records, features, distances, local_distances=nearest)
        self.assertEqual(selected, ["A", "C"])
        np.testing.assert_array_equal(nearest["B"], [0.0, 0.0])

    def test_top_k_force_ranking_separates_single_and_multiple_disagreeing_atoms(self):
        frames = [
            Structure(np.eye(3) * 12, [[0, 0, 0], [marker, 0, 0], [4, 0, 0]],
                      ["Si", "Si", "Si"], coords_are_cartesian=True)
            for marker in (1, 2, 3)
        ]
        write_extxyz(self.directory / "force_pool.extxyz", frames)

        class AnalyticSpread:
            def __init__(self, sign):
                self.sign = sign

            def compute(self, structure, **kwargs):
                marker = round(structure.cartesian_coords[1, 0])
                forces = np.zeros((3, 3))
                forces[:, 0] = self.sign * np.array([(2, 0, 0), (2, 2, 0), (3, 0, 0)][marker - 1])
                return 0.0, forces, None

        for k, selected_index in ((1, 0), (2, 1), (10, 1)):
            params = dict(self.params, trajectories=["force_pool.extxyz"], disagreement_top_k=k,
                          budget=1, lower_threshold=1.1, upper_threshold=3.0)
            with patch("canvas.potentials.mace.MACEPotential", side_effect=[
                AnalyticSpread(1), AnalyticSpread(-1),
            ]):
                result = ActiveLearningEngine(params, base_dir=self.directory).run()
            self.assertEqual(result.selected[0].frame_index, selected_index)
            self.assertEqual(result.frames[2].classification, "high_uncertainty")

    def test_invalid_configuration(self):
        for change in ({"budget": True}, {"upper_threshold": float("nan")},
                       {"lower_threshold": 5}, {"balance_trajectories": 1},
                       {"training_reference": "missing.extxyz"}, {"descriptor_type": "unknown"},
                       {"unexpected": 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ActiveLearningEngine({**self.params, **change}, base_dir=self.directory)


if __name__ == "__main__":
    unittest.main()
