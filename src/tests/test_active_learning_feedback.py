"""Verify reference-error feedback through labeling and next-round selection."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from canvas.active_learning import ActiveLearningEngine
from canvas.active_learning.__main__ import main
from canvas.active_learning.feedback import measure_feedback
from canvas.active_learning.labeling import import_labels
from canvas.core.structure import ExtXYZWriter, Structure, write_extxyz
from canvas.workflow.artifacts import digest_file


class ConstantForces:
    def __init__(self, force):
        self.force = force

    def compute(self, structure, **kwargs):
        return 0.0, np.full((structure.num_atoms, 3), self.force), None


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.params = {"model_paths": ["a.model", "b.model"], "lower_threshold": 0.1,
                       "upper_threshold": 1.0, "budget": 1, "audit_fraction": 1.0,
                       "descriptor_bins": 5, "descriptor_cutoff": 5.0}
        for filename in self.params["model_paths"]:
            (self.root / filename).write_text(filename)
        write_extxyz(self.root / "selection_pool.extxyz", [self.structure(2.2)])
        settings = dict(self.params, trajectories=["selection_pool.extxyz"], output_dir="selection")
        with self.models():
            report = ActiveLearningEngine(settings, base_dir=self.root).run().save()
        key = json.loads(report.read_text())["selected"][0]["candidate_id"]
        labels = self.root / "labels.extxyz"
        reference = self.structure(2.2)
        reference.add_site_property("REF_forces", np.zeros((2, 3)))
        with ExtXYZWriter(labels) as writer:
            writer.write_frame(reference, candidate_id=key, REF_energy="0.0")
        provenance = self.root / "provenance.json"
        provenance.write_text(json.dumps({
            "reference_method": {"source": "analytic force fixture"},
            "units": {"energy": "eV", "forces": "eV/Angstrom"},
            "calculations": {key: {"electronic_converged": True, "evidence": "analytic fixture"}},
        }))
        splits = [self.root / f"{name}.extxyz" for name in ("train", "validation", "test")]
        for path, distance in zip(splits, (2.9, 3.2, 3.7)):
            write_extxyz(path, [self.structure(distance)], energies=[0.0],
                         forces=[np.zeros((2, 3))])
        self.selection, self.dataset = report.parent, self.root / "dataset"
        import_labels(self.selection, labels, provenance, *splits, self.dataset)

    @staticmethod
    def structure(distance):
        return Structure(np.eye(3) * 12, [[0, 0, 0], [distance, 0, 0]],
                         ["Si", "Si"], coords_are_cartesian=True)

    @staticmethod
    def models():
        return patch("canvas.potentials.mace.MACEPotential",
                     side_effect=[ConstantForces(0.19), ConstantForces(0.21)])

    def test_observed_error_prioritizes_nearby_unlabeled_audit(self):
        feedback = self.root / "feedback.json"
        with self.models():
            request = self.root / "measure.json"
            request.write_text(json.dumps({
                "active_learning_version": 2, "command": "measure-feedback",
                "parameters": {"selection": str(self.selection), "dataset": str(self.dataset),
                               "output": str(feedback), "force_error_threshold": .15},
            }))
            self.assertEqual(main(["--run", str(request)]), 0)
        observed = json.loads(feedback.read_text())
        self.assertEqual((observed["audit_count"], observed["audit_hits"]), (1, 1))
        self.assertEqual(observed["audit_by_strategy"], {"random": {"count": 1, "hits": 1}})
        row = observed["frames"][0]
        self.assertAlmostEqual(row["force_rmse_ev_per_angstrom"], 0.20)
        self.assertAlmostEqual(row["disagreement_ev_per_angstrom"], np.sqrt(3) * 0.01)

        # Without feedback, coverage favors frame 1. Frame 2 is close to the
        # error anchor but has less novelty, and frame 0 is already labeled.
        write_extxyz(self.root / "next.extxyz", [self.structure(d) for d in (2.2, 1.3, 2.3, 0.2)])
        params = dict(self.params, trajectories=["next.extxyz"], output_dir="round_2",
                      training_reference="dataset/train.extxyz", min_distance_angstrom=0.5)
        with self.models():
            initial = ActiveLearningEngine(params, base_dir=self.root).run()
        feedback_params = dict(params, error_feedback="feedback.json", feedback_radius=0.5)
        with self.models():
            improved = ActiveLearningEngine(feedback_params, base_dir=self.root).run()
        self.assertEqual([row.frame_index for row in initial.selected], [1])
        self.assertEqual([row.frame_index for row in improved.selected], [2])
        self.assertEqual(improved.frames[0].selection_status, "already_labeled")
        self.assertEqual(improved.frames[3].classification, "invalid_geometry")
        self.assertEqual(improved.selected[0].selection_status, "selected_audit")
        self.assertEqual(improved.selected[0].audit_strategy, "targeted")
        self.assertEqual(improved.selected[0].feedback_descriptor_distance, 0.0)
        report = json.loads(improved.save().read_text())
        self.assertEqual(report["error_feedback_sha256"], digest_file(feedback))

        # An audit without a threshold violation leaves the coverage ranking intact.
        no_hits = self.root / "no_hits.json"
        with self.models():
            measure_feedback(self.selection, self.dataset, no_hits, force_error_threshold=0.25)
        with self.models():
            unchanged = ActiveLearningEngine(dict(params, error_feedback="no_hits.json",
                                                   feedback_radius=0.5), base_dir=self.root).run()
        self.assertEqual(initial.selected, unchanged.selected)

        deck = self.root / "INPUT.in"
        deck.write_text("[SYSTEM]\ntask_type = active_learning\n[ACTIVE_LEARNING]\n"
                        + "\n".join(f"{key} = {value!r}" for key, value in
                                    dict(feedback_params, output_dir="deck_selection").items()))
        from canvas.cli import main as canvas_main

        with self.models() as load:
            self.assertEqual(canvas_main(["--run", str(deck), "--validate-only"]), 0)
            load.assert_not_called()
            self.assertEqual(canvas_main(["--run", str(deck)]), 0)
        deck_report = json.loads((self.root / "deck_selection/selection.json").read_text())
        self.assertEqual(deck_report["selected"], report["selected"])
        with self.assertRaisesRegex(ValueError, "at least one audit slot"):
            ActiveLearningEngine(dict(feedback_params, audit_fraction=0), base_dir=self.root)

    def test_random_audit_slots_survive_an_abundance_of_feedback_neighbors(self):
        feedback = self.root / "feedback.json"
        with self.models():
            measure_feedback(self.selection, self.dataset, feedback, force_error_threshold=0.15)
        # Four eligible neighbors before the outside frames, plus one exact
        # duplicate, one previously labeled frame and one close contact.
        distances = (2.3, 2.4, 2.5, 2.6, 1.3, 1.4, 4.3, 4.4, 2.3, 2.2, 0.2)
        write_extxyz(self.root / "mixed.extxyz", [self.structure(d) for d in distances])
        params = dict(self.params, trajectories=["mixed.extxyz"], budget=4,
                      training_reference="dataset/train.extxyz", min_distance_angstrom=0.5,
                      min_frame_spacing=2, error_feedback=str(feedback), feedback_radius=0.5)

        def select(**overrides):
            with self.models():
                return ActiveLearningEngine(dict(params, **overrides), base_dir=self.root).run()

        baseline = select(min_frame_spacing=1)
        self.assertEqual([r.audit_strategy for r in baseline.selected], ["targeted"] * 4)
        reserved = select(min_frame_spacing=1, random_audit_fraction=0.5)
        self.assertEqual([r.audit_strategy for r in reserved.selected],
                         ["random", "random", "targeted", "targeted"])
        mixed = select(random_audit_fraction=0.5)
        self.assertEqual(mixed.selected, select(random_audit_fraction=0.5).selected)
        random = [r for r in mixed.selected if r.audit_strategy == "random"]
        targeted = [r for r in mixed.selected if r.audit_strategy == "targeted"]
        self.assertEqual((len(random), len(targeted)), (2, 2))
        self.assertTrue(all(4 <= r.frame_index <= 7 for r in random))
        self.assertTrue(all(r.feedback_descriptor_distance >= 0.5 for r in random))
        indices = sorted(r.frame_index for r in mixed.selected)
        self.assertTrue(all(b - a >= 2 for a, b in zip(indices, indices[1:])))
        self.assertEqual(mixed.frames[8].selection_status, "duplicate")
        self.assertEqual(mixed.frames[9].selection_status, "already_labeled")
        self.assertEqual(mixed.frames[10].classification, "invalid_geometry")

        selection = mixed.save(self.root / "mixed_selection").parent
        labels = self.root / "mixed_labels.extxyz"
        evidence = {}
        with ExtXYZWriter(labels) as writer:
            for row, structure in zip(mixed.selected, mixed.structures):
                labeled = structure.copy()
                labeled.add_site_property("REF_forces", np.zeros((2, 3)))
                writer.write_frame(labeled, candidate_id=row.candidate_id, REF_energy="0.0")
                evidence[row.candidate_id] = {"electronic_converged": True, "evidence": "analytic fixture"}
        provenance = self.root / "mixed_provenance.json"
        source = json.loads((self.root / "provenance.json").read_text())
        provenance.write_text(json.dumps(dict(source, calculations=evidence)))
        dataset = self.root / "mixed_dataset"
        import_labels(selection, labels, provenance, self.dataset / "train.extxyz",
                      self.dataset / "validation.extxyz", self.dataset / "test.extxyz", dataset)
        with self.models():
            measured = measure_feedback(selection, dataset, self.root / "mixed_feedback.json",
                                        force_error_threshold=0.15)
        report = json.loads(measured.read_text())
        self.assertEqual(report["audit_by_strategy"], {
            "random": {"count": 2, "hits": 2}, "targeted": {"count": 2, "hits": 2},
        })

        # A single slot is apportioned by the seeded draw.
        self.assertEqual(select(budget=1, random_audit_fraction=0.5, seed=2)
                         .selected[0].audit_strategy, "random")
        self.assertEqual(select(budget=1, random_audit_fraction=0.5, seed=4)
                         .selected[0].audit_strategy, "targeted")
        with self.assertRaisesRegex(ValueError, "random_audit_fraction"):
            select(random_audit_fraction=1.1)

        # If no frame is outside the feedback region, use the remaining
        # audit slots for eligible targeted frames.
        write_extxyz(self.root / "near_only.extxyz",
                     [self.structure(d) for d in (2.3, 2.4, 2.5)])
        fallback = select(trajectories=["near_only.extxyz"], budget=2,
                          random_audit_fraction=0.5)
        self.assertEqual([r.audit_strategy for r in fallback.selected], ["targeted", "targeted"])

    def test_refresh_deduplicates_and_retires_corrected_frames(self):
        from canvas.active_learning.feedback import read_feedback_anchors, refresh_feedback

        report = self.root / "history.json"
        with self.models():
            measure_feedback(self.selection, self.dataset, report, force_error_threshold=0.15)
        config = self.root / "accepted_models.json"
        paths = [self.root / name for name in self.params["model_paths"]]
        config.write_text(json.dumps({
            "schema_version": 1, "dataset_type": "default",
            "models": [{"seed": index, "model_path": str(path), "sha256": digest_file(path)}
                       for index, path in enumerate(paths)],
        }))
        prior = json.loads(report.read_text())
        candidate = self.root / "second_candidates.extxyz"
        with ExtXYZWriter(candidate) as writer:
            writer.write_frame(self.structure(2.9), candidate_id="second")
        second = self.root / "second.json"
        second.write_text(json.dumps(dict(
            prior, candidates=str(candidate), candidates_sha256=digest_file(candidate),
            frames=[dict(prior["frames"][0], candidate_id="second")],
        )))
        with patch("canvas.active_learning.engine._predict_forces", side_effect=[
            np.zeros((2, 2, 3)), np.full((2, 2, 3), 0.2),
        ]) as predict, self.models():
            refreshed = refresh_feedback([report, second, report], self.dataset, config,
                                         self.root / "refreshed", lower_threshold=0.1,
                                         force_error_threshold=0.15)
        self.assertEqual(predict.call_count, 2)
        anchors, _ = read_feedback_anchors(refreshed)
        self.assertEqual(len(anchors), 1)
        self.assertEqual(len(json.loads(refreshed.read_text())["frames"]), 2)
        with self.assertRaisesRegex(ValueError, "stale"):
            read_feedback_anchors(refreshed, current_models={"changed": "hash"})

    def test_calibration_reports_sparse_bins_and_guards_independent_labels(self):
        from canvas.active_learning.calibration import calibrate_disagreement

        committee = self.root / "accepted_models.json"
        paths = [self.root / name for name in self.params["model_paths"]]
        committee.write_text(json.dumps({
            "schema_version": 1, "dataset_type": "default",
            "dataset_manifest": str(self.dataset / "dataset.json"),
            "models": [{"seed": index, "model_path": str(path), "sha256": digest_file(path)}
                       for index, path in enumerate(paths)],
        }))
        independent = self.root / "independent.extxyz"
        write_extxyz(independent, [self.structure(4.1), self.structure(4.2)],
                     energies=[0.0, 0.0], forces=[np.zeros((2, 3)), np.full((2, 3), 0.2)])
        settings = dict(bin_edges=[0.01, 0.1], min_count=2, force_error_threshold=0.15)
        with self.models():
            path = calibrate_disagreement(committee, independent, self.root / "cal.json", **settings)
        bins = json.loads(path.read_text())["bins"]
        self.assertEqual([row["count"] for row in bins], [0, 2, 0])
        self.assertIsNone(bins[0]["wilson_95"])
        self.assertEqual((bins[1]["exceedances"], bins[1]["rate"], bins[1]["sufficient"]),
                         (1, 0.5, True))
        self.assertAlmostEqual(bins[1]["wilson_95"][0], 0.0945312057)
        self.assertFalse(bins[2]["sufficient"])
        with self.models():
            request = self.root / "calibrate.json"
            request.write_text(json.dumps({
                "active_learning_version": 2, "command": "calibrate-disagreement",
                "parameters": {"committee": str(committee), "reference": str(independent),
                               "output": str(self.root / "suggestion.json"), "bin_edges": [.01, .1],
                               "force_error_threshold": .15, "min_count": 1,
                               "max_low_disagreement_risk": .10},
            }))
            rc = main(["--run", str(request)])
        self.assertEqual(rc, 0)
        suggestion = json.loads((self.root / "suggestion.json").read_text())["threshold_recommendation"]
        self.assertEqual(suggestion["status"], "risk_bound_exceeds_target")
        self.assertIsNone(suggestion["lower_threshold_ev_per_angstrom"])
        with self.assertRaisesRegex(ValueError, "overlap committee test"):
            calibrate_disagreement(committee, self.dataset / "test.extxyz",
                                   self.root / "bad.json", **settings)

    def test_property_calibration_preserves_missing_and_out_of_domain(self):
        from canvas.active_learning.calibration import property_calibration
        from canvas.active_learning.labeling import ReferenceFrame

        class Response:
            def compute(self, structure, **kwargs):
                return 0., None, np.zeros((3, 3))

        models = [Response(), Response()]
        refs = [ReferenceFrame(self.structure(4.1), 0., np.zeros((2, 3)), np.eye(3)),
                ReferenceFrame(self.structure(4.2), 2., np.zeros((2, 3)))]
        tags = [dict(domain="out_of_domain", energy_pair="one")] * 2
        scores = [dict(disagreement_ev_per_angstrom=.01, force_rmse_ev_per_angstrom=1.)] * 2
        limits = dict.fromkeys(["forces", "stress", "energy_difference"], [.1, .2])
        report = property_calibration(models, refs, tags, limits, 2, scores)
        for key, count in zip(limits, [2, 1, 1]):
            row = report[key]["domains"]["out_of_domain"]
            self.assertEqual(row["count"], count)
            self.assertEqual(row["miss_fraction_of_high_errors"]["rate"], 1.)
            self.assertIsNone(report[key]["domains"]["unknown"]["risk_among_low_spread"]["rate"])
        with self.assertRaisesRegex(ValueError, "two frames"):
            property_calibration(models, refs[:1], tags[:1], limits, 2, scores[:1])

    def test_threshold_suggestion_controls_cumulative_low_disagreement_risk(self):
        from canvas.active_learning.calibration import _recommend_lower_threshold

        suggested = _recommend_lower_threshold([0.1, 0.2, 0.3], [150, 30, 30, 0],
                                                 [0, 0, 12, 0], 20, 0.05)
        self.assertEqual(suggested["status"], "supported")
        self.assertEqual(suggested["lower_threshold_ev_per_angstrom"], 0.2)
        self.assertEqual(suggested["candidates"][1]["count"], 180)
        self.assertFalse(suggested["candidates"][2]["eligible"])
        self.assertAlmostEqual(suggested["candidates"][1]["upper_risk_bound"],
                               1 - (0.05 / 3)**(1 / 180))
        insufficient = _recommend_lower_threshold([0.1], [1, 90], [0, 0], 5, 0.1)
        self.assertIsNone(insufficient["lower_threshold_ev_per_angstrom"])
        self.assertEqual(insufficient["status"], "insufficient_samples")
        uncertain = _recommend_lower_threshold([0.1], [10, 0], [0, 0], 5, 0.05)
        self.assertIsNone(uncertain["lower_threshold_ev_per_angstrom"])
        self.assertEqual(uncertain["status"], "risk_bound_exceeds_target")

    def test_bounded_feedback_preserves_coverage_and_uses_observed_error(self):
        feedback = self.root / "feedback.json"
        with self.models():
            measure_feedback(self.selection, self.dataset, feedback, force_error_threshold=0.15)
        write_extxyz(self.root / "next.extxyz", [self.structure(d) for d in (2.21, 1.3)])
        params = dict(self.params, trajectories=["next.extxyz"],
                      training_reference="dataset/train.extxyz",
                      error_feedback=str(feedback), feedback_radius=0.5)
        with self.models():
            result = ActiveLearningEngine(dict(params, feedback_weight=0.25),
                                          base_dir=self.root).run()
        self.assertEqual(result.selected[0].frame_index, 1)
        self.assertAlmostEqual(result.frames[0].feedback_strength, 0.20 / (0.20 + 0.15))
        self.assertEqual(result.frames[1].feedback_strength, 0)
        with self.assertRaisesRegex(ValueError, "feedback_weight"):
            ActiveLearningEngine(dict(params, feedback_weight=1.1), base_dir=self.root)

    def test_weighted_audit_uses_severity_and_updates_batch_coverage(self):
        from dataclasses import replace
        from canvas.active_learning.result import FrameAssessment

        engine = ActiveLearningEngine(dict(
            self.params, trajectories=["selection_pool.extxyz"],
            training_reference="dataset/train.extxyz", budget=2,
            feedback_weight=0.5, feedback_radius=None, random_audit_fraction=0.0,
        ), base_dir=self.root)
        engine.params["feedback_radius"] = 0.5
        # A and B have equal novelty. B's higher observed error breaks the tie.
        # C is very close to B in descriptor space and is demoted after B.
        records = [replace(
            FrameAssessment(str(i), "pool", i, None, str(i), "low_uncertainty"),
            feedback_strength=strength, feedback_descriptor_distance=0.1,
        ) for i, strength in enumerate((0.55, 0.9, 0.8))]
        features = {"0": {"x": 0.0, "y": 1.0}, "1": {"x": 1.0},
                    "2": {"x": 0.99}}
        selected, _, audit_strategies = engine._select(
            records, features, {"0": 1.0, "1": 1.0, "2": 0.99**2},
        )
        self.assertEqual(selected, ["1", "0"])
        self.assertEqual(audit_strategies, {"1": "targeted", "0": "targeted"})

    def test_feedback_rejects_changed_selection_weights(self):
        (self.root / "a.model").write_text("modified")
        with self.models() as models, self.assertRaisesRegex(ValueError, "model checksum mismatch"):
            measure_feedback(self.selection, self.dataset, self.root / "feedback.json",
                             force_error_threshold=0.15)
        models.assert_not_called()


if __name__ == "__main__":
    unittest.main()
