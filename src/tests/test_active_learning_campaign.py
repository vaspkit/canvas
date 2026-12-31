"""Exercise campaign resume and stopping using a small analytic reference pool."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from canvas.active_learning.campaign import run_campaign
from canvas.active_learning.labeling import _geometry_key
from canvas.core.structure import ExtXYZWriter, Structure, write_extxyz
from canvas.workflow.artifacts import digest_file


class Model:
    def compute(self, structure, **kwargs):
        return 0.0, np.zeros((structure.num_atoms, 3)), None


class Trainer:
    def __init__(self, params):
        self.params = params

    def run(self):
        output = self.params["output_dir"]
        output.mkdir()
        path = output / "model.model"
        path.write_text(str(output) + str(self.params["random_seed"]))
        return SimpleNamespace(deployed_model_path=path)


class CampaignTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.dataset = self.root / "initial"
        self.dataset.mkdir()
        method = {"source": "analytic"}
        units = {"energy": "eV", "forces": "eV/Angstrom"}
        files = {}
        for name, distance in zip(("train", "validation", "test"), (2.0, 2.1, 2.2)):
            path = self.dataset / f"{name}.extxyz"
            write_extxyz(path, [self.structure(distance)], energies=[0.0], forces=[np.zeros((2, 3))])
            files[name] = digest_file(path)
        manifest = self.dataset / "dataset.json"
        manifest.write_text(json.dumps({"schema_version": 1, "reference_method": method,
                                        "require_stress": False, "units": units, "files": files}))
        models = []
        for seed in (11, 12):
            path = self.root / f"seed_{seed}.model"
            path.write_text(str(seed))
            models.append({"seed": seed, "model_path": str(path), "sha256": digest_file(path)})
        (self.root / "accepted_models.json").write_text(json.dumps({
            "schema_version": 1, "accepted": True, "dataset_type": "default",
            "models": models, "dataset_manifest": str(manifest),
        }))
        frames = [self.structure(d) for d in (1.3, 1.4, 3.1, 4.0)]
        write_extxyz(self.root / "pool.extxyz", frames)
        archive = self.root / "archive.extxyz"
        write_extxyz(archive, frames, energies=[0.0] * len(frames),
                     forces=[np.zeros((2, 3))] * len(frames))
        (self.root / "archive.json").write_text(json.dumps({
            "reference_method": method, "units": units, "labels_sha256": digest_file(archive),
            "calculations": {_geometry_key(frame): {"electronic_converged": True, "evidence": "analytic"}
                             for frame in frames},
        }))
        self.config = {
            "initial_committee": "accepted_models.json", "max_rounds": 4,
            "label_budget": 2, "force_error_threshold": 0.1, "use_feedback": True,
            "selection": {"trajectories": ["pool.extxyz"], "lower_threshold": 0.05,
                          "upper_threshold": 1.0, "budget": 1, "audit_fraction": 1.0,
                          "random_audit_fraction": 1.0, "feedback_radius": 0.5},
            "training": {"seeds": [11, 12], "training": {"reference_energies": "average"},
                         "limits": {"energy_rmse": 0.1, "force_rmse": 0.1},
                         "max_regression_fraction": 0.05},
        }
        self.config_path = self.root / "configuration.json"
        self.output = self.root / "campaign"
        model = patch("canvas.potentials.mace.MACEPotential", return_value=Model())
        train = patch("canvas.train.engine.TrainEngine", Trainer)
        self.addCleanup(model.stop)
        self.addCleanup(train.stop)
        model.start()
        train.start()

    @staticmethod
    def structure(distance):
        return Structure(np.eye(3) * 12, [[0, 0, 0], [distance, 0, 0]],
                         ["Si", "Si"], coords_are_cartesian=True)

    def run_config(self):
        self.config_path.write_text(json.dumps(self.config))
        return run_campaign(self.config_path, self.output)

    def sampled_config(self):
        write_extxyz(self.root / "initial.extxyz", [self.structure(1.3)])
        self.config["selection"].pop("trajectories")
        self.config["sampling"] = dict(
            initial="initial.extxyz", steps=1,
            md=dict(ensemble_type="nve", temperature_k=0.0, random_seed=31),
        )

    def test_sampled_property_quota(self):
        self.sampled_config()
        first = self.config["sampling"]
        write_extxyz(self.root / "second.extxyz", [self.structure(1.4)])
        self.config["sampling"] = dict(branches=[
            dict(first, target_property="phonon"),
            dict(first, initial="second.extxyz", target_property="barrier"),
        ])
        self.config.update(use_feedback=False)
        selection = self.config["selection"]
        selection.pop("feedback_radius")
        selection.update(audit_fraction=0., random_audit_fraction=0., budget=2,
                         property_budget={"phonon":1,"barrier":1})
        class Different(Model):
            def compute(self, structure, **kwargs):
                return 0., np.full((len(structure),3),.1), None
        with patch("canvas.active_learning.engine._load_model",
                   side_effect=lambda path, **kw: Different() if "12.model" in str(path) else Model()):
            result = self.run_config()
        self.assertEqual(result["labels_reserved"],2)
        file = self.output / "round_001/selection/selection.json"
        selected = json.loads(file.read_text())["selected"]
        self.assertEqual({r["target_property"] for r in selected},{"phonon","barrier"})

    def test_prefetch_while_training_and_frozen_calibration(self):
        from threading import Event
        from canvas.active_learning import campaign

        self.config.update(use_feedback=False, prefetch_labels=True,
                           archive={"labels":"archive.extxyz","provenance":"archive.json"})
        self.config["selection"].pop("feedback_radius")
        file = self.dataset / "dataset.json"
        data = json.loads(file.read_text())
        path = self.dataset / "calibration.extxyz"
        write_extxyz(path,[self.structure(2.3)],energies=[0.],forces=[np.zeros((2,3))])
        data["files"]["calibration"] = digest_file(path)
        data["source_groups"] = {k:[k] for k in data["files"]}
        data["frame_sources"] = {k:[k] for k in data["files"]}
        file.write_text(json.dumps(data))
        labeling, training = Event(), Event()
        replay, train = campaign._replay_labels, campaign.train_committee

        def acquire(source,*args):
            if "round_002" in str(source):
                labeling.set()
                self.assertTrue(training.wait(20))
            return replay(source,*args)

        def fit(*args):
            training.set()
            self.assertTrue(labeling.wait(20))
            return train(*args)

        with patch.object(campaign,"_replay_labels",acquire), patch.object(
                campaign,"train_committee",fit):
            result=self.run_config()
        self.assertEqual(result["status"],"budget_exhausted")
        self.assertEqual([r["prefetched"] for r in result["rounds"]],[1,0])
        self.assertEqual(result["label_ledger"]["reserved"],0)
        self.assertEqual(self.run_config(),result)
        dataset=Path(result["dataset"])
        self.assertEqual((dataset/path.name).read_bytes(),path.read_bytes())
        self.assertEqual(len(json.loads((dataset/"dataset.json").read_text())["frame_sources"]["train"]),3)
        (dataset/path.name).write_bytes(b"change")
        with self.assertRaises(ValueError):
            campaign.verify_dataset(dataset)

    def test_sampling_rejects_leaks_and_conflicting_controls(self):
        self.sampled_config()
        for option in ("verify_deployment", "report_test_metrics"):
            with patch.dict(self.config["training"], {option: False}):
                with self.assertRaisesRegex(ValueError, option):
                    self.run_config()
        with patch.dict(self.config["selection"], trajectories=["pool.extxyz"]):
            with self.assertRaisesRegex(ValueError, "trajectories"):
                self.run_config()
        self.config["sampling"]["initial"] = "initial/test.extxyz"
        with self.assertRaisesRegex(ValueError, "held-out"):
            self.run_config()
        self.assertFalse(self.output.exists())

    def test_sampling_resumes_without_regenerating_md(self):
        self.sampled_config()
        state = self.run_config()
        self.assertEqual(state["status"], "waiting_for_labels")
        self.assertEqual(state["labels_reserved"], 1)
        self.assertEqual(state["last_sampling"]["seed"], 31)
        trajectory = self.output / "round_001/selection/exploration.extxyz"
        with patch("canvas.active_learning.exploration.explore_branches") as explore:
            self.assertEqual(self.run_config(), state)
            explore.assert_not_called()
        trajectory.write_text("modified")
        with self.assertRaisesRegex(ValueError, "artifact checksum"):
            self.run_config()

    def test_multiple_branches_share_one_budget_and_resume(self):
        self.sampled_config()
        original = self.config["sampling"]
        write_extxyz(self.root / "second.extxyz", [self.structure(1.4)])
        second = dict(original, initial="second.extxyz")
        self.config["sampling"] = dict(branches=[original, second])
        state = self.run_config()
        self.assertEqual(state["labels_reserved"], 1)
        self.assertEqual(len(state["last_sampling"]["branches"]), 2)
        folder = self.output / "round_001/selection"
        report = json.loads((folder / "selection.json").read_text())
        self.assertEqual(len(report["selected"]), 1)
        self.assertEqual(len(report["trajectory_sha256"]), 2)
        (folder / "exploration_001.extxyz").write_text("changed")
        with self.assertRaisesRegex(ValueError, "artifact checksum"):
            self.run_config()

    def test_risk_only_pool_rejects_overlap_and_changed_inputs(self):
        self.config["selection"].pop("trajectories")
        self.config["risk_files"] = ["risk.json"]
        path = self.root / "risk.json"
        record = dict(
            task="md", triggers=["force_disagreement"], step=8,
            model_identity="previous", elements=["Si", "Si"], atom_ids=[3, 5],
            pbc=[True] * 3, selective_mask=[[True] * 3] * 2,
            lattice_a=(np.eye(3) * 12).tolist(),
        )
        for distance in (2.1, 1.3, 1.4):
            record["frac_coords"] = self.structure(distance).frac_coords.tolist()
            path.write_text(json.dumps(record))
            if distance == 2.1:
                with self.assertRaisesRegex(ValueError, "held-out"):
                    self.run_config()
            elif distance == 1.3:
                self.assertEqual(self.run_config()["labels_reserved"], 1)
            else:
                with self.assertRaisesRegex(ValueError, "inputs changed"):
                    self.run_config()

    def test_stress_gate_counts_both_shear_entries(self):
        from canvas.active_learning.training import _evaluate

        cell = self.structure(1.3)
        prediction = np.zeros((3, 3))
        prediction[0, 2] = prediction[2, 0] = 0.03
        reference = SimpleNamespace(
            structure=cell, energy=0., forces=np.zeros((2, 3)),
            stress=-prediction.copy(),
        )
        model = Model()
        with patch.object(model, "compute", return_value=(0., reference.forces,
                                                         prediction)):
            metrics, = _evaluate([model], [reference], stress=True)
            self.assertAlmostEqual(metrics["stress_rmse"], 0.06 * np.sqrt(2) / 3)
            prediction[0, 2] = 0.
            with self.assertRaisesRegex(ValueError, "stress tensor"):
                _evaluate([model], [reference], stress=True)

    def test_sampling_worker_error_does_not_publish_or_retrain(self):
        self.sampled_config()
        self.config["archive"] = dict(labels="archive.extxyz", provenance="archive.json")
        with patch("canvas.validation.deployment.verify_member",
                   side_effect=RuntimeError("worker unavailable")):
            with self.assertRaisesRegex(RuntimeError, "worker unavailable"):
                self.run_config()
            committee = self.output / "round_001/committee"
            state = json.loads((self.output / "campaign.json").read_text())
            self.assertEqual(state["committee"], str(self.root / "accepted_models.json"))
            self.assertEqual(state["labels_reserved"], 1)
            self.assertFalse((committee / "accepted_models.json").exists())
            checkpoint = committee / "training_state.json"
            self.assertEqual(len(json.loads(checkpoint.read_text())["members"]), 2)
            fingerprint = digest_file(checkpoint)
            with patch.object(Trainer, "run", side_effect=AssertionError):
                with self.assertRaisesRegex(RuntimeError, "worker unavailable"):
                    self.run_config()
            self.assertEqual(digest_file(checkpoint), fingerprint)

    def test_sampled_rejection_keeps_driver_for_following_round(self):
        self.sampled_config()
        self.config["archive"] = dict(labels="archive.extxyz", provenance="archive.json")
        self.config["max_rounds"] = 2

        class Regressed(Model):
            def compute(self, structure, **kwargs):
                return 2., np.zeros((structure.num_atoms, 3)), None

        def predictor(path, **kwargs):
            return Regressed() if "member_" in str(path) else Model()

        with patch("canvas.active_learning.training._load_model", predictor):
            state = self.run_config()
        self.assertFalse(state["rounds"][0]["accepted"])
        self.assertEqual(state["committee"], str(self.root / "accepted_models.json"))
        self.assertEqual(state["last_sampling"]["seed"], 32)
        self.assertEqual(state["last_sampling"]["driver_sha256"],
                         digest_file(self.root / "seed_11.model"))
        self.assertFalse((self.output / "round_001/committee/accepted_models.json").exists())

    def test_frozen_metrics_and_property_specific_rejection(self):
        self.config["archive"] = {"labels": "archive.extxyz", "provenance": "archive.json"}
        self.config["training"].update(report_test_metrics=True,
            max_regression_fraction={"energy_rmse": .5, "force_rmse": 0.})
        self.config["max_rejections"] = 1

        class Predictor:
            def __init__(self, candidate):
                self.force = .03 if candidate else .02

            def compute(self, structure, **kwargs):
                return .02, np.full((len(structure), 3), self.force), None

        with patch("canvas.active_learning.training._load_model",
                   side_effect=lambda path, **kw: Predictor("member_" in str(path))):
            state = self.run_config()
        first = state["rounds"][0]
        self.assertFalse(first["accepted"])
        self.assertEqual(first["retained_committee"], str(self.root / "accepted_models.json"))
        self.assertEqual({r["metric"] for r in first["violations"]}, {"force_rmse"})
        self.assertEqual(first["cost_counts"]["live_vasp_labels"], 0)
        result = json.loads((self.output / first["validation"]).read_text())
        monitor = result["test_monitor"]
        self.assertEqual(monitor["sha256"], digest_file(self.dataset / "test.extxyz"))
        self.assertFalse(monitor["used_for_acceptance"])
        self.assertEqual(len(monitor["baseline_metrics"]), 2)
        self.assertEqual(self.run_config()["labels_used"], 1)

    def test_archive_runs_two_rounds_and_verifies_artifacts_on_resume(self):
        self.config["archive"] = {"labels": "archive.extxyz", "provenance": "archive.json"}
        state = self.run_config()
        self.assertEqual(state["status"], "budget_exhausted")
        self.assertEqual(state["labels_used"], 2)
        self.assertTrue(all(item["accepted"] for item in state["rounds"]))
        self.assertTrue((self.output / "round_002/refreshed/feedback.json").is_file())
        with patch("canvas.active_learning.campaign.train_committee") as train:
            self.assertEqual(run_campaign(self.config_path, self.output), state)
            train.assert_not_called()
        report = self.output / state["rounds"][0]["feedback"]
        report.write_text("{}")
        with self.assertRaisesRegex(ValueError, "artifact checksum"):
            run_campaign(self.config_path, self.output)

    def test_external_labels_wait_and_resume_same_selection(self):
        self.config["max_rounds"] = 1
        state = self.run_config()
        self.assertEqual(state["status"], "waiting_for_labels")
        self.assertEqual(state["labels_used"], 0)
        batch = Path(state["pending_labels"])
        candidates = batch.parent / "selection/candidates.extxyz"
        checksum = digest_file(candidates)
        from canvas.io.extxyz import read_frames
        from canvas.active_learning.labeling import structure_from_frame

        frame = next(read_frames(candidates))
        key = frame["info"]["candidate_id"]
        structure = structure_from_frame(frame)
        structure.add_site_property("REF_forces", np.zeros((2, 3)))
        batch.mkdir()
        with ExtXYZWriter(batch / "labels.extxyz") as writer:
            writer.write_frame(structure, candidate_id=key, REF_energy="0")
        (batch / "provenance.json").write_text(json.dumps({
            "reference_method": {"source": "analytic"},
            "units": {"energy": "eV", "forces": "eV/Angstrom"},
            "calculations": {key: {"electronic_converged": True, "evidence": "analytic"}},
        }))
        final = run_campaign(self.config_path, self.output)
        self.assertEqual(final["status"], "max_rounds_reached")
        self.assertEqual(final["labels_used"], 1)
        self.assertEqual(digest_file(candidates), checksum)

    def test_interrupted_training_reuses_labeled_stage(self):
        self.config["archive"] = {"labels": "archive.extxyz", "provenance": "archive.json"}
        self.config["label_budget"] = 1
        with patch("canvas.active_learning.campaign.train_committee",
                   side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.run_config()
        saved = self.output / "round_001/feedback.json"
        checksum = digest_file(saved)
        with patch("canvas.active_learning.campaign.measure_feedback") as measure:
            state = run_campaign(self.config_path, self.output)
            measure.assert_not_called()
        self.assertEqual(digest_file(saved), checksum)
        self.assertEqual((state["status"], state["labels_used"]), ("budget_exhausted", 1))

    def test_label_reservation_waits_for_training_approval(self):
        self.config["archive"] = {"labels": "archive.extxyz", "provenance": "archive.json"}
        self.config["label_budget"] = 1
        with patch("canvas.active_learning.campaign.train_committee") as train:
            first = run_campaign(self.config, self.output, base_dir=self.root,
                                 allow_training=False)
            second = run_campaign(self.config, self.output, base_dir=self.root,
                                  allow_training=False)
            train.assert_not_called()
        self.assertEqual(first, second)
        self.assertEqual(second["status"], "waiting_for_training")
        self.assertEqual(second["labels_used"], 0)
        self.assertEqual(second["labels_reserved"], 1)
        self.assertEqual(second["label_ledger"], {
            "limit": 1, "reserved": 1, "committed": 0, "available": 0,
        })
        self.assertEqual(second["pending_label_origin"], "configured_archive")
        self.assertTrue((Path(second["pending_dataset"]) / "dataset.json").is_file())
        resumed = run_campaign(self.config, self.output, base_dir=self.root)
        self.assertEqual(resumed["status"], "budget_exhausted")
        self.assertEqual(resumed["labels_used"], 1)
        self.assertEqual(resumed["labels_reserved"], 0)
        self.assertEqual(resumed["label_ledger"], {
            "limit": 1, "reserved": 0, "committed": 1, "available": 0,
        })
        self.assertEqual(resumed["rounds"][0]["label_origin"], "configured_archive")
        self.assertEqual(resumed["rounds"][0]["label_sha256"], digest_file(
            self.output / "round_001/labels/labels.extxyz",
        ))

    def test_convergence_and_rejection_are_distinct(self):
        self.config["archive"] = {"labels": "archive.extxyz", "provenance": "archive.json"}
        self.config["convergence"] = {"rounds": 1, "min_random_audits": 1, "max_hit_rate": 0.0}
        self.assertEqual(self.run_config()["status"], "converged_within_scope")
        self.output = self.root / "rejection"
        self.config["max_rejections"] = 1

        def reject(dataset, directory, config):
            directory.mkdir()
            report = {"accepted": False}
            (directory / "validation.json").write_text(json.dumps(report))
            return report

        with patch("canvas.active_learning.campaign.train_committee", side_effect=reject):
            final = self.run_config()
        self.assertEqual(final["status"], "no_progress")
        self.assertEqual(final["committee"], str((self.root / "accepted_models.json").resolve()))
        self.assertEqual(final["labels_used"], 1)


if __name__ == "__main__":
    unittest.main()
