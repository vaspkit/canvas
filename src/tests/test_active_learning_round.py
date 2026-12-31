"""Round-trip checks for reference labels, committee training, and MD exploration."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from canvas.active_learning import ActiveLearningEngine
from canvas.active_learning.exploration import explore
from canvas.active_learning.labeling import import_labels, read_reference, verify_dataset
from canvas.active_learning.training import train_committee
from canvas.core.structure import ExtXYZWriter, Structure
from canvas.io.checkpoint import atomic_dump_json
from canvas.workflow.artifacts import digest_file


class ConstantPotential:
    def __init__(self, force=0.0):
        self.force = force

    def compute(self, structure, compute_forces=True, compute_stress=True):
        return 0.0, np.full((structure.num_atoms, 3), self.force), None


class RoundTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.selection = self.root / "selection"
        self.selection.mkdir()
        self.candidates = self.selection / "candidates.extxyz"
        with ExtXYZWriter(self.candidates) as writer:
            writer.write_frame(self.structure(2.0), candidate_id="a")
        (self.selection / "selection.json").write_text(json.dumps({
            "schema_version": 1, "candidates_sha256": digest_file(self.candidates),
            "selected": [{"candidate_id": "a"}],
        }))
        self.labels = self.root / "labels.extxyz"
        self.write_labels(2.0)
        self.provenance = self.root / "provenance.json"
        self.provenance.write_text(json.dumps({
            "reference_method": {"backend": "analytic_fixture"},
            "units": {"energy": "eV", "forces": "eV/Angstrom", "stress": "eV/Angstrom^3"},
            "stress_convention": "tensile_positive_cauchy",
            "calculations": {"a": {"electronic_converged": True, "evidence": "analytic fixture"}},
        }))
        self.splits = [self.root / f"initial_{i}.extxyz" for i in range(3)]
        for i, path in enumerate(self.splits):
            with ExtXYZWriter(path) as writer:
                writer.write_frame(self.structure(3.0+i), energy=0.0,
                                   forces=np.zeros((2, 3)))
        self.dataset = self.root / "dataset"

    @staticmethod
    def structure(distance):
        return Structure(np.eye(3)*12, coords=[[0, 0, 0], [distance, 0, 0]],
                         coords_are_cartesian=True, species=["Si", "Si"], pbc=(True, False, True))

    def write_labels(self, distance):
        structure = self.structure(distance)
        structure.add_site_property("REF_forces", np.zeros((2, 3)))
        with ExtXYZWriter(self.labels) as writer:
            writer.write_frame(structure, candidate_id="a", REF_energy="0",
                               REF_stress="1 0 0 0 -2 0 0 0 3")

    def import_batch(self):
        return import_labels(self.selection, self.labels, self.provenance,
                             *self.splits, self.dataset)

    def test_force_only_and_solver_identity(self):
        structure = self.structure(2.)
        structure.add_site_property("REF_forces", np.zeros((2, 3)))
        with ExtXYZWriter(self.labels) as writer:
            writer.write_frame(structure, candidate_id="a")
        provenance = json.loads(self.provenance.read_text())
        provenance["units"] = {"forces": "eV/Angstrom"}
        calc = provenance["calculations"]["a"]
        calc["solver_to_candidate"] = [1, 1]
        self.provenance.write_text(json.dumps(provenance))
        with self.assertRaisesRegex(ValueError, "permutation"):
            self.import_batch()
        calc["solver_to_candidate"] = [1, 0]
        calc["calculation_record"] = {"electronic_converged": False}
        self.provenance.write_text(json.dumps(provenance))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.import_batch()
        calc["calculation_record"]["electronic_converged"] = True
        self.provenance.write_text(json.dumps(provenance))
        self.import_batch()
        manifest = verify_dataset(self.dataset)
        receipt = manifest["label_provenance"]["a"]
        self.assertEqual(receipt["available"], dict(
            energy=False, forces=True, stress=False, polarization=False))
        self.assertIsNone(receipt["electric_branch"])
        from canvas.io.extxyz import read_frames

        last = list(read_frames(self.dataset / "train.extxyz"))[-1]
        self.assertNotIn("REF_energy", last["info"])
        self.assertNotIn("REF_stress", last["info"])
        with self.assertRaisesRegex(ValueError, "requires energy"):
            train_committee(self.dataset, self.root / "train", {})

    def test_idempotent_label_import_and_checksum(self):
        path = self.import_batch()
        self.assertEqual(path, self.import_batch())
        self.assertEqual(verify_dataset(self.dataset)["frame_counts"]["train"], 2)
        data = read_reference(self.dataset / "train.extxyz")
        np.testing.assert_array_equal(data[-1].stress, np.diag([1, -2, 3]))
        self.write_labels(2.2)
        with self.assertRaisesRegex(ValueError, "different inputs"):
            self.import_batch()
        (self.dataset / "train.extxyz").write_text("modified")
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify_dataset(self.dataset)

    def test_mismatched_geometry_and_split_leakage(self):
        self.write_labels(2.2)
        with self.assertRaisesRegex(ValueError, "does not match candidate"):
            self.import_batch()
        self.write_labels(2.0)
        self.splits[2].write_bytes(self.splits[1].read_bytes())
        with self.assertRaisesRegex(ValueError, "multiple data splits"):
            self.import_batch()
        self.assertFalse(self.dataset.exists())

    def test_interrupted_training_resume_accept_and_reject(self):
        self.import_batch()
        calls = []
        fail_once = [True]

        class Trainer:
            def __init__(self, params):
                self.params = params

            def run(self):
                seed = self.params["random_seed"]
                calls.append(seed)
                directory = self.params["output_dir"]
                directory.mkdir()
                if seed == 11 and fail_once[0]:
                    fail_once[0] = False
                    raise RuntimeError("interrupted")
                model = directory / "result.model"
                model.write_text(str(seed))
                return SimpleNamespace(deployed_model_path=model)

        config = {"seeds": [10, 11], "training": {"reference_energies": "average"},
                  "limits": {"energy_rmse": 0.1, "force_rmse": 0.1}}
        output = self.root / "training"
        with patch("canvas.train.engine.TrainEngine", Trainer):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                train_committee(self.dataset, output, config)
            self.assertFalse((output / "accepted_models.json").exists())
            with patch("canvas.potentials.mace.MACEPotential", return_value=ConstantPotential()):
                self.assertTrue(train_committee(self.dataset, output, config)["accepted"])
                self.assertTrue(train_committee(self.dataset, output, config)["accepted"])
            self.assertEqual(calls, [10, 11, 11])
            with patch("canvas.potentials.mace.MACEPotential", return_value=ConstantPotential(1)):
                rejected = self.root / "rejected"
                self.assertFalse(train_committee(self.dataset, rejected, config)["accepted"])
                self.assertFalse((rejected / "accepted_models.json").exists())
            self.assertTrue((output / "accepted_models.json").is_file())

    def test_calibrated_training_resume_checks_both_model_files(self):
        self.import_batch()
        calls = []

        class Trainer:
            def __init__(self, params):
                self.params = params

            def run(self):
                calls.append(self.params["random_seed"])
                directory = self.params["output_dir"]
                directory.mkdir()
                model = directory / "raw.model"
                model.write_text(str(calls[-1]))
                return SimpleNamespace(deployed_model_path=model)

        def export(record, train, validation, element, options):
            self.assertEqual((len(train), len(validation), element), (2, 1, "Si"))
            source = Path(record["model_path"])
            target = source.with_name("energy_calibrated.model")
            target.write_text(source.read_text() + "-calibrated")
            return {**record, "model_path": str(target), "sha256": digest_file(target),
                    "energy_calibration": {"source_model_path": str(source),
                                           "source_sha256": record["sha256"]}}

        config = {"seeds": [10, 11], "training": {"reference_energies": "average"},
                  "limits": {"energy_rmse": 0.1, "force_rmse": 0.1},
                  "calibrate_energy": True}
        output = self.root / "calibrated"
        with patch("canvas.train.engine.TrainEngine", Trainer), patch(
                "canvas.active_learning.energy_calibration.calibrate_member",
                side_effect=export), patch(
                "canvas.potentials.mace.MACEPotential", return_value=ConstantPotential()):
            report = train_committee(self.dataset, output, config)
            self.assertTrue(report["accepted"])
            self.assertEqual(train_committee(self.dataset, output, config), report)
            self.assertEqual(calls, [10, 11])
            model = report["models"][0]
            self.assertEqual(Path(model["model_path"]).name, "energy_calibrated.model")
            manifest = json.loads((output / "accepted_models.json").read_text())
            self.assertEqual(manifest["models"], report["models"])
            Path(model["energy_calibration"]["source_model_path"]).write_text("changed")
            with self.assertRaisesRegex(ValueError, "Source model checksum mismatch"):
                train_committee(self.dataset, output, config)

    def test_finetune_active_learning_uses_seed_matched_accepted_models(self):
        dataset_path = self.import_batch()
        manifest = verify_dataset(self.dataset)
        base = self.root / "parent_data"
        base.mkdir()
        for name in ("validation", "test"):
            (base / f"{name}.extxyz").write_bytes((self.dataset / f"{name}.extxyz").read_bytes())
        from canvas.active_learning.labeling import _write_reference

        _write_reference(base / "train.extxyz", read_reference(self.dataset / "train.extxyz")[:1])
        paths = {name: digest_file(base / f"{name}.extxyz")
                 for name in ("train", "validation", "test")}
        atomic_dump_json({**manifest, "files": paths}, base / "dataset.json")
        artifacts = self.root / "parent"
        calls = []

        class Trainer:
            def __init__(self, params):
                self.params = params

            def run(self):
                seed = self.params["random_seed"]
                calls.append(dict(self.params))
                directory = self.params["output_dir"]
                directory.mkdir()
                deployed = directory / "compiled.model"
                trainable = directory / "eager.model"
                deployed.write_text(f"compiled-{seed}")
                trainable.write_text(f"eager-{seed}")
                return SimpleNamespace(deployed_model_path=deployed,
                                       metadata={"trainable_model_path": str(trainable)})

        config = {"seeds": [10, 11], "training": {"reference_energies": "average"},
                  "limits": {"energy_rmse": 0.1, "force_rmse": 0.1}}
        with patch("canvas.train.engine.TrainEngine", Trainer), patch(
                "canvas.potentials.mace.MACEPotential", return_value=ConstantPotential()):
            baseline = train_committee(base, artifacts, config)
            self.assertTrue(baseline["accepted"])
            parent = artifacts / "accepted_models.json"
            fine = dict(config, seeds=[11, 10], training={}, parent_committee=str(parent),
                        max_regression_fraction=0.05)
            output = self.root / "fine"
            report = train_committee(self.dataset, output, fine)
            self.assertTrue(report["accepted"])
            self.assertEqual(report["dataset_manifest"], str(dataset_path.resolve()))
            self.assertEqual([row["seed"] for row in report["models"]], [11, 10])
            self.assertEqual([call["potential_path"].read_text() for call in calls[2:]],
                             ["eager-11", "eager-10"])
            self.assertTrue(all(call["resume_calc"] is False for call in calls[2:]))
            self.assertEqual(train_committee(self.dataset, output, fine), report)
            self.assertEqual(len(calls), 4)
            accepted = output / "accepted_models.json"
            params = {"accepted_committee": str(accepted), "trajectories": [str(self.candidates)],
                      "lower_threshold": 0, "upper_threshold": 1, "budget": 1}
            engine = ActiveLearningEngine(params)
            self.assertEqual(len(engine.run().selected), 1)

            with patch("canvas.potentials.mace.MACEPotential",
                       side_effect=lambda model_path, **kwargs: ConstantPotential(
                           0.2 if "rejected" in Path(model_path).parts else 0.0
                       )):
                rejected = self.root / "rejected"
                self.assertFalse(train_committee(self.dataset, rejected, fine)["accepted"])
                self.assertFalse((rejected / "accepted_models.json").exists())
                with self.assertRaisesRegex(ValueError, "Expected an accepted committee"):
                    ActiveLearningEngine(dict(params,
                        accepted_committee=str(rejected / "validation.json")))

            member = report["models"][0]
            Path(member["trainable_model_path"]).write_text("tampered")
            with self.assertRaisesRegex(ValueError, "Trainable model checksum mismatch"):
                train_committee(self.dataset, output, fine)

            # A fresh round must retain all earlier energy and force labels.
            references = read_reference(self.dataset / "train.extxyz")
            references[0].energy += 0.5
            _write_reference(self.dataset / "train.extxyz", references)
            manifest["files"]["train"] = digest_file(self.dataset / "train.extxyz")
            atomic_dump_json(manifest, dataset_path)
            with self.assertRaisesRegex(ValueError, "changed a parent training label"):
                train_committee(self.dataset, self.root / "changed_labels", fine)

    def test_online_md_stops_at_trigger_and_records_step(self):
        initial = self.root / "initial.extxyz"
        with ExtXYZWriter(initial) as writer:
            writer.write_frame(self.structure(2))
        models = [self.root / "a.model", self.root / "b.model"]
        for path in models:
            path.write_text(path.name)
        settings = {"model_paths": list(map(str, models)), "output_dir": str(self.root / "md"),
                    "budget": 2, "lower_threshold": 0.01, "upper_threshold": 0.5,
                    "frame_stride": 2}

        class TriggerPotential(ConstantPotential):
            def __init__(self):
                self.calls = 0

            def compute(self, structure, **kwargs):
                self.calls += 1
                return ConstantPotential(1.0 if self.calls > 1 else 0.0).compute(structure)

        with patch("canvas.potentials.mace.MACEPotential", side_effect=[ConstantPotential(), TriggerPotential()]):
            report_path = explore(initial, settings, {"ensemble_type": "nve", "timestep_fs": 0.1}, 5)
        report = json.loads(report_path.read_text())
        status = json.loads((report_path.parent / "exploration.json").read_text())
        self.assertEqual(status["completed_steps"], 2)
        self.assertEqual(status["termination_reason"], "high_uncertainty")
        self.assertEqual([frame["step"] for frame in report["frames"]], [0, 2])
        self.assertEqual(report["frames"][-1]["classification"], "high_uncertainty")


if __name__ == "__main__":
    unittest.main()
