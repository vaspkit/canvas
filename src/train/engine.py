"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.train.engine
Author: CANVAS Core Development Team

File Capabilities & Architecture Overview:
==========================================
Master computation engine orchestrating machine-learning potential training
and fine-tuning. Native ExtXYZ reading needs no ASE or pymatgen. Optional
providers may import either library when loading a checkpoint.

Key Algorithmic Features:
1. Native Streaming ExtXYZ Dataset Splitter:
   Partitions single Extended XYZ datasets into isolated training and validation
   subsets with deterministic shuffling and pseudo-random seed controls.
2. Checkpoint Continuation & Partition Reuse:
   Supports seamless restart from existing training checkpoints (--restart_latest),
   reusing pre-partitioned ExtXYZ subsets to prevent data leakage.
3. Native MACE energy, force and stress training.
4. Auto-Evaluation & Benchmark Parity Tables:
   Evaluates trained neural network checkpoints directly on held-out validation
   configurations, generating multi-panel parity benchmarks, summary metrics,
   and stdout telemetry reports.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from canvas.core.structure import Structure
from canvas.io.checkpoint import (
    atomic_dump_json,
    calculation_identity,
    load_checkpoint,
    validate_checkpoint_identity,
)
from canvas.train.plotter import (
    plot_train_loss,
    plot_train_parity,
    plot_train_diagnostics,
)
from canvas.train.result import TrainResult
from canvas.train.schema import resolve_train_params


class TrainEngine:
    """
    Master computation engine coordinating ML potential training and transfer learning.
    """

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Initializes the TrainEngine instance.

        Parameters
        ----------
        params : Optional[Dict[str, Any]], optional
            Engine configuration dictionary matching schema standards, by default None.
        **kwargs : Any
            Dynamic configuration overrides.
        """
        raw_params = dict(params or {})
        raw_params.update(kwargs)
        self.params: Dict[str, Any] = resolve_train_params(raw_params)
        from canvas.io.plot_runtime import automatic_plot

        self._auto_plot = automatic_plot(raw_params)
        self._raw_training = raw_params

        self.potential_type: str = self.params["potential_type"]
        self.raw_train_file: Path = self.params["train_file"]
        self.train_file: Path = self.raw_train_file
        self.valid_file: Optional[Path] = self.params.get("valid_file")
        self.auto_split: bool = self.params["auto_split"]
        self.valid_fraction: float = self.params["valid_fraction"]
        self.shuffle: bool = self.params["shuffle"]
        self.random_seed: int = self.params["random_seed"]
        self.restart_latest: bool = self.params["restart_latest"]

        self.is_finetune: bool = self.params["is_finetune"]
        self.potential_path: Optional[Path] = self.params.get("potential_path")
        self.output_dir: Path = self.params["output_dir"]
        self.output_prefix: str = self.params["output_prefix"]

        self.output_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # Native ExtXYZ Dataset Utilities (Zero ASE / Zero Pymatgen)
    # =========================================================================
    @staticmethod
    def _split_extxyz_stream(
        source_file: Path,
        train_out: Path,
        valid_out: Path,
        valid_fraction: float = 0.1,
        shuffle: bool = True,
        seed: int = 42,
    ) -> Tuple[int, int]:
        """
        Splits an Extended XYZ file into train and validation files using a lightweight
        streaming block parser without loading the entire trajectory into memory.

        Parameters
        ----------
        source_file : Path
            Source dataset path (.extxyz).
        train_out : Path
            Destination path for the training subset.
        valid_out : Path
            Destination path for the validation subset.
        valid_fraction : float, optional
            Ratio of frames reserved for validation (0.0 < f < 1.0), by default 0.1.
        shuffle : bool, optional
            Whether to randomly shuffle frames before splitting, by default True.
        seed : int, optional
            Random state seed for reproducibility, by default 42.

        Returns
        -------
        Tuple[int, int]
            Tuple containing (num_train_frames, num_valid_frames).
        """
        from canvas.io.config_paths import check_output_path
        from canvas.train.dataset import FrameIndex

        check_output_path(train_out, [source_file, valid_out])
        check_output_path(valid_out, [source_file])
        frames = FrameIndex(source_file)
        total_frames = len(frames)
        if total_frames < 2:
            raise ValueError(
                f"[TrainEngine] Dataset '{source_file}' has only {total_frames} frame(s). "
                f"Cannot split into training and validation sets."
            )

        indices = np.arange(total_frames)
        if shuffle:
            rng = np.random.RandomState(seed)
            rng.shuffle(indices)

        num_valid = max(1, int(round(total_frames * valid_fraction)))
        if num_valid >= total_frames:
            num_valid = total_frames - 1

        num_train = total_frames - num_valid

        valid_indices = set(indices[:num_valid])
        train_indices = set(indices[num_valid:])

        with open(train_out, "w", encoding="utf-8") as f_train:
            for idx in range(total_frames):
                if idx in train_indices:
                    f_train.write(frames.block(idx).decode())

        with open(valid_out, "w", encoding="utf-8") as f_valid:
            for idx in range(total_frames):
                if idx in valid_indices:
                    f_valid.write(frames.block(idx).decode())

        return num_train, num_valid

    @staticmethod
    def inspect_extxyz(filepath: Union[str, Path]) -> Dict[str, Any]:
        """
        Scans Extended XYZ dataset to auto-detect frame count, elements,
        and specific property key names (energy, forces, virials/stress).
        """
        from canvas.io.extxyz import read_frames

        frame_count, elements = 0, set()
        labels = {"energy": set(), "forces": set(), "stress": set()}
        for frame in read_frames(filepath):
            frame_count += 1
            elements.update(frame["elements"])
            for name, container, candidates in (
                ("energy", frame["info"], ("REF_energy", "energy", "Energy")),
                ("forces", frame["properties"], ("REF_forces", "forces", "force")),
                (
                    "stress",
                    frame["info"],
                    ("REF_stress", "stress", "virial", "virials"),
                ),
            ):
                selected = next((key for key in candidates if key in container), None)
                if selected:
                    labels[name].add(selected)
        if any(len(values) > 1 for values in labels.values()):
            raise ValueError("Normalize inconsistent ExtXYZ label keys before training")
        return {
            "num_frames": frame_count,
            "elements": sorted(elements),
            "has_energy": bool(labels["energy"]),
            "has_forces": bool(labels["forces"]),
            "has_stress": bool(labels["stress"]),
            "energy_key": next(iter(labels["energy"]), "energy"),
            "forces_key": next(iter(labels["forces"]), "forces"),
            "virials_key": next(iter(labels["stress"]), "virial"),
        }

    # =========================================================================
    # Master Workflow Dispatcher
    # =========================================================================
    def run(self) -> TrainResult:
        """
        Executes ML potential training or fine-tuning, processes output artifacts,
        and returns the immutable TrainResult container.
        """
        sys.stdout.write(
            f"\n>>> [TrainEngine] INITIALIZING "
            f"{'TRANSFER LEARNING (FINE-TUNING)' if self.is_finetune else 'TRAINING FROM SCRATCH'}\n"
            f"    Backend Potential Type: {self.potential_type.upper()}\n"
            f"    Source Dataset File   : {self.raw_train_file}\n"
            f"    Output Directory      : {self.output_dir}\n"
        )
        if self.restart_latest:
            sys.stdout.write("    Execution Mode        : CHECKPOINT RESUME (--restart_latest)\n")
        if self.is_finetune:
            sys.stdout.write(f"    Foundation Model Path : {self.potential_path}\n")
        sys.stdout.flush()

        # Step 1: Automatic Train / Validation Split Execution
        from canvas.train.dataset import audit, split

        if self.params["split_method"] != "legacy":
            split(self)
        elif self.auto_split and (self.valid_file is None or str(self.valid_file).strip().lower() in ("none", "null", "")):
            p = f"{self.output_prefix}_" if self.output_prefix else ""
            split_train_path = self.output_dir / f"{p}dataset_train.extxyz"
            split_valid_path = self.output_dir / f"{p}dataset_valid.extxyz"
            manifest_path = self.output_dir / f"{p}dataset_partition.json"
            partition_inputs = {
                "source": self.raw_train_file,
                "valid_fraction": self.valid_fraction,
                "shuffle": self.shuffle,
                "seed": self.random_seed,
            }
            identity = calculation_identity([], None, partition_inputs, "train_split")

            # Reuse existing partitioned dataset during restart runs
            if self.restart_latest and split_train_path.is_file() and split_valid_path.is_file():
                manifest = load_checkpoint(manifest_path)
                validate_checkpoint_identity(manifest or {}, identity)
                subsets = calculation_identity(
                    [],
                    None,
                    {
                        "train": split_train_path,
                        "valid": split_valid_path,
                    },
                    "train_split_files",
                )
                if manifest.get("subset_identity") != subsets:
                    raise ValueError(
                        "Training partition files changed since the saved split"
                    )
                sys.stdout.write(
                    f">>> [TrainEngine] Restart mode active: Reusing existing partitioned datasets:\n"
                    f"    -> Training subset   : '{split_train_path.name}'\n"
                    f"    -> Validation subset : '{split_valid_path.name}'\n\n"
                )
                sys.stdout.flush()
                self.train_file = split_train_path
                self.valid_file = split_valid_path
            else:
                sys.stdout.write(
                    f">>> [TrainEngine] Auto-splitting dataset (valid_fraction = {self.valid_fraction:.1%}, "
                    f"shuffle = {self.shuffle}, seed = {self.random_seed})...\n"
                )
                sys.stdout.flush()

                n_train, n_valid = self._split_extxyz_stream(
                    source_file=self.raw_train_file,
                    train_out=split_train_path,
                    valid_out=split_valid_path,
                    valid_fraction=self.valid_fraction,
                    shuffle=self.shuffle,
                    seed=self.random_seed,
                )
                subsets = calculation_identity(
                    [],
                    None,
                    {
                        "train": split_train_path,
                        "valid": split_valid_path,
                    },
                    "train_split_files",
                )
                atomic_dump_json(
                    {
                        "calculation_identity": identity,
                        "subset_identity": subsets,
                    },
                    manifest_path,
                )

                self.train_file = split_train_path
                self.valid_file = split_valid_path

                sys.stdout.write(
                    f">>> [TrainEngine] Dataset successfully partitioned:\n"
                    f"    -> Training subset   : {n_train} frames ('{self.train_file.name}')\n"
                    f"    -> Validation subset : {n_valid} frames ('{self.valid_file.name}')\n\n"
                )
                sys.stdout.flush()

        if self.params.get("test_file") and self.potential_type != "nep":
            self.params["check_duplicates"] = True
        if self.params.get("check_leakage"):
            from .holdout import leakage_report

            paths = dict(train=self.train_file, valid=self.valid_file,
                         test=self.params.get("test_file"),
                         pt_train=self.params.get("pt_train_file"),
                         pt_valid=self.params.get("pt_valid_file"))
            for head, files in self.params.get("additional_heads", {}).items():
                for part in ("train_file", "valid_file"):
                    paths[f"{head}.{part}"] = files[part]
            report = leakage_report(paths)
            target = self.output_dir / f"{self.output_prefix or 'canvas'}_leakage.json"
            atomic_dump_json(report, target)
            if report["conflicts"] or report["inconclusive"]:
                raise ValueError(f"Cross-split conflicts or unresolved matches. Check {target}")
        # The field backend checks response labels instead of energy/force labels.
        if self.potential_type != "mace_field" and (
            any(self.params[k] for k in (
                "check_dataset", "check_duplicates", "min_distance", "max_force",
                "config_weights",
            )) or self.params["split_method"] != "legacy"
        ):
            audit(self)

        if self.params["ensemble_size"] > 1:
            return self._train_ensemble()

        # Verify final training set integrity
        dataset_info = self.inspect_extxyz(self.train_file)
        sys.stdout.write(
            f">>> [TrainEngine] Training Set Verification: {dataset_info['num_frames']} configurations, "
            f"Elements: {dataset_info['elements']}\n\n"
        )
        sys.stdout.flush()

        from functools import partial

        from canvas.potentials.mlip.ml import ML_TYPES
        from canvas.train.finetune import fine_tune

        dispatch_table = dict.fromkeys(ML_TYPES, partial(fine_tune, self))
        dispatch_table["mace"] = self._train_mace_backend
        if self.potential_type == "mace_field":
            from canvas.train.mace_field import train

            dispatch_table["mace_field"] = partial(train, self)
        executor = dispatch_table.get(self.potential_type)
        if executor is None:
            raise NotImplementedError(
                f"[TrainEngine] Potential type '{self.potential_type}' is not supported. "
                f"Currently available training backends: {list(dispatch_table.keys())}"
            )

        start_time = time.time()
        result = executor()
        total_time = time.time() - start_time

        metadata = dict(result.metadata)
        if self.potential_type not in ("nep", "mace_field") and self.params.get("test_file"):
            from canvas.potentials import get_potential
            from canvas.validation.accuracy import evaluate

            options = dict(device=self.params["compute_device"],
                           dataset_type=self.params.get("dataset_type"))
            options["tensor_dtype"] = self.params["tensor_dtype"]
            deployed = get_potential(self.potential_type,
                                     model_path=result.deployed_model_path, **options)
            test_dir = self.output_dir / f"{self.output_prefix or 'canvas'}_test"
            test_dir.mkdir(exist_ok=True)
            settings = dict(self.params, reference_file=self.params["test_file"],
                            element_metrics=True, group_metrics=True)
            metadata["test_metrics"] = evaluate(deployed, settings, test_dir)
        metadata["total_time_seconds"] = total_time
        metadata["train_frames"] = dataset_info["num_frames"]
        metadata["valid_frames"] = self.inspect_extxyz(self.valid_file)["num_frames"] if self.valid_file else 0

        final_result = TrainResult(
            epochs=result.epochs,
            train_loss=result.train_loss,
            valid_loss=result.valid_loss,
            loss_components=result.loss_components,
            parity_data=result.parity_data,
            metrics=result.metrics,
            deployed_model_path=result.deployed_model_path,
            is_finetune=result.is_finetune,
            base_model_path=result.base_model_path,
            total_time=total_time,
            metadata=metadata,
        )

        # ---------------------------------------------------------------------
        # Output Serialization & Artifact Rendering (.dat, .txt, .pdf)
        # ---------------------------------------------------------------------
        p = f"{self.output_prefix}_" if self.output_prefix else ""
        loss_dat_file = self.output_dir / f"{p}train_loss.dat"
        loss_pdf_file = self.output_dir / f"{p}train_loss.pdf"
        summary_txt_file = self.output_dir / f"{p}train_summary.txt"
        parity_prefix = self.output_dir / f"{p}train"
        parity_pdf_file = self.output_dir / f"{p}train_parity.pdf"
        diag_pdf_file = self.output_dir / f"{p}train_diagnostics.pdf"

        # 1. Save data tables to disk
        final_result.save_loss_dat(loss_dat_file)
        final_result.save_parity_dat(parity_prefix)
        final_result.save_summary_txt(summary_txt_file)

        # 2. Print Benchmark Report to standard output
        if summary_txt_file.is_file():
            summary_content = summary_txt_file.read_text(encoding="utf-8")
            sys.stdout.write("\n" + summary_content + "\n")
            sys.stdout.flush()

        # 3. Render vector figures via plotter
        if self._auto_plot:
            plot_train_loss(final_result, loss_pdf_file)
            if self.potential_type != "mace_field":
                plot_train_parity(final_result, parity_pdf_file)
                plot_train_diagnostics(final_result, diag_pdf_file)

        sys.stdout.write(
            f"\n>>> [TrainEngine] Workflow finished successfully in {total_time:.2f} s.\n"
            f">>> [TrainEngine] Ready-to-use model deployed at:\n    '{final_result.deployed_model_path}'\n\n"
        )
        sys.stdout.flush()

        return final_result

    # =========================================================================
    # Independent training runs
    # =========================================================================
    def _train_ensemble(self):
        """Fit distinct seeds on one fixed split and retain the first result API."""
        import json
        from dataclasses import replace

        from canvas.train.dataset import file_hash

        members = []
        for index in range(self.params["ensemble_size"]):
            seed = self.random_seed + index
            settings = dict(self._raw_training)
            for key in ("input_structure", "structure", "seed", "split_ratio"):
                settings.pop(key, None)
            settings.update(
                train_file=self.train_file, valid_file=self.valid_file,
                test_file=self.params.get("test_file"), auto_split=False,
                split_method="legacy", test_fraction=0., ensemble_size=1,
                random_seed=seed, output_dir=self.output_dir / f"seed_{seed}",
            )
            result = TrainEngine(settings).run()
            if not index:
                first = result
            path = result.deployed_model_path
            members.append(
                dict(seed=seed, model_path=str(path), sha256=file_hash(path).hex())
            )
        if len({m["sha256"] for m in members}) != len(members):
            raise ValueError("Duplicate committee models. Check seeds and training.")
        manifest = self.output_dir / f"{self.output_prefix or 'canvas'}_ensemble.json"
        manifest.write_text(json.dumps(members, indent=2))
        return replace(first, metadata=dict(first.metadata, ensemble=members))

    # MACE backend
    def _train_mace_backend(self) -> TrainResult:
        """Optimize a local MACE network using native structure graphs."""
        from canvas.train.mace import train

        return train(self)

    def _evaluate_model_accuracy(
        self, model_path: Path
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        """
        Loads the trained model checkpoint using its original architecture, computes forward
        evaluations over the validation dataset, and constructs parity arrays.
        """
        from canvas.potentials import get_potential

        target_file = self.valid_file if self.valid_file else self.train_file
        options = {}
        options["tensor_dtype"] = self.params["tensor_dtype"]
        eval_pot = get_potential(
            self.potential_type, model_path=str(model_path),
            device=self.params["compute_device"],
            dataset_type=self.params.get("dataset_type"),
            **options,
        )
        structures, ref_energies, ref_forces, ref_stresses = self._load_frames_native(
            target_file, max_frames=500 if self.potential_type == "mace" else float("inf")
        )
        if not structures:
            raise ValueError("No validation configurations were recovered")
        compute_stress = bool(self.params.get("compute_stress", False))
        predictions = []
        for index, structure in enumerate(structures):
            energy_key, force_key = self.params.get("energy_key"), self.params.get(
                "forces_key"
            )
            if energy_key:
                ref_energies[index] = float(structure.info.get(energy_key, np.nan))
            if force_key:
                ref_forces[index] = np.asarray(
                    structure.site_properties.get(
                        force_key, np.full((structure.num_atoms, 3), np.nan)
                    )
                )
            predictions.append(
                eval_pot.compute(structure, compute_stress=compute_stress)
            )
        reference_e = np.array(
            [e / s.num_atoms for e, s in zip(ref_energies, structures)]
        )
        predicted_e = np.array(
            [item[0] / s.num_atoms for item, s in zip(predictions, structures)]
        )
        reference_f = np.concatenate(ref_forces)
        predicted_f = np.concatenate([item[1] for item in predictions])
        reference_s = np.asarray(ref_stresses) * 160.21766208
        predicted_s = (
            np.asarray(
                [
                    item[2] if item[2] is not None else np.full((3, 3), np.nan)
                    for item in predictions
                ]
            )
            * 160.21766208
        )
        parity, metrics = {}, {}
        for name, reference, prediction, factor in (
            ("energy", reference_e, predicted_e, 1000.0),
            ("force", reference_f, predicted_f, 1.0),
            ("stress", reference_s, predicted_s, 1.0),
        ):
            present = np.isfinite(reference)
            if name == "stress" and not compute_stress:
                present[:] = False
            if np.any(present & ~np.isfinite(prediction)):
                raise ValueError(f"Nonfinite {name} predictions for labeled data")
            if np.any(present):
                ref, pred = reference[present], prediction[present]
                parity[name + "_ref"], parity[name + "_pred"] = ref, pred
                difference = (pred - ref) * factor
                metrics[name + "_mae"] = float(np.mean(np.abs(difference)))
                metrics[name + "_rmse"] = float(np.sqrt(np.mean(difference**2)))
            else:
                metrics[name + "_mae"] = metrics[name + "_rmse"] = float("nan")
            metrics[name + "_observations"] = int(np.count_nonzero(present))
        if not parity:
            raise ValueError("Validation set contains no usable reference labels")
        return parity, metrics

    @staticmethod
    def _load_frames_native(
        filepath: Union[str, Path], max_frames: int = 500
    ) -> Tuple[List[Structure], List[float], List[np.ndarray], List[np.ndarray]]:
        """
        Robust native ExtXYZ frame loader handling periodic bulks, isolated
        molecules (no Lattice), flexible quotation, and various property keys.
        """
        from canvas.io.extxyz import read_frames
        from canvas.train.dataset import unpack

        structures, energies, forces, stresses = [], [], [], []
        for frame in read_frames(filepath):
            if len(structures) >= max_frames:
                break
            structure, energy, force, stress = unpack(frame)
            structures.append(structure)
            energies.append(energy)
            forces.append(force)
            stresses.append(stress)
        return structures, energies, forces, stresses

__all__ = ["TrainEngine"]
