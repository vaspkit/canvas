"""Fit a constant energy shift to a single-element MACE checkpoint."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from canvas.constants import ATOMIC_NUMBER_MAP
from canvas.workflow.artifacts import digest_file

from .engine import _load_model


def calibration_element(train, validation):
    """Return the one physical element shared by both datasets."""
    elements = {symbol for ref in train + validation for symbol in ref.structure.elements}
    if len(elements) != 1 or not elements <= ATOMIC_NUMBER_MAP.keys():
        raise ValueError("Energy calibration requires one element across training and validation")
    return next(iter(elements))


def calibrate_member(record, train, validation, element, options):
    """Fit the per-atom offset on training data and verify the exported model.

    Validation geometries are used only to check that export preserved the
    model's derivatives. Their reference energies do not enter the fit.
    """
    import torch

    source = Path(record["model_path"])
    try:
        scripted = torch.jit.load(str(source), map_location="cpu")
        numbers = scripted.atomic_numbers.tolist()
        atomic_energy = scripted.atomic_energies_fn.atomic_energies
    except (RuntimeError, AttributeError) as error:
        raise ValueError("Energy calibration requires a compatible TorchScript MACE model") from error
    if numbers != [ATOMIC_NUMBER_MAP[element]] or atomic_energy.shape != (1, 1):
        raise ValueError("Energy calibration requires a single-head, single-element checkpoint")

    model = _load_model(source, **options)
    predictions = [model.compute(ref.structure.copy()) for ref in train + validation]
    offsets = [(ref.energy - energy) / ref.structure.num_atoms
               for ref, (energy, _, _) in zip(train, predictions)]
    shift = float(np.mean(offsets))
    if not np.isfinite(shift):
        raise ValueError("Fitted energy offset is nonfinite")
    with torch.no_grad():
        atomic_energy.add_(shift)

    target = source.with_name("energy_calibrated.model")
    tolerance = 1e-5 if options["dtype"] == "float32" else 1e-10
    max_force_delta = 0.0
    trainable = record.get("trainable_model_path")
    with TemporaryDirectory(prefix=".energy-", dir=source.parent) as work:
        staged = Path(work) / target.name
        torch.jit.save(scripted, str(staged))
        exported = _load_model(staged, **options)
        for ref, (energy, forces, stress) in zip(train + validation, predictions):
            shifted, new_forces, new_stress = exported.compute(ref.structure.copy())
            if (not np.isclose((shifted - energy) / ref.structure.num_atoms, shift,
                               rtol=0, atol=tolerance)
                    or forces is None or new_forces is None
                    or not np.allclose(new_forces, forces, rtol=0, atol=tolerance)
                    or (stress is None) != (new_stress is None)
                    or (stress is not None and not np.allclose(new_stress, stress,
                                                               rtol=0, atol=tolerance))):
                raise ValueError("Energy calibration failed model export verification")
            max_force_delta = max(max_force_delta, float(np.max(np.abs(new_forces - forces))))
        if trainable:
            from canvas.potentials.mlip.mace_loader import load_model

            eager = load_model(trainable)
            if (isinstance(eager, torch.jit.ScriptModule)
                    or eager.atomic_numbers.tolist() != numbers
                    or eager.atomic_energies_fn.atomic_energies.shape != atomic_energy.shape):
                raise ValueError("Energy calibration requires a matching trainable MACE model")
            with torch.no_grad():
                eager.atomic_energies_fn.atomic_energies.add_(shift)
            staged_eager = Path(work) / "energy_calibrated_trainable.model"
            torch.save(eager, staged_eager)
            trainable_model = _load_model(staged_eager, **options)
            for ref in train + validation:
                expected = exported.compute(ref.structure.copy())
                actual = trainable_model.compute(ref.structure.copy())
                if any((a is None) != (b is None)
                       or (a is not None and not np.allclose(a, b, atol=tolerance, rtol=0))
                       for a, b in zip(expected, actual)):
                    raise ValueError("Calibrated trainable and deployed model predictions differ")
            eager_target = Path(trainable).with_name(staged_eager.name)
            staged_eager.replace(eager_target)
            record = {**record, "trainable_model_path": str(eager_target),
                      "trainable_sha256": digest_file(eager_target)}
        staged.replace(target)

    return {**record, "model_path": str(target), "sha256": digest_file(target),
            "energy_calibration": {"element": element, "shift_ev_per_atom": shift,
                                   "source_model_path": str(source),
                                   "source_sha256": record["sha256"],
                                   "max_force_delta_ev_per_angstrom": max_force_delta}}
