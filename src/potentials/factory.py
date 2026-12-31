"""Build the same evaluator for single tasks and workflow nodes."""

from pathlib import Path

from canvas.potentials.empirical.lennard_jones import LennardJonesPotential
from canvas.potentials.mlip.mace import MACEPotential
from canvas.potentials.mlip.ml import INFERENCE_TYPES, from_parameters


def build_potential(params, filepath=None):
    """Apply precision to the base potential before adding any correction."""
    pot_type = str(params.get("potential_type", "lj")).lower()
    if pot_type == "mace_field":
        from canvas.potentials import get_potential

        pot = get_potential(
            pot_type, model_path=params.get("potential_file"),
            device=params.get("compute_device", "cpu"),
            tensor_dtype=params.get("tensor_dtype", "auto"),
            dataset_type=params.get("dataset_type"),
            electric_field=params.get("electric_field", [0., 0., 0.]),
        )
        if params.get("zbl_outer") or params.get("zbl_inner"):
            raise ValueError("MACE-Field does not support a ZBL overlay")
        return pot
    if "electric_field" in params:
        from canvas.potentials.mlip.mace_field import field_vector

        if field_vector(params["electric_field"]).any():
            raise ValueError("electric_field requires potential_type=mace_field")
    if pot_type == "gpw":
        from canvas.potentials.dft.gpw import GPWPotential

        return GPWPotential(**params)
    if pot_type == "vasp":
        from canvas.potentials.dft.vasp import VASPPotential

        return VASPPotential(**params)
    if pot_type in ("lj", "eam") and params.get("compute_device", "cpu") != "cpu":
        raise ValueError("Native LJ and EAM require compute_device=cpu")
    elif pot_type == "lj":
        pot = LennardJonesPotential(
            epsilon=float(params.get("lj_epsilon", 0.01032)),
            sigma=float(params.get("lj_sigma", 3.405)),
            cutoff=float(params.get("lj_cutoff", 5.50)),
        )
    elif pot_type in ("sw", "tersoff", "meam"):
        from canvas.potentials import get_potential
        from canvas.potentials.empirical.meam import meam_options

        if params.get("compute_device", "cpu") != "cpu":
            raise ValueError(f"{pot_type} requires compute_device=cpu")
        pot = get_potential(
            pot_type, model_path=params.get("potential_file"), **meam_options(params)
        )
    elif pot_type == "eam":
        from canvas.potentials.empirical.eam import EAMPotential

        pot = EAMPotential(params.get("potential_file"), pair_style=params.get("pair_style"))
    elif pot_type in INFERENCE_TYPES:
        pot = from_parameters(params)
    elif pot_type == "mace":
        model_file = params.get("potential_file", params.get("potential_path", "mace_model.model"))
        if filepath and Path(filepath).suffix.lower() == ".json" and model_file == "mace_model.model":
            model_file = str(Path(filepath).resolve().parent / model_file)
        # An explicitly selected file-based potential must initialize or fail,
        # including training and generative workflows. Never continue with None.
        pot = MACEPotential(
            model_path=model_file,
            device=str(params.get("compute_device", "cpu")),
            dtype=str(params.get("tensor_dtype", "float64")),
            dataset_type=params.get("dataset_type", None),
        )
    else:
        from canvas.potentials import (
            _BUILTIN_LOADERS, _POTENTIAL_REGISTRY, get_potential,
        )

        if pot_type not in _POTENTIAL_REGISTRY or pot_type in _BUILTIN_LOADERS:
            raise ValueError(f"Unsupported potential type: '{pot_type}'")
        # External constructors with arguments use the explicit Python API.
        if params.get("potential_file"):
            raise ValueError("Use get_potential with explicit plugin model arguments")
        pot = get_potential(pot_type)

    if pot_type in ("lj", "eam", "sw", "tersoff", "meam") and pot is not None:
        from canvas.potentials.precision import configure_precision

        configure_precision(pot, params.get("tensor_dtype", "auto"))
    if params.get("zbl_outer") or params.get("zbl_inner"):
        from canvas.potentials.empirical.zbl import ZBLPotential

        if pot is None:
            raise ValueError("ZBL requires an explicit residual potential")
        pot = ZBLPotential(pot, params.get("zbl_inner", 0), params.get("zbl_outer", 0))

    return pot
