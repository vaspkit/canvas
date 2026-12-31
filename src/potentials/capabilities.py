"""Preflight checks for native potentials without evaluating a configuration."""

from pathlib import Path
import warnings

import numpy as np

from canvas.settings import __version__


def _members(model):
    """Unwrap native aggregate models without importing optional providers."""
    from .ensemble import EnsemblePotential
    from .zbl import ZBLPotential

    if isinstance(model, EnsemblePotential):
        for member in model.members:
            yield from _members(member)
    elif isinstance(model, ZBLPotential):
        yield from _members(model.base)
    else:
        yield model


def model_precisions(model):
    """List backend precision declarations without casting any model weights."""
    from .eam import EAMPotential
    from .lennard_jones import LennardJonesPotential
    from .manybody import ManyBodyPotential
    from .meam import MEAMPotential

    classical = (EAMPotential, LennardJonesPotential, ManyBodyPotential, MEAMPotential)
    values = set()
    for member in _members(model):
        default = "float64" if isinstance(member, classical) else "unknown"
        dtype = getattr(member, "dtype", default)
        values.add(str(dtype).split(".")[-1])
    return sorted(values)


def check_applicability(model, task):
    """Warn about independent prediction heads without changing solver choices."""
    direct = sorted(
        {
            str(getattr(m, "kind", type(m).__name__))
            for m in _members(model)
            if getattr(m, "force_source", None) == "direct"
        }
    )
    if not direct:
        return None
    if task in ("phonon", "qha", "anharmonic", "sscha"):
        risk = "Force constants may disagree with the energy Hessian."
    elif task in ("soec", "toec", "tensile"):
        risk = "Stress and energy derivatives may give different elastic responses."
    elif task == "md":
        risk = "NVE energy conservation and stress-driven cell dynamics need checks."
    elif task in ("neb", "relax", "gsfe"):
        risk = "Zero force may disagree with a stationary point of the energy."
    else:
        risk = "Check energy derivatives before interpreting forces or stress."
    message = (
        f"{task}: {', '.join(direct)} uses direct prediction heads. "
        f"{risk} Run validation with check_forces and, for periodic cells, "
        "check_stress. Prefer a gradient-based model if discrepancies persist."
    )
    warnings.warn(message, RuntimeWarning, stacklevel=2)
    return message


def check_potential(potential, struct, *, forces=False, stress=False, heat=False):
    """Check a loaded backend and return declared capabilities in CANVAS units.

    Third-party evaluators may declare implemented_properties. Heat
    transport requires an explicit per-atom energy and virial implementation.
    """
    from .eam import EAMPotential
    from .meam import MEAMPotential
    from .manybody import ManyBodyPotential
    from .lennard_jones import LennardJonesPotential
    from .mace import MACEPotential
    from .hyff import HyFFPotential
    from .ml import MLCalculatorPotential

    mace_type = MACEPotential if isinstance(MACEPotential, type) else None

    from .ensemble import EnsemblePotential
    from .zbl import ZBLPotential

    if isinstance(potential, (ZBLPotential, EnsemblePotential)):
        if heat:
            raise ValueError("Composite potentials do not expose atomic heat currents")
        members = (potential.base,) if isinstance(potential, ZBLPotential) else potential.members
        details = [
            check_potential(m, struct, forces=forces, stress=stress) for m in members
        ]
        info = {"backend": type(potential).__name__, "members": details}
        if all(d and "properties" in d for d in details):
            shared = set.intersection(*(set(d["properties"]) for d in details))
            shared &= {"energy", "forces", "stress", "virial"}
            info.update(
                properties=sorted(shared),
                units={key: details[0]["units"][key] for key in sorted(shared)},
                batch_mode="ordered",
                contains_direct_heads=any(
                    getattr(m, "force_source", None) == "direct"
                    for m in _members(potential)
                ),
                periodic_axes=list(map(bool, struct.pbc)),
                stress_volume_a3=float(struct.volume) if "stress" in shared else None,
            )
        if isinstance(potential, ZBLPotential):
            info.update(inner_a=potential.inner, outer_a=potential.outer)
        return info
    artifacts = {}
    supported = None
    head = None
    device = "cpu"
    properties = {"energy", "forces", "stress"}
    if isinstance(potential, EAMPotential):
        supported = set(potential.elements)
        for role, identity in potential._model_identities.items():
            artifacts[role] = identity
            path = Path(identity["path"])
            if potential._model_file_digest(path) != identity["sha256"]:
                raise ValueError(f"EAM table changed after loading. Reload {path}")
    elif isinstance(potential, MEAMPotential):
        identity = potential._checkpoint_model_file()
        for key, digest in (("path", "sha256"), ("library_file", "library_sha256")):
            if potential._model_file_digest(Path(identity[key])) != identity[digest]:
                raise ValueError("MEAM files changed after loading. Reload the model.")
        potential.validate_elements(struct.elements)
        supported = set(potential.elements)
    elif isinstance(potential, ManyBodyPotential):
        identity = potential._checkpoint_model_file()
        if potential._model_file_digest(Path(identity["path"])) != identity["sha256"]:
            raise ValueError("Potential file changed after loading. Reload the model.")
        potential.validate_elements(struct.elements)
        supported = set(potential.elements)
        properties.update(("atomic_energy", "atomic_virial"))
    elif isinstance(potential, MLCalculatorPotential):
        identity = potential._checkpoint_model_file()
        if potential._model_file_digest(Path(identity["path"])) != identity["sha256"]:
            raise ValueError("ML checkpoint changed after loading. Reload the model.")
        artifacts["model"] = identity
        potential.validate_structure(struct)
        supported = potential.elements
        device = potential.device
        head = potential.dataset_type
        properties.intersection_update(potential.implemented_properties)
    elif isinstance(potential, HyFFPotential):
        identity = potential._checkpoint_model_file()
        if potential._model_file_digest(Path(identity["path"])) != identity["sha256"]:
            raise ValueError("HyFF checkpoint changed after loading. Reload the model.")
        artifacts["model"] = identity
        device = potential.device
        declared = getattr(potential, "implemented_properties", None)
        if declared is not None:
            properties.intersection_update(declared)
    elif mace_type is not None and isinstance(potential, mace_type):
        identity = potential._checkpoint_model_file()
        if potential._model_file_digest(Path(identity["path"])) != identity["sha256"]:
            raise ValueError("MACE checkpoint changed after loading. Reload the model.")
        calc = potential._calculator
        head = getattr(calc, "head", None)
        device = str(getattr(calc, "device", potential.device))
        if device.split(":")[0] != potential.device.split(":")[0] or (
            ":" in potential.device and device != potential.device
        ):
            raise ValueError(f"MACE requested {potential.device}, loaded on {device}")
        declared = getattr(calc, "implemented_properties", None)
        if declared is not None:
            properties.intersection_update(declared)
        numbers = getattr(getattr(calc, "z_table", None), "zs", None)
        if numbers is not None:
            supported = {e for e, z in struct.ELEMENT_TO_Z.items() if z in numbers}
        for key in ("energy_units_to_eV", "length_units_to_A"):
            scale = float(getattr(calc, key, 1.0))
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid MACE unit conversion {key}")
    elif not isinstance(potential, LennardJonesPotential):
        if heat:
            raise ValueError("Heat current requires native LJ or EAM")
        declared = getattr(potential, "implemented_properties", None)
        if declared is not None:
            for required, name in (
                (True, "energy"), (forces, "forces"), (stress, "stress")
            ):
                if required and name not in declared:
                    raise ValueError(f"{type(potential).__name__} cannot provide {name}")
        return None

    if isinstance(potential, (ManyBodyPotential, MEAMPotential)) or (
        mace_type is not None and isinstance(potential, mace_type)
    ):
        artifacts["model"] = identity
    if isinstance(potential, MEAMPotential):
        artifacts["library"] = {
            "path": identity["library_file"],
            "sha256": identity["library_sha256"],
        }

    elements = set(struct.elements)
    if "Vac" in elements:
        raise ValueError("Pass physical atoms without Vac to the potential")
    if supported is not None and elements - supported:
        missing = ", ".join(sorted(elements - supported))
        raise ValueError(f"{type(potential).__name__} missing elements: {missing}")
    if any(struct.pbc):
        if not np.isfinite(struct.volume) or struct.volume <= 0:
            raise ValueError("Periodic calculations require a positive cell volume")
    else:
        properties.discard("stress")
    if isinstance(potential, (LennardJonesPotential, EAMPotential)):
        properties.update(("atomic_energy", "atomic_virial"))
        if all(struct.pbc) and len(elements) == 1 and struct.num_atoms > 1:
            properties.add("heat_current")
    if heat and "heat_current" not in properties:
        raise ValueError(
            "Heat current requires native LJ or EAM and a single-element "
            "3D periodic cell with at least two atoms. Disable "
            "calculate_thermal_conductivity otherwise."
        )
    for required, name in ((True, "energy"), (forces, "forces"), (stress, "stress")):
        if required and name not in properties:
            raise ValueError(f"{type(potential).__name__} cannot provide {name}")
    if "stress" in properties:
        properties.add("virial")
    units = dict(
        virial="eV",
        energy="eV",
        forces="eV/Å",
        stress="eV/Å³",
        atomic_virial="eV",
        atomic_energy="eV",
        heat_current="eV Å/ps",
    )
    cutoff = getattr(potential, "cutoff", None)
    if mace_type is not None and isinstance(potential, mace_type):
        cutoff = getattr(calc, "r_max", None)
    settings = {}
    if isinstance(potential, MLCalculatorPotential):
        settings.update(
            potential_type=potential.kind,
            package_version=potential.package_version,
            force_source=potential.force_source,
        )
    if isinstance(potential, HyFFPotential):
        settings.update(
            potential_type="hyff",
            package_version=potential.package_version,
        )
    if isinstance(potential, MEAMPotential):
        settings["meam_elements"] = list(potential.config["meam_elements"])
    elif isinstance(potential, EAMPotential):
        settings["pair_style"] = potential.pair_style
    elif isinstance(potential, LennardJonesPotential):
        settings.update(epsilon_ev=potential.epsilon, sigma_a=potential.sigma)
    return dict(
        canvas_version=__version__,
        batch_mode="native" if getattr(potential, "native_batch", False) else "ordered",
        periodic_axes=list(map(bool, struct.pbc)),
        stress_volume_a3=float(struct.volume) if "stress" in properties else None,
        precision=str(getattr(potential, "dtype", "float64")),
        cutoff_a=float(cutoff) if cutoff is not None else None,
        supported_elements=sorted(supported) if supported is not None else None,
        settings=settings,
        files={
            role: dict(name=Path(item["path"]).name, sha256=item["sha256"])
            for role, item in artifacts.items()
        },
        backend=type(potential).__name__,
        device=device,
        head=head,
        elements=sorted(elements),
        properties=sorted(properties),
        units={key: units[key] for key in sorted(properties)},
        validity_range="unknown",
    )


def atomic_terms(size, i, j, energy, displacement, force, weight=1.0):
    """Split each pair's energy and configurational virial equally, in eV.

    The displacement points from j to i and force acts on i. Simultaneous
    reversal leaves the outer product unchanged, including for image pairs.
    """
    energies = np.zeros(size, dtype=energy.dtype)
    virials = np.zeros((size, 3, 3), dtype=force.dtype)
    half = 0.5 * weight
    pair_virial = half * displacement[:, :, None] * force[:, None, :]
    for ids in (i, j):
        np.add.at(energies, ids, half * energy)
        np.add.at(virials, ids, pair_virial)
    return energies, virials
