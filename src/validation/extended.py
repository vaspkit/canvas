"""Propagate fixed-geometry property calculations and matched member archives."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from canvas.active_learning.target_stencils import _additional
from canvas.constants import EV_PER_ANG2_TO_MJ_PER_M2, EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.io.json_files import digest_file
from canvas.potentials.ensemble import EnsemblePotential

from .extended_archive import archived
from .propagation import _match_modes, _spread


_FIELDS = {
    "phase": {"path"},
    "qha": {"strain_range", "num_volumes", "supercell_matrix", "qpoint_mesh",
            "temp_min", "temp_max", "temp_step", "finite_disp", "eos_model",
            "smearing_method", "smearing", "relax_atoms"},
    "toec": {"strain_range", "num_points", "toec_method", "relax_atoms"},
    "surface": {"path"},
    "gsfe": {"mobile", "shifts", "plane"},
    "tensile": {"direction", "strains"},
    "hopping_rate": {"path", "temperature_k", "attempt_frequency"},
    "group_velocity": {"qpoints", "supercell", "finite_disp", "degen_tol"},
}


def run_extended(cell, potential, settings, folder):
    """Compare either a live ensemble or a matched archive, never mix identities."""
    if "bands" in settings and "properties" in settings:
        return _live_bands(cell, potential, settings, folder)
    if "bands" in settings:
        from .intervals import intervals
        return intervals(settings)
    if set(settings) == {"members_file"}:
        return archived(settings["members_file"])
    if "members_file" in settings:
        from .property_contracts import assess_archive

        return assess_archive(settings)
    if set(settings) == {"catalog"} and settings["catalog"] is True:
        from .property_contracts import catalog

        return dict(mode="catalog", properties=catalog())
    properties = settings.get("properties")
    if (set(settings) != {"properties"} or not isinstance(properties, dict)
            or not properties or properties.keys() - _FIELDS.keys()):
        raise ValueError("Supply members_file or a supported live properties mapping")
    if not isinstance(potential, EnsemblePotential):
        raise ValueError("Live propagation requires distinct committee members")
    ids = potential.member_identities
    models = potential.members
    hashes = [(getattr(m, "_loaded_model_file_identity", None) or {}).get("sha256")
              for m in models]
    known = [h for h in hashes if h]
    heads = {getattr(getattr(m, "_calculator", None), "head", None) for m in models}
    fields = {tuple(getattr(m, "electric_field", (0., 0., 0.))) for m in models}
    if (len(set(ids)) != len(ids) or len(set(known)) != len(known)
            or len(heads) != 1 or len(fields) != 1):
        raise ValueError("Use distinct models at a common head and field")
    results = {}
    for kind, cfg in properties.items():
        if (not isinstance(cfg, dict) or cfg.keys() - _FIELDS[kind]
                or "path" in _FIELDS[kind] and "path" not in cfg):
            raise ValueError(f"Invalid {kind} settings")
        if kind in ("qha", "toec"):
            output = _bulk(cell, models, ids, kind, cfg, folder)
        elif kind == "group_velocity":
            with TemporaryDirectory(dir=folder) as temporary:
                output = _velocities(cell, models, ids, cfg, Path(temporary))
        elif kind == "hopping_rate":
            output = _rates(cell, models, ids, cfg)
        else:
            output = _static(cell, models, ids, kind, cfg)
        if "path" in cfg:
            output["source_sha256"] = digest_file(cfg["path"])
        results[kind] = output
    return dict(properties=results, statistic="population_std", member_ids=ids,
                model_sha256=hashes, mode="live")


def _static(cell, models, ids, kind, cfg, *, states=None):
    """Use the same deformation and displacement stencils as label generation."""
    if states is None:
        states = _additional(cell, kind, cfg)
    pbc = np.flatnonzero(cell.pbc)
    if kind == "tensile":
        if not len(pbc):
            raise ValueError("Tension requires at least one periodic axis")
        direction = np.array(cfg["direction"], float)
        direction /= np.linalg.norm(direction)
        dim = len(pbc)
        values = []
        for model in models:
            row = []
            for sample in states:
                # Cauchy stress is tensile-positive in eV/Å³. Remove the
                # nonperiodic measure by V / periodic length, area or volume.
                basis = sample.lattice[pbc]
                extent = np.sqrt(np.linalg.det(basis @ basis.T))
                stress = model.compute(sample.copy(), compute_stress=True)[2]
                if np.shape(stress) != (3, 3):
                    raise ValueError("Missing Cartesian stress")
                sigma = direction @ stress @ direction
                row.append(sigma * sample.volume / extent * EV_PER_ANGSTROM_CUBED_TO_GPA
                           * 0.1 ** (3 - dim))
            values.append(row)
        unit = {1: "nN", 2: "N/m", 3: "GPa"}[dim]
        return dict(_spread(values, ids, unit, {}), direction=direction,
                    engineering_strain=cfg["strains"], clamped=True,
                    sampled_peak=_spread(np.max(values, axis=1), ids, unit, {}))
    if kind == "phase":
        excess = [_phase_excess(cell, m, states) for m in models]
        return dict(_spread(excess, ids, "eV/atom", {}), reference="input",
                    lower_energy_fraction=np.mean(np.asarray(excess) < 0, axis=0))
    composition = Counter(cell.elements)
    for sample in states:
        counts = Counter(sample.elements)
        if any(counts[e] * len(cell) != n * len(sample)
               for e, n in composition.items()):
            raise ValueError("Fixed stoichiometry required for matched excess energies")
    energies = np.array([
        [model.get_energy(s.copy()) for s in [cell, *states]] for model in models
    ])
    if kind == "gsfe":
        axes = cfg.get("plane", pbc[:2].tolist())
        if (not isinstance(axes, list) or len(axes) != 2
                or any(type(i) is not int or i not in pbc for i in axes)
                or len(set(axes)) != 2):
            raise ValueError("Specify two distinct zero-based periodic slip axes")
        shifts = np.asarray(cfg["shifts"])
        if np.any(shifts[:, [i for i in range(3) if i not in axes]]):
            raise ValueError("Slip must be parallel to the selected plane")
        area = np.linalg.norm(np.cross(*cell.lattice[axes]))
        # Signed excess relative to the supplied, unslipped reference.
        values = (energies[:, 1:] - energies[:, :1]) / area * EV_PER_ANG2_TO_MJ_PER_M2
        return dict(_spread(values, ids, "mJ/m^2", {}), area_a2=area, shifts=shifts,
                    reference="input", plane=axes)
    n = np.asarray([len(s) for s in states])
    excess = energies[:, 1:] - energies[:, :1] * n / len(cell)
    if len(pbc) != 3 or any(sum(s.pbc) != 2 for s in states):
        raise ValueError("Use a periodic bulk and slabs with exactly two periodic axes")
    area = np.array([np.linalg.norm(np.cross(*s.lattice[np.flatnonzero(s.pbc)]))
                     for s in states])
    # Average of the two surface energies. Asymmetric slabs cannot determine
    # the energy of either termination individually.
    return dict(_spread(excess / (2 * area) * EV_PER_ANG2_TO_MJ_PER_M2 / 1000,
                        ids, "J/m^2", {}), area_a2=area, faces="pair_average")


def _phase_excess(cell, model, states):
    """Fixed-composition energy differences in eV/atom, relative to cell."""
    composition = Counter(cell.elements)
    for sample in states:
        counts = Counter(sample.elements)
        if any(counts[e] * len(cell) != n * len(sample)
               for e, n in composition.items()):
            raise ValueError("Fixed stoichiometry required for phase energies")
        if not np.array_equal(cell.pbc, sample.pbc):
            raise ValueError("Compare phases at common periodicity")
    energy = model.get_energy(cell.copy())
    sizes = np.array([len(s) for s in states])
    values = np.array([model.get_energy(s.copy()) for s in states])
    return (values - energy * sizes / len(cell)) / sizes


def _rates(cell, models, ids, cfg, *, images=None):
    from canvas.akmc.rates import paired_rates

    t = np.asarray(cfg.get("temperature_k"))
    nu = cfg.get("attempt_frequency")
    if (t.ndim != 1 or not t.size or t.dtype.kind not in "fiu"
            or not np.isfinite(t).all() or np.any(t <= 0)
            or type(nu) not in (float, int) or not 0 < nu < np.inf):
        raise ValueError("Supply positive temperature_k array and attempt_frequency")
    if images is None:
        images = [cell, *_additional(cell, "migration", {"path": cfg["path"]})]
    if len(images) < 3:
        raise ValueError("Supply interior samples and a final frame")
    values = []
    for model in models:
        states = [dict(energy_eV=model.get_energy(s.copy())) for s in images]
        peak = max(states, key=lambda item: item["energy_eV"])
        rates = []
        for temp in t:
            pair = paired_rates(
                states[0], states[-1], peak,
                dict(temperature_k=temp, energy_tol=0.0, prefactor_mode="constant",
                     attempt_frequency=nu),
            )
            if any(r["rate"] <= 0 or not np.isfinite(r["rate"]) for r in pair):
                raise FloatingPointError("Unrepresentable transition rate")
            rates.append([r["rate"] for r in pair])
        values.append(rates)
    return dict(_spread(values, ids, "s^-1", {}), temperature_k=t,
                directions=["forward", "reverse"], attempt_frequency_hz=nu,
                fixed_path=True, saddle_certified=False)


def _velocities(cell, models, ids, cfg, folder):
    """One velocity vector per matched mode block, never per degenerate column."""
    from canvas.phonon.engine import PhononEngine
    from .schema import resolve_validation_params

    if "qpoints" not in cfg or "supercell" not in cfg:
        raise ValueError("Specify fractional qpoints and supercell for velocities")
    request = dict(qpoints=cfg["qpoints"], degen_tol=cfg.get("degen_tol", 1e-5))
    p = resolve_validation_params(dict(
        propagation={"phonon": request}, phonon_supercell=cfg["supercell"],
        finite_disp=cfg.get("finite_disp", 0.01),
    ))
    q = np.asarray(request["qpoints"], float)
    repeats = np.asarray(p["phonon_supercell"])
    periodic = np.asarray(cell.pbc, bool)
    if (np.any(repeats[~periodic] != 1) or np.any(q[:, ~periodic] != 0)
            or np.any(repeats[periodic] < 2)):
        raise ValueError("Repeat every periodic axis and omit open-axis sampling")
    solvers = []
    for i, model in enumerate(models):
        engine = PhononEngine(
            cell.copy(), model, auto_relax=False, auto_kpath=False,
            finite_disp=p["finite_disp"], supercell_matrix=repeats.tolist(),
            output_prefix=str(folder / f"phonon_{i}"),
            checkpoint_file=str(folder / f"ifc_{i}.json"),
        )
        solvers.append(engine._make_solver(engine.extract_ifc()))

    # q_cart is rad/Å using row lattice vectors. For an exact degeneracy
    # the trace of the projected derivative divided by the rank is invariant
    # to internal gauge. For near degeneracies report the block mean as well.
    matches, values, offsets = [], [], [0]
    for point in q @ (2 * np.pi * np.linalg.inv(cell.lattice).T):
        solutions = [s.solve_eigenvalues(point) for s in solvers]
        frequencies, match = _match_modes(solutions, request["degen_tol"])
        matched = [
            s.group_velocities(point, *solution)[order]
            for s, solution, order in zip(solvers, solutions, match["source_indices"])
        ]
        for group in match["groups"]:
            values.append([row[group].mean(0) for row in matched])
        offsets.append(len(values))
        matches.append(dict(match, frequencies_thz=frequencies))
    return dict(_spread(np.swapaxes(values, 0, 1), ids, "m/s", {}),
                qpoints=q, block_offsets=offsets, matches=matches, index_base=0,
                statistic="block_mean_velocity", zero_for_frequency_le_thz=1e-4)


def _bulk(cell, models, ids, kind, cfg, folder):
    """Recompute each bulk response with isolated IFC and strain checkpoints.

    Aggregate only homologous tensor components or identical temperatures.
    The population spread includes model disagreement only.
    """
    from canvas.qha.engine import QHAEngine
    from canvas.toec.engine import TOECEngine

    if not all(cell.pbc):
        raise ValueError("Bulk QHA and TOEC propagation requires 3D PBC")
    rows = []
    for model in models:
        with TemporaryDirectory(dir=folder) as scratch:
            options = dict(relax_atoms=False, auto_plot=False,
                           output_prefix=str(Path(scratch).resolve() / "result"))
            options.update(cfg)
            if kind == "qha":
                engine = QHAEngine(cell, model, options)
                engine.params["_screening_directory"] = str(Path(scratch).resolve())
            else:
                engine = TOECEngine(cell, model, dict(options, auto_relax=False))
                engine.checkpoint_file = Path(scratch) / "checkpoint.json"
            rows.append(engine.run())
    if kind == "toec":
        keys = list(rows[0].keys)
        if any(list(row.keys) != keys for row in rows):
            raise ValueError("TOEC components differ between members")
        return dict(_spread([row.toec_values for row in rows], ids, "GPa", {}),
                    components=keys)
    grid = rows[0].temperatures
    if any(not np.array_equal(grid, row.temperatures) for row in rows):
        raise ValueError("QHA temperature grids differ between members")
    units = dict(v0_t="angstrom^3/cell", b_t="GPa", b_s="GPa", alpha_v="1/K",
                 alpha_l="1/K", cv="J/(mol-cell K)", cp="J/(mol-cell K)")
    return dict(temperature_k=grid, curves={
        name: _spread([getattr(row, name) for row in rows], ids, unit, {})
        for name, unit in units.items()
    })


def _live_bands(cell, potential, settings, folder):
    """Dispatch once per property and preserve native matching and solver metadata."""
    from canvas.io.checkpoint import sanitize_for_json
    from .intervals import reduce_bands
    from .propagation import propagate_properties
    from .registry import _digest
    from .schema import resolve_validation_params

    mapping = settings["properties"]
    controls = settings.get("increments", {})
    if (settings.keys() - {"properties", "bands", "increments"}
            or not isinstance(mapping, dict) or not mapping
            or not isinstance(controls, dict)
            or controls.keys() - {"finite_disp", "strain_step", "phonon_supercell"}):
        raise ValueError("Supply properties, bands and optional numerical increments")
    base = {k: v for k, v in mapping.items() if k not in _FIELDS}
    more = {k: v for k, v in mapping.items() if k in _FIELDS}
    if (controls.keys() & {"finite_disp", "phonon_supercell"} and "phonon" not in base
            or "strain_step" in controls and "elastic" not in base):
        raise ValueError("Numerical increments require the corresponding property")
    if not isinstance(potential, EnsemblePotential):
        raise ValueError("Require a committee for live intervals")
    result = dict(mode="live", statistic="population_std",
                  member_ids=potential.member_identities, properties={},
                  sources=[_digest(sanitize_for_json(cell))])
    outputs = {}
    if base:
        params = resolve_validation_params(dict(propagation=base, **controls))
        report = propagate_properties(cell, potential, params, Path.cwd(), folder)
        outputs.update({k: report.pop(k) for k in base})
        result.update(report)
    if more:
        report = run_extended(cell, potential, dict(properties=more), folder)
        outputs.update(report["properties"])
        result.update(model_sha256=report["model_sha256"])

    def add(name, item, axes):
        x = np.asarray(item["values"], float)
        if (x.ndim < 1 or x.shape[0] != len(result["member_ids"])
                or not np.isfinite(x).all()):
            raise ValueError(f"Incomplete member data for {name}")
        result["properties"][name] = dict(item, axes=sanitize_for_json(axes), values=x)

    for name, item in outputs.items():
        if name == "qha":
            for curve, obs in item["curves"].items():
                add("qha_" + curve, obs, dict(temperature_k=item["temperature_k"]))
            continue
        axes = {k: item[k] for k in (
            "qpoints", "directions", "temperature_k", "volumes_a3_atom", "shifts",
            "components", "strains", "direction", "cutoff_ps", "axes"
        ) if k in item}
        if "source_sha256" in item:
            result["sources"].append(item["source_sha256"])
        for key, obs in item.pop("sjeos", {}).items():
            add("eos_" + key, obs, {})
        if "profile" in item:
            add("barrier_profile", item.pop("profile"), {})
        add(name, item, axes)
    return reduce_bands(result, settings["bands"])
