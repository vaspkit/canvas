"""Validate the supplied model on a common cell and optional labeled data."""

import json
from pathlib import Path

import numpy as np

from canvas.io.config_paths import check_output_path
from canvas.potentials import check_potential, get_potential
from canvas.potentials.capabilities import check_applicability
from canvas.potentials.ensemble import EnsemblePotential
from canvas.validation.accuracy import evaluate
from canvas.validation.physics import consistency, material_properties, nve, transformed
from canvas.validation.schema import resolve_validation_params


def run_validation(structure, potential, params=None):
    """Return raw diagnostics. Thresholds depend on the target application."""
    raw = params or {}
    p = resolve_validation_params(raw)
    folder = Path(p["output_dir"])
    if p["replot_only"]:
        from .plotter import replot_comparison

        return replot_comparison(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cell = structure.copy()
    model = potential
    report = {}
    base = Path(raw.get("__config_directory__", "."))
    paths = [(base / Path(f).expanduser()).resolve() for f in p["committee_files"]]
    comparisons = [(base / Path(f).expanduser()).resolve() for f in p["compare_files"]]
    if p["reuse_results"]:
        from .reuse import Reuse

        p["_cache"] = Reuse(folder)
    advanced = bool(
        p["properties"]
        or p["relax_each_model"]
        or p["check_convergence"]
        or p["application"] != "general"
    )
    material = bool(comparisons or p["property_file"] or advanced)
    if advanced:
        from .comparison import performance, prepare, summarize

        if p["spectrum_file"]:
            from .reference import read_spectrum

            from .sources import frequency_factor, sparse_points

            if p["sparse_spectrum"]:
                p["_spectrum"] = sparse_points(p["spectrum_file"], p["frequency_unit"])
            else:
                q, target, breaks = read_spectrum(p["spectrum_file"])
                p["_spectrum"] = (
                    q,
                    target * frequency_factor(p["frequency_unit"]),
                    breaks,
                )
    if material:
        from .properties import compare_properties, read_properties

        if p["check_phonon"] and (
            not np.isfinite(p["frequency_tolerance"]) or p["frequency_tolerance"] <= 0
        ):
            raise ValueError("frequency_tolerance must be positive and finite")
        names = ["primary", *(f"model_{i+1}" for i in range(len(comparisons)))]
        data = read_properties(p["property_file"], names) if p["property_file"] else {}
        for kind, path in zip(p["compare_types"], comparisons):
            if kind.lower() in {"none", "lj", "lennard_jones", "lennardjones", "meam"}:
                raise ValueError("compare_types requires single-file models")
            if not path.is_file():
                raise FileNotFoundError(path)
    primary = getattr(model, "model_path", None)
    protected = [p["reference_file"], raw.get("input_structure"), *paths]
    if isinstance(primary, (str, Path)):
        protected.append(primary)
    protected.extend([p["property_file"], p["spectrum_file"], *comparisons])
    if advanced:
        p["_protected"] = protected
        for stem in (
            "eos_comparison",
            "elastic_comparison",
            "phonon_comparison",
            "phonon_dos_comparison",
            "performance",
            "accuracy_comparison",
            "spectrum_matches",
            "reliability",
            "potential_ranking",
            "validation_summary",
        ):
            for suffix in (".pdf", ".dat"):
                check_output_path(folder / (stem + suffix), protected)
        for symbol in set(cell.elements):
            check_output_path(folder / f"phonon_pdos_{symbol}.pdf", protected)
        if p["relax_each_model"]:
            for name in names:
                target = folder if name == "primary" else folder / name
                check_output_path(target / "relaxed.vasp", protected)
    for name in (
        *(("precision.dat", "precision.pdf") if p["compare_precision"] else ()),
        *(("properties.dat", "properties.pdf") if material else ()),
        "validation_summary.json",
        "validation_report.txt",
        "eos.dat",
        "nve_0.dat",
        "nve_1.dat",
        "config_errors.dat",
        "element_errors.dat",
        "energy_parity.dat",
        "force_parity.dat",
        "stress_parity.dat",
    ):
        check_output_path(folder / name, protected)
    if p["committee_files"]:
        from canvas.potentials.zbl import ZBLPotential
        from canvas.workflow.artifacts import digest_file

        if isinstance(model, ZBLPotential):
            raise ValueError(
                "Supply uniformly corrected models through EnsemblePotential"
            )
        if isinstance(primary, dict):
            raise ValueError("Use explicit Python members for multi-file potentials")
        hashes = [digest_file(path) for path in paths + ([primary] if primary else [])]
        if len(set(hashes)) != len(hashes):
            raise ValueError("Committee files must have distinct contents")
        kinds = p["committee_types"] or [raw.get("potential_type")] * len(paths)
        if any(
            kind in (None, "lj", "lennard_jones", "lennardjones", "meam")
            for kind in kinds
        ):
            raise ValueError(
                "Specify single-file committee_types or supply Python models"
            )
        members = [
            get_potential(
                kind, model_path=path, tensor_dtype=raw.get("tensor_dtype", "auto")
            )
            for kind, path in zip(kinds, paths)
        ]
        model = EnsemblePotential([model, *members])
    check_potential(
        model,
        cell,
        forces=p["check_forces"] or p["check_symmetry"] or p["check_nve"],
        stress=p["check_stress"],
    )
    if p["compare_precision"]:
        from canvas.potentials.precision import precision_pair

        pair = precision_pair(model, cell)
    if advanced:
        cell = prepare(cell, model, p, folder)
        cells = {"primary": cell}
        labels = {
            "primary": getattr(model, "kind", None)
            or type(model).__name__.removesuffix("Potential").lower()
        }
        if "performance" in p["properties"]:
            report["performance"] = performance(model, structure.copy())
    notice = check_applicability(model, "validation")
    if notice:
        report["applicability_warning"] = notice
    if isinstance(model, EnsemblePotential):
        report["committee"] = model.predict(cell, compute_stress=p["check_stress"])[1]
    from .reuse import stage

    report["consistency"] = stage(
        p,
        "consistency",
        cell,
        model,
        {
            k: p[k]
            for k in (
                "check_forces",
                "check_stress",
                "check_precision",
                "compare_precision",
                "check_symmetry",
                "force_steps",
                "stress_steps",
                "displacement",
                "strain_step",
            )
        },
        lambda: consistency(cell, model, p),
    )
    if p["check_accuracy"] and p["reference_file"]:
        report["accuracy"] = evaluate(model, p, folder)
        for prefix in ("element", "config"):
            rows = ["# group quantity count RMSE MAE max_abs"]
            for group, values in report["accuracy"].items():
                if group.startswith(prefix + ":"):
                    for key, metrics in values.items():
                        rows.append(
                            f"{json.dumps(group)} {key} {metrics['count']} "
                            f"{metrics['rmse']} {metrics['mae']} {metrics['max_abs']}"
                        )
            if len(rows) > 1:
                (folder / (prefix + "_errors.dat")).write_text("\n".join(rows) + "\n")
    if p["check_nve"]:
        report["nve"] = nve(cell, model, p)
        for index, row in enumerate(report["nve"]):
            np.savetxt(
                folder / f"nve_{index}.dat",
                np.column_stack((row["time_ps"], row["delta_eV_atom"])),
                header="time_ps energy_change_eV_atom",
            )
    report.update(_properties(cell, model, p, folder))
    if advanced:
        from .scenarios import evaluate as evaluate_scenarios

        report.update(evaluate_scenarios(cell, model, p, folder))
    if p["compare_precision"]:
        from .precision import compare

        report["precision"] = compare(cell, model, pair, p, report, folder, _properties)
    if material:
        reports = {"primary": report}
        sources = {"primary": str(primary or type(model).__name__)}
        for name, kind, path in zip(names[1:], p["compare_types"], comparisons):
            options = {}
            if p["compare_heads"]:
                head = p["compare_heads"][names.index(name) - 1]
                if head.lower() not in ("none", "auto"):
                    options["dataset_type"] = head
            if kind.lower() in ("mace", "mace_mp", "nep", "hyff") and advanced:
                options["device"] = raw.get("compute_device", "cpu")
            other = get_potential(
                kind,
                model_path=path,
                tensor_dtype=raw.get("tensor_dtype", "auto"),
                **options,
            )
            check_potential(other, cell)
            subdir = folder / name
            subdir.mkdir(exist_ok=True)
            check_output_path(subdir / "eos.dat", protected)
            current = prepare(structure.copy(), other, p, subdir) if advanced else cell
            if advanced:
                cells[name] = current
                labels[name] = kind
            energy = stage(
                p,
                "energy",
                current,
                other,
                {},
                lambda: float(other.get_energy(current) / len(current)),
            )
            reports[name] = dict(
                consistency={"energy_eV_atom": energy},
                **_properties(current, other, p, subdir),
            )
            if advanced:
                reports[name].update(evaluate_scenarios(current, other, p, subdir))
            if "performance" in p["properties"]:
                reports[name]["performance"] = performance(other, structure.copy())
            sources[name] = f"{kind} {path}"
        result = compare_properties(
            cells if advanced else cell, data, reports, folder, p["frequency_tolerance"]
        )
        if advanced:
            summarize(reports, cells, data, p, result, labels, folder)
            for key in ("bands", "dos", "performance", "curves", "convergence"):
                report.pop(key, None)
        result["sources"] = sources
        report["material"] = result
    if p["reuse_results"]:
        report["reuse"] = p["_cache"].events
    text = json.dumps(report, indent=2, allow_nan=False)
    (folder / "validation_summary.json").write_text(text + "\n")
    lines = []
    for group, values in report.items():
        if group == "nve":
            values = [
                {k: v for k, v in row.items() if not isinstance(v, list)}
                for row in values
            ]
        if group == "material" and "series" in values:
            values = {
                k: v for k, v in values.items() if k not in ("series", "reference_THz")
            }
            values["summary"] = {
                name: {
                    k: (
                        {
                            sub: x
                            for sub, x in v.items()
                            if sub
                            in ("peak_THz", "minimum_THz", "negative_modes", "stable")
                        }
                        if k in ("bands", "dos")
                        else v
                    )
                    for k, v in item.items()
                    if k
                    in (
                        "label",
                        "bands",
                        "dos",
                        "domain",
                        "performance",
                        "sj",
                        "convergence",
                    )
                }
                for name, item in report[group]["series"].items()
            }
        lines.append(group + "\n" + json.dumps(values, indent=2))
    (folder / "validation_report.txt").write_text("\n".join(lines) + "\n")
    if p["auto_plot"]:
        from .plotter import plot

        plot(folder, report)
    print(f"Validation diagnostics saved in {folder}")
    return report


def _properties(cell, model, p, folder):
    """Collect only the requested static observables for one precision."""
    report = {}
    if p["volume_scales"]:
        if not all(cell.pbc):
            raise ValueError("volume_scales requires a 3D periodic cell")
        from .reuse import stage

        def sample_eos():
            rows = []
            for ratio in p["volume_scales"]:
                sample = transformed(cell, np.eye(3) * np.cbrt(ratio))
                rows.append(
                    [sample.volume / len(cell), model.get_energy(sample) / len(cell)]
                )
            return rows

        rows = stage(p, "eos", cell, model, p["volume_scales"], sample_eos)
        report["eos_A3_eV_atom"] = rows
        if len(set(p["volume_scales"])) >= 5:
            from canvas.eos.models import fit_sjeos

            volumes, energies = np.asarray(rows).T
            try:
                v, e, b, bp, _ = fit_sjeos(volumes, energies)
                if min(volumes) < v < max(volumes) and b > 0:
                    report["sj"] = dict(
                        volume_A3_atom=float(v),
                        energy_eV_atom=float(e),
                        bulk_modulus_GPa=float(b),
                        pressure_derivative=float(bp),
                    )
                else:
                    report["sj"] = {"unavailable": "No stable interior minimum"}
            except ValueError as error:
                report["sj"] = {"unavailable": str(error)}
        np.savetxt(folder / "eos.dat", rows, header="volume_A3_atom energy_eV_atom")
    report.update(material_properties(cell, model, p, folder))
    return report
