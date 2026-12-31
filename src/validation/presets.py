"""Task-specific screening. A PASS is restricted to listed probes and limits."""

import numpy as np

from canvas.active_learning.labeling import read_reference
from canvas.active_learning.target_stencils import _additional
from canvas.io.json_files import digest_file

ARCHIVE_PRESETS = ("ssneb", "diffusion", "gsfe", "tensile", "eos", "toec", "all")
PRESETS = ARCHIVE_PRESETS + (
    "phonon",
    "md",
    "elasticity",
    "relax",
    "qha",
    "neb",
    "defect",
    "thermal",
    "structure_search",
)


def configure(cell, cfg):
    """Expand one preset into the same probes as an explicit assessment request."""
    preset = cfg.pop("preset")
    if preset not in PRESETS:
        raise ValueError(f"Choose a diagnostic preset from {PRESETS}")
    missing = []
    suite = cfg.pop("suite_file", None)
    if preset in ARCHIVE_PRESETS and not suite:
        missing.append("suite_file")
    if preset in ("ssneb", "gsfe", "tensile", "eos", "toec") and sum(cell.pbc) < 2:
        missing.append("at least two periodic axes")
    endpoint = cfg.pop("endpoint_file", None)
    if endpoint and preset != "neb":
        raise ValueError("endpoint_file requires the neb preset")
    if preset == "neb" and not endpoint:
        missing.append("endpoint_file")
    if preset in ("phonon", "qha", "thermal"):
        if cfg.setdefault("hessian", True) is not True:
            raise ValueError("The selected preset requires Hessian probes")
    if preset in ("md", "thermal", "diffusion"):
        if len(cell) > 1 and np.all(cell.selective_mask):
            cfg.setdefault("nve", dict(md_steps=4, temperature=300.0, time_step=0.25))
        else:
            missing.append("unconstrained NVE probe")
    if preset in ("elasticity", "qha", "structure_search", "eos", "toec", "tensile"):
        if any(cell.pbc):
            scales = [0.9, 1.1] if preset == "structure_search" else [0.99, 1.0, 1.01]
            cfg.setdefault("scales", scales)
        elif preset != "structure_search":
            missing.append("periodic directions")
    if preset in ("relax", "structure_search"):
        cfg.setdefault("displacements_a", [0.01, 0.05])
    if preset == "defect":
        if len(cell) > 1:
            cfg.setdefault("vacancies", [0])
        else:
            missing.append("vacancy requires at least two atoms")
    return dict(
        name=preset,
        suite=suite,
        missing=missing,
        endpoint=endpoint,
        validation=cfg.pop("validation_file", None),
        drift=cfg.pop("drift", None),
    )


def evaluate(cell, model, report, context, folder):
    """Report component-wise maxima in eV/atom, eV/Å and eV/Å³."""
    metrics = report["metrics"]
    if context["suite"]:
        from .task_evidence import evaluate_tasks

        report["task_checks"] = evaluate_tasks(cell, model, context)
    if context["endpoint"]:
        states = _additional(
            cell, "migration", dict(path=context["endpoint"], intermediates=3)
        )
        energies = [model.get_energy(s) for s in [cell, *states]]
        if not np.isfinite(energies).all():
            raise ValueError("Nonfinite band energy")
        report["path_ev"] = list(map(float, energies))
        metrics["path_range_ev"] = float(np.ptp(energies))
    if "hessian_ev_a2" in report:
        h = np.asarray(report["hessian_ev_a2"])
        # Signed eigenvalues of the symmetric part are diagnostic curvatures,
        # not mass-weighted phonon frequencies. Keep raw H and asymmetry.
        report["curvatures_ev_a2"] = np.linalg.eigvalsh((h + h.T) / 2).tolist()
    ref = context["validation"]
    if ref:
        rows = read_reference(ref)
        if not rows:
            raise ValueError("Empty reference dataset")
        residuals = []
        for row in rows:
            sample = row.structure
            if set(sample.elements) != set(cell.elements) or not np.array_equal(
                sample.pbc, cell.pbc
            ):
                raise ValueError("Reference composition domain or PBC differs")
            e, f, s = model.compute(
                sample.copy(), compute_stress=row.stress is not None
            )
            errors = dict(
                label_energy_ev_atom=abs(e - row.energy) / len(sample),
                label_force_ev_a=float(abs(f - row.forces).max()),
            )
            if row.stress is not None:
                errors["label_stress_ev_a3"] = float(abs(s - row.stress).max())
            residuals.append(errors)
        for k in set.intersection(*(set(v) for v in residuals)):
            metrics[k] = max(x[k] for x in residuals)
        if not all(np.isfinite(v) for errors in residuals for v in errors.values()):
            raise ValueError("Nonfinite reference prediction")
        report["labels"] = dict(sha256=digest_file(ref), residuals=residuals)
    if context["drift"] is not None:
        from .drift import run_drift

        report["drift"] = run_drift(cell, model, context["drift"], folder)


def verdict(report, context):
    """Do not infer prediction accuracy from numerical self-consistency."""
    missing = context["missing"]
    limits = report["limits"]
    if not context["validation"]:
        missing.append("validation_file")
    if not any(k.startswith("label_") for k in limits):
        missing.append("independent label limits")
    if not any(not k.startswith("label_") for k in limits):
        missing.append("numerical limits")
    drift = report.get("drift", {}).get("status")
    if (
        report["exceeded"]
        or drift == "FAIL"
        or report.get("task_checks", {}).get("failures")
    ):
        status = "FAIL"
    elif drift == "OUT_OF_DOMAIN":
        status = drift
    elif (
        missing
        or drift == "INSUFFICIENT_EVIDENCE"
        or any(v["missing"] for v in report["applications"].values())
    ):
        status = "INSUFFICIENT_EVIDENCE"
    elif any(v["exceeded"] for v in report["applications"].values()):
        status = "WARNING"
    else:
        status = "PASS"
    report.update(
        preset=context["name"],
        verdict=status,
        missing=missing,
        scope="Only the listed probes, reference frames and explicit limits",
    )
