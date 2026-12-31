"""Run a bounded local inference using independently validated model identities."""

import numpy as np

from canvas.io.json_files import read_json

from .deployment import _manifest
from .lifecycle import _rank
from .registry import _digest, register


def run_deployment(cell, potential, settings, folder):
    """Select among explicitly supplied weights only. Never load archived paths.

    Limits are in each validation probe's native units. A force veto uses the
    largest Cartesian norm (eV/Å), not an estimate of prediction error.
    Fallback changes only this request, never the persistent active pointer.
    """
    allowed = {"ledger_file", "limits", "mode", "fallback", "max_force_ev_a"}
    if "tasks" in settings:
        allowed.update(("tasks", "policy", "history_file", "online", "resume_file"))
    mode = settings.get("mode", "auto")
    fallback = settings.get("fallback", False)
    cap = settings.get("max_force_ev_a")
    if (settings.keys() - allowed or not {"ledger_file", "limits"} <= settings.keys()
            or mode not in ("active", "auto") or type(fallback) is not bool
            or cap is not None and (type(cap) not in (int, float)
                                    or not np.isfinite(cap) or cap <= 0)):
        raise ValueError("Invalid deployment parameters")
    state = read_json(settings["ledger_file"])
    if state.pop("checksum", None) != _digest(state):
        raise ValueError("Damaged lifecycle history")
    records = state["records"]
    supplied = {}
    for member in getattr(potential, "members", (potential,)):
        manifest = _manifest(member, cell)
        request = dict(manifest=manifest)
        register(folder, request)
        key = request["model_id"]
        model = manifest["model"]
        scope = _digest([manifest["structure_sha256"], model["head"],
                         model["backend"], model["precision"],
                         model["settings"].get("electric_field_v_a")])
        if (key not in records or records[key]["scope"] != scope
                or records[key]["sha256"] != model["files"]["model"]["sha256"]):
            raise ValueError("Missing matching model and structure validation")
        supplied[key] = member
    ranking = _rank(records, records[next(iter(supplied))], settings["limits"],
                    state["deprecated"])
    if "tasks" in settings:
        from .production import deploy_tasks

        return deploy_tasks(cell, supplied, records, ranking, state, settings, folder)
    if mode == "active":
        ranking.sort(key=lambda row: row["model_id"] != state["active"])
    attempts = []
    for row in ranking:
        key = row["model_id"]
        if row["reasons"] or key not in supplied:
            continue
        if mode == "active" and key != state["active"] and not fallback:
            break
        energy, forces, stress = supplied[key].compute(
            cell, compute_forces=True, compute_stress=any(cell.pbc)
        )
        force = np.asarray(forces, float)
        if force.shape != (len(cell), 3) or (any(cell.pbc)
                                           and np.shape(stress) != (3, 3)):
            raise ValueError("Invalid inference tensor shape")
        finite = (np.isfinite(energy) and np.isfinite(force).all()
                  and (not any(cell.pbc) or np.isfinite(stress).all()))
        peak = float(np.linalg.norm(force, axis=1).max()) if finite else None
        accepted = finite and (cap is None or peak <= cap)
        attempts.append(dict(model_id=key, peak=peak, accepted=bool(accepted)))
        if accepted:
            return dict(status="executed", model_id=key, attempts=attempts,
                        ranking=ranking, energy_ev=energy, forces_ev_a=force,
                        stress_ev_a3=stress if any(cell.pbc) else None)
        if not fallback:
            break
    return dict(status="blocked", attempts=attempts, ranking=ranking)
