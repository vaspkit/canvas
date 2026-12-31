"""Select validated MACE weights once for an isolated sequence of calculations."""

from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import numpy as np

from canvas.io.checkpoint import reconstruct_structure, sanitize_for_json
from canvas.io.json_files import atomic_write, digest_file, read_json
from canvas.potentials.workers import _potential_recipe, load_worker_potential

from .registry import _digest
from . import recovery


def _steps(tasks):
    from canvas.active_learning.production import _ALLOWED
    from canvas.io.risk import SCREENED_SCANS
    from canvas.io.json_config import (
        task_specs,
        validate_task_parameters,
        validate_legacy_scalars,
    )

    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Supply a nonempty list of deployment tasks")
    steps = []
    for row in tasks:
        task = row["task"]
        params = row.get("params", {})
        band = task in ("neb", "ssneb")
        if task not in SCREENED_SCANS | {"md", "relax", "neb", "ssneb"}:
            raise ValueError(f"Unsupported deployment task {task}")
        if not isinstance(params, dict):
            raise ValueError("Expected a deployment parameter mapping")
        if task == "crystor" and params.get("search_seeds"):
            raise ValueError("External search seed files are not sealed deployment inputs")
        if task == "crystor" and params.get("relax_atoms") is False:
            raise ValueError("Screened Crystor requires candidate relaxation")
        if row.keys() - {"task", "params", "endpoint_file"} or band != (
            "endpoint_file" in row
        ):
            raise ValueError("Specify endpoint_file only for NEB or SSNEB")
        kind = "neb" if band else task
        allowed = (
            set(_ALLOWED[kind].split())
            if kind in _ALLOWED
            else {
                s.name
                for s in task_specs(kind)
                if not s.is_path
                and not s.name.startswith(("risk_", "output", "checkpoint", "resume"))
                and not s.name.endswith(("_file", "_path", "_dir"))
            }
        )
        if kind in {"phonon", "soec", "toec", "neb"}:
            allowed.update(("num_workers", "inference_batch"))
        if params.keys() - allowed:
            raise ValueError(f"Unknown or unmanaged deployment parameter for {task}")
        if task == "md" and (
            type(params.get("total_steps")) is not int or params["total_steps"] < 1
        ):
            raise ValueError("Specify positive MD total_steps")
        params = dict(params)
        if band:
            from canvas.core.structure import read_extxyz
            from canvas.io.extxyz import read_frames

            if sum(1 for _ in read_frames(row["endpoint_file"])) != 1:
                raise ValueError("Use one endpoint frame per band")
            params.update(
                variable_cell=task == "ssneb",
                final_structure=read_extxyz(row["endpoint_file"]),
            )
        validate_legacy_scalars(kind, params)
        validate_task_parameters(kind, params)
        steps.append(dict(task=kind, params=params))
    return steps


def _order(ranking, policy, supplied, records, cell):
    """Apply domain vetoes before scalarizing cost and validation error."""
    query = policy.get("conditions", {})
    cards = policy.get("models", {})
    weight = policy.get("cost_weight", 0.0)
    if (
        policy.keys() - {"models", "conditions", "cost_weight", "lock", "shadow"}
        or not isinstance(cards, dict)
        or not isinstance(query, dict)
        or query.keys() - {"temperature_k", "pressure_gpa", "strain", "defect"}
        or type(weight) not in (float, int)
        or not 0 <= weight <= 1
        or type(policy.get("shadow", False)) is not bool
        or "lock" in policy
        and policy["lock"] not in supplied
    ):
        raise ValueError("Invalid deployment policy or unknown model lock")
    if (query or weight or cards) and set(cards) != set(supplied):
        raise ValueError("Provide a deployment profile per supplied model ID")
    costs = {}
    for key, card in cards.items():
        if not isinstance(card, dict) or card.keys() - {
            "cost",
            "elements",
            "ranges",
            "defects",
            "quarantined",
        }:
            raise ValueError("Unknown deployment profile field")
        for name in ("elements", "defects"):
            entries = card.get(name, [])
            if not isinstance(entries, list) or any(
                not isinstance(x, str) for x in entries
            ):
                raise ValueError("Provide lists of elements and defects")
        if type(card.get("quarantined", False)) is not bool:
            raise ValueError("quarantined must be boolean")
        cost = card.get("cost", None if weight else 1)
        if type(cost) not in (int, float) or not 0 < cost < np.inf:
            raise ValueError("Require positive comparable model costs")
        costs[key] = cost
    for row in ranking:
        key = row["model_id"]
        if key not in supplied:
            row["reasons"].append("unsupplied")
            continue
        card = cards.get(key, {})
        row["weights_sha256"] = records[key]["sha256"]
        if card.get("quarantined"):
            row["reasons"].append("quarantined")
        if set(cell.elements) - set(card.get("elements", cell.elements)):
            row["reasons"].append("composition")
        for name, value in query.items():
            if name == "defect":
                ok = value in card.get("defects", [])
            else:
                bounds = card.get("ranges", {}).get(name)
                if bounds is None:
                    ok = False
                else:
                    lo, hi = bounds
                    if (
                        any(
                            type(x) not in (int, float) or not np.isfinite(x)
                            for x in (lo, hi, value)
                        )
                        or hi < lo
                    ):
                        raise ValueError("Invalid condition bounds")
                    ok = lo <= value <= hi
            if not ok:
                row["reasons"].append("domain:" + name)
        # Errors are dimensionless fractions of budgets, costs relative to
        # the most expensive supplied candidate. Neither overrides a veto.
        row["score"] = (1 - weight) * max(
            row["ratios"].values(), default=0
        ) + weight * costs.get(key, 1) / max(costs.values(), default=1)
    ranking.sort(
        key=lambda r: (bool(r["reasons"]), r.get("score", np.inf), r["model_id"])
    )


def _probe(model, cell, cap):
    e, f, s = model.compute(
        cell.copy(), compute_forces=True, compute_stress=any(cell.pbc)
    )
    force = np.asarray(f, float)
    if force.shape != (len(cell), 3) or any(cell.pbc) and np.shape(s) != (3, 3):
        raise ValueError("Invalid deployment tensor shape")
    if not (
        np.isfinite(e)
        and np.isfinite(force).all()
        and (not any(cell.pbc) or np.isfinite(s).all())
    ):
        return dict(accepted=False, reason="nonfinite")
    peak = float(np.linalg.norm(force, axis=1).max())
    return dict(
        accepted=cap is None or peak <= cap,
        energy_ev=e,
        peak=peak,
        forces_ev_a=force,
        stress_ev_a3=s if any(cell.pbc) else None,
    )


def deploy_tasks(cell, supplied, records, ranking, state, settings, folder):
    """Restart a failed chain from the input cell, never transplant optimizer state."""
    steps = _steps(settings["tasks"])
    policy = settings.get("policy", {})
    if not isinstance(policy, dict):
        raise ValueError("Deployment policy must be an object")
    _order(ranking, policy, supplied, records, cell)
    # Bind the same run scope across retries. Historical task receipts never
    # supply a model path or executable configuration.
    scope = _digest(
        [
            records[next(iter(supplied))]["scope"],
            sanitize_for_json(steps),
            settings["limits"],
            policy.get("conditions", {}),
        ]
    )
    online = None
    if "online" in settings:
        from .online import DISAGREEMENT, validate_online

        cfg = validate_online(settings["online"], steps, cell)
        if "reference" in cfg:
            cfg["reference"] = str(Path(cfg["reference"]).resolve(strict=True))
            cfg["reference_sha256"] = digest_file(cfg["reference"])
        members = {}
        for row in ranking:
            key = row["model_id"]
            if not row["reasons"] and key in supplied:
                recipe = _potential_recipe(supplied[key])
                if recipe[0] != "mace" or recipe[2]["sha256"] != row["weights_sha256"]:
                    raise ValueError("Online checks need validated CPU MACE weights")
                members[key] = list(recipe)
        if DISAGREEMENT & cfg.keys() and len(members) < 2:
            raise ValueError("Online disagreement requires two eligible MACE models")
        restart_scope = _digest([scope, recovery.policy_identity(cfg), sorted(members)])
        if cfg.get("portable"):
            identities = {
                k: [
                    r[0],
                    {f: v for f, v in r[1].items() if f != "model_path"},
                    r[2]["sha256"],
                ]
                for k, r in members.items()
            }
            restart_scope = _digest(
                [restart_scope, sanitize_for_json(cell), identities]
            )
        online = dict(options=cfg, members=members)
        scope = _digest([scope, cfg, sorted(members)])
    previous = []
    excluded = set()
    if "history_file" in settings:
        prior = read_json(settings["history_file"])
        if prior.pop("checksum", None) != _digest(prior) or prior.get("scope") != scope:
            raise ValueError("Changed deployment history or incompatible task scope")
        previous = prior["performance"]
        for row in ranking:
            if row["model_id"] in prior["quarantined"]:
                row["reasons"].append("previous_failure")
                excluded.add(row["model_id"])
    saved = None
    if online:
        for key in excluded:
            members.pop(key, None)
        if DISAGREEMENT & cfg.keys() and len(members) < 2:
            raise ValueError("Online disagreement requires two eligible MACE models")
        if cfg.get("min_effective_rank", 0) > len(members) - 1:
            raise ValueError("Effective rank cannot exceed the centered member count")
    if "resume_file" in settings:
        if not online or cfg["action"] != "warn":
            raise ValueError("Review the alert and explicitly set online.action=warn")
        saved = recovery.restore_inputs(
            settings["resume_file"], restart_scope, steps, members, cfg
        )
        driver = saved["identity"]["driver"]
        if policy.get("lock", driver) != driver or (
            settings.get("mode") == "active" and state["active"] != driver
        ):
            raise ValueError("Resume requires the same active driver")
    for step in steps:
        requested = policy.get("conditions", {})
        for a, b in (
            ("temperature_k", "temperature_k"),
            ("pressure_gpa", "target_pressure"),
        ):
            if (
                a in requested
                and b in step["params"]
                and requested[a] != step["params"][b]
            ):
                raise ValueError("Task and deployment conditions disagree")
    if (
        policy.get("lock")
        and settings.get("mode") == "active"
        and policy["lock"] != state["active"]
    ):
        raise ValueError("Model lock conflicts with active mode")
    active = settings.get("mode", "auto") == "active"
    fallback = settings.get("fallback", False)
    if active:
        ranking.sort(key=lambda r: r["model_id"] != state["active"])
    attempts = []
    probes = {}
    root = folder / ("deployment-" + uuid4().hex)
    root.mkdir()
    report = dict(
        status="blocked",
        ranking=ranking,
        attempts=attempts,
        directory=root.name,
        history=state["events"],
        scope=scope,
        performance=previous,
        probes=probes,
        policy=policy,
        tasks=settings["tasks"],
    )
    for row in ranking:
        key = row["model_id"]
        if row["reasons"]:
            continue
        if saved and key != driver:
            continue
        eligible = policy.get("lock", key) == key and (
            not active or key == state["active"] or fallback
        )
        launch = (
            eligible and report["status"] != "executed" and (not attempts or fallback)
        )
        if not launch and not policy.get("shadow"):
            continue
        model = supplied[key]
        try:
            recipe = _potential_recipe(model)
            if recipe[0] != "mace" or recipe[2]["sha256"] != row["weights_sha256"]:
                raise ValueError("Require matching CPU MACE model weights")
            probe = _probe(model, cell, settings.get("max_force_ev_a"))
        except (RuntimeError, ValueError, ArithmeticError, OSError) as exc:
            probe = dict(accepted=False, reason=str(exc))
        probes[key] = probe
        if not launch:
            continue
        attempt = dict(model_id=key, status="preflight_failed")
        attempts.append(attempt)
        if not probe["accepted"]:
            continue
        dest = root / key
        dest.mkdir()
        request = dict(steps=steps, cell=cell, recipe=list(recipe), model_id=key)
        if online:
            request["online"] = online
            request["scope"] = restart_scope
            if saved:
                request["saved"] = saved
                recovery.stage_checkpoint(settings["resume_file"], saved, dest)
        atomic_write(dest / "request.json", sanitize_for_json(request))
        with (dest / "execution.log").open("w") as log:
            proc = subprocess.run(
                [sys.executable, "-IBm", "canvas.validation.production"],
                cwd=dest,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if proc.returncode:
            attempt.update(status="failed", returncode=proc.returncode)
            continue
        receipt = read_json(dest / "receipt.json")
        if (
            receipt["sha256"] != row["weights_sha256"]
            or receipt["model_id"] != key
            or digest_file(model.model_path) != row["weights_sha256"]
        ):
            raise ValueError("Changed deployment identity")
        attempt.update(receipt)
        if receipt["status"] == "risk_paused":
            # A committee alarm applies to the geometry, not only the driver.
            report.update(status="risk_paused", model_id=key)
            break
        if receipt["status"] == "completed":
            report.update(status="executed", model_id=key)
    if report["status"] == "executed":
        primary = probes[report["model_id"]]
        for key, probe in probes.items():
            if key != report["model_id"] and "energy_ev" in probe:
                probe["delta_energy_ev"] = probe["energy_ev"] - primary["energy_ev"]
                probe["max_delta_force_ev_a"] = float(
                    np.max(np.abs(probe["forces_ev_a"] - primary["forces_ev_a"]))
                )
    report["performance"].extend(
        dict(
            model_id=a["model_id"],
            status=a["status"],
            seconds=(
                sum(r["elapsed_s"] for r in a["results"]) if "results" in a else None
            ),
            ratios=next(r["ratios"] for r in ranking if r["model_id"] == a["model_id"]),
        )
        for a in attempts
    )
    report["quarantined"] = sorted(
        excluded
        | {
            a["model_id"]
            for a in report["performance"]
            if a["status"] not in ("completed", "risk_paused")
        }
    )
    atomic_write(
        root / "history.json",
        sanitize_for_json(dict(report, checksum=_digest(sanitize_for_json(report)))),
    )
    return report


def _execute():
    """Run native controllers with private caches and a single validated model."""
    import os
    from time import perf_counter

    from canvas.controller import CalculateController

    root = Path.cwd()
    cfg = read_json(root / "request.json")
    recipe = cfg["recipe"]
    if recipe[0] != "mace":
        raise ValueError("Only local MACE recipes are accepted")
    model = load_worker_potential(recipe)
    cell = reconstruct_structure(cfg["cell"])
    results = []
    receipt = dict(
        model_id=cfg["model_id"],
        sha256=recipe[2]["sha256"],
        status="completed",
        results=results,
    )
    from .monitor import RiskPause
    from .screening import _StopScan, guard_evaluations

    online = cfg.get("online")
    if online:
        from .online import OnlineMonitor
        from .domain import build_environment_bank

        options = online["options"]
        committee = [
            model if key == cfg["model_id"] else load_worker_potential(member)
            for key, member in online["members"].items()
        ]
        identity = dict(
            driver=cfg["model_id"],
            members=list(online["members"]),
            settings=recovery.policy_identity(options),
        )
        detect = None
        if "reference" in options:
            if digest_file(options["reference"]) != options["reference_sha256"]:
                raise ValueError("Online reference changed")
            detect, _ = build_environment_bank(
                options["reference"], options["cutoff_a"], options["environment"]
            )
        receipt["online"] = []
    saved = cfg.get("saved")
    if saved:
        cell = reconstruct_structure(saved["structure"])
        results.extend(saved["results"])
        receipt["online"].extend(saved["observations"][:-1])
    for i, step in enumerate(cfg["steps"]):
        if saved and i < saved["index"]:
            continue
        task = step["task"]
        folder = root / f"{i:03d}-{task}"
        folder.mkdir()
        os.chdir(folder)
        params = step["params"]
        if task == "neb":
            params["final_structure"] = reconstruct_structure(params["final_structure"])
        provider = model
        replay = saved and i == saved["index"] and saved.get("restart") == "step_replay"
        if online:
            monitor = OnlineMonitor(task, cell, committee, options, identity, detect)
            if saved and i == saved["index"] and not replay:
                for name in saved["files"]:
                    (root / name).rename(folder / name)
                params["resume_calc"] = True
                monitor.states = {int(k): v for k, v in saved["states"].items()}
                monitor.events.extend(saved["observations"][-1]["events"])
                last = monitor.events[-1]["step"]
                monitor.replayed = {
                    (e["context"].get("image_index", 0), last)
                    for e in monitor.events
                    if e["step"] == last
                }
            receipt["online"].append(dict(task=task, events=monitor.events))
            if task in ("md", "neb"):
                model._deployment_monitor = monitor
            else:
                if options.get("reuse_evaluations"):
                    prior = saved["evaluations"] if replay else []
                    monitor.journal = recovery.Evaluations(prior)
                provider = guard_evaluations(model, monitor, identity)
        controller = CalculateController(
            cell.copy(), provider, dict(params, auto_plot=False, output_prefix="out")
        )
        started = perf_counter()
        try:
            result = controller.run(task)
        except (RiskPause, _StopScan):
            if not online:
                raise
            recovery.seal(folder, task, monitor, cfg, i, cell, receipt)
            receipt["status"] = "risk_paused"
            break
        finally:
            if online and options.get("plot") and monitor.events:
                from .shadow import render

                render(monitor.events, folder)
            if online and task in ("md", "neb"):
                del model._deployment_monitor
        if replay:
            # Reconstruct solver state in order. The reviewed observation must
            # still be reproduced, even when complete force calls are reused.
            if hasattr(monitor, "journal"):
                receipt["reused_evaluations"] = monitor.journal.finish()
            length = len(saved["observations"][-1]["events"])
            alarm = folder / "risks" / f"alert-{length}.json"
            if not alarm.is_file() or read_json(alarm) != saved["alarm"]:
                raise ValueError(
                    "Interrupted step did not reproduce the reviewed alarm"
                )
            receipt["restart"] = "step_replay"
        elif saved and i == saved["index"]:
            receipt["restart"] = "solver_checkpoint"
        if online and not monitor.events:
            raise ValueError("Task did not expose any screened evaluations")
        converged = getattr(result, "converged", getattr(result, "is_converged", None))
        row = dict(
            task=task,
            elapsed_s=perf_counter() - started,
            quality=controller.last_quality["status"],
            converged=converged,
        )
        if task == "md":
            row.update(
                potential_energies_ev=result.potential_energies,
                time_fs=result.time_points_fs,
            )
        if task == "relax":
            cell = result.structure
            row.update(final_energy_ev=result.final_energy)
        results.append(row)
        if (converged is not None and not converged) or row["quality"] == "FAIL":
            receipt["status"] = "not_accepted"
            break
    atomic_write(root / "receipt.json", sanitize_for_json(receipt))


if __name__ == "__main__":
    _execute()
