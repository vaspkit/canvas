"""Advisory coverage and force-disagreement checks on physical geometries."""

import warnings
from contextvars import ContextVar
from pathlib import Path
from uuid import uuid4

import numpy as np
from canvas.io.checkpoint import calculation_identity
from canvas.io.json_files import atomic_write, digest_file
from canvas.potentials.ensemble import EnsemblePotential

from .domain import build_environment_bank


# The bounded campaign captures screened states only in its own execution context.
screened_state = ContextVar("screened_state", default=None)


class RiskPause(RuntimeError):
    """An explicit pause policy fired. Inspect the archive before restarting."""


class RiskMonitor:
    """Keep the production potential unchanged. A warning is not a force error."""

    def __init__(self, model, params, task):
        self.policy = {k: v for k, v in params.items() if k.startswith("risk_")}
        self.task = task
        self.directory = Path(str(params.get("output_prefix") or task) + "_risk")
        self.identity = calculation_identity([], model, {}, "risk_model")
        self.detect = self.committee = self.site = None
        known = set()
        if params["risk_reference"]:
            reference = params["risk_reference"]
            self.detect, known = build_environment_bank(
                reference, params["risk_cutoff_a"], params["risk_distance"]
            )
            self.policy["reference_sha256"] = digest_file(reference)
        if params["risk_committee"]:
            from canvas.active_learning.committee import read_accepted_committee
            from canvas.active_learning.engine import _load_model

            report = read_accepted_committee(params["risk_committee"])
            if params.get("risk_calibration"):
                from canvas.workflow.schema import read_json
                from canvas.active_learning.reliability import CONTROLS, positive

                path = params["risk_calibration"]
                from canvas.workflow.artifacts import digest

                evidence = read_json(path)
                if evidence.pop("checksum", None) != digest(evidence):
                    raise ValueError("Changed calibration evidence")
                if (evidence.get("kind") != "group_calibration"
                        or evidence.get("status") != "calibrated"
                        or evidence.get("committee_sha256") != digest_file(params["risk_committee"])
                        or not evidence.get("thresholds")):
                    raise ValueError("Invalid, insufficient or stale risk calibration")
                for name, limit in evidence["thresholds"].items():
                    if name not in CONTROLS.values() or not positive(limit):
                        raise ValueError("Invalid calibrated risk threshold")
                    self.policy[name] = min(self.policy.get(name) or limit, limit)
                self.policy["calibration_sha256"] = digest_file(path)
            self.policy["member_sha256"] = [m["sha256"] for m in report["models"]]
            self.policy["head"] = report["dataset_type"]
            self.committee = EnsemblePotential(
                [
                    _load_model(
                        m["model_path"],
                        dataset_type=report["dataset_type"],
                        device=getattr(model, "device", "cpu"),
                        dtype="float64",
                    )
                    for m in report["models"]
                ]
            )
        if any(params.get(k) for k in (
            "risk_site_labels", "risk_mahalanobis", "risk_min_distance_a"
        )):
            from .site_risk import SiteRisk

            self.site = SiteRisk(model, self.committee, self.policy, known)
        self.paused = None

    def checkpoint_settings(self, params, potential):
        """Allow pause/warn changes while binding thresholds and model files."""
        from canvas.potentials.empirical.lennard_jones import LennardJonesPotential

        controls = dict(params, risk_action="pause")
        controls.update({k: v for k, v in self.policy.items() if k.endswith("_sha256")})
        # Legacy INI populates unused MACE defaults even on LJ runs. The
        # instantiated LJ backend and its parameters remain in the identity.
        if type(potential) is LennardJonesPotential:
            for key in ("compute_device", "dataset_type", "tensor_dtype", "potential_file"):
                controls.pop(key, None)
        if self.task == "relax":
            controls.pop("final_structure", None)
        else:
            controls.pop("traj_interval", None)
        return controls

    def observe(self, cell, step, **context):
        if self.paused:
            raise RiskPause(self.paused)
        if step % self.policy["risk_interval"]:
            return
        details = {}
        triggers = []
        for name, key in (("risk_temperature_max_k", "temperature_k"),
                          ("risk_pressure_abs_gpa", "pressure_gpa")):
            if self.policy.get(name):
                value = context.get(key)
                if value is None or not np.isfinite(value):
                    raise ValueError(f"Missing finite MD observable {key}")
                if abs(value) >= self.policy[name]:
                    triggers.append(key)
        if self.detect:
            details["environment"] = self.detect(cell)
            if details["environment"]["alert"]:
                triggers.append("environment")
        if self.committee:
            stress_limit = self.policy.get("risk_stress_ev_a3")
            if stress_limit and not any(cell.pbc):
                raise ValueError("Stress monitoring requires periodic geometry")
            _, spread = self.committee.predict(cell, compute_stress=bool(stress_limit))
            if self.policy.get("risk_energy_ev_atom") and (
                spread["energy_std_eV_atom"] >= self.policy["risk_energy_ev_atom"]
            ):
                triggers.append("energy_disagreement")
            if stress_limit:
                tensor = np.asarray(spread.get("stress_std_eV_A3"), float)
                if tensor.shape != (3, 3) or not np.isfinite(tensor).all():
                    raise ValueError("Stress monitoring requires 3x3 member stresses")
                # Frobenius norm / 3 averages all nine component variances.
                rms = float(np.linalg.norm(tensor) / 3)
                details["stress_rms_ev_a3"] = rms
                if rms >= stress_limit:
                    triggers.append("stress_disagreement")
            details["committee"] = spread
            if max(spread["force_std_eV_A"]) >= self.policy["risk_force_ev_a"]:
                triggers.append("force_disagreement")
        if self.site:
            deviations = (spread["force_std_eV_A"] if self.committee
                          else np.zeros(len(cell)))
            details["sites"], causes = self.site.check(cell, deviations)
            triggers.extend(causes)
        if not triggers:
            capture = screened_state.get()
            if capture is not None:
                capture(cell, step, context)
            return
        ids = cell.site_properties.get("id", np.arange(len(cell)))
        path = self.directory / f"{self.task}-{step}-{uuid4().hex}.json"
        atomic_write(
            path,
            dict(
                task=self.task,
                step=int(step),
                context=context,
                triggers=triggers,
                policy={
                    k: str(v) if isinstance(v, Path) else v
                    for k, v in self.policy.items()
                },
                model_identity=self.identity,
                atom_ids=np.asarray(ids).tolist(),
                elements=list(cell.elements),
                mass_amu=np.asarray(cell.masses).tolist(),
                lattice_a=cell.lattice.tolist(),
                frac_coords=cell.frac_coords.tolist(),
                pbc=list(map(bool, cell.pbc)),
                selective_mask=cell.selective_mask.tolist(),
                **details,
            ),
        )
        message = f"{self.task} risk at step {step}: {triggers}. See {path}"
        if self.policy["risk_action"] == "pause":
            self.paused = message
            raise RiskPause(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
