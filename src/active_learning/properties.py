"""Unlabelled acquisition probes and disjoint, labelled promotion probes."""

from math import ceil, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from canvas.core.structure import Structure
from canvas.io.checkpoint import sanitize_for_json
from canvas.potentials.ensemble import EnsemblePotential
from canvas.validation.domain import _key
from canvas.validation.materials import volume_samples
from canvas.validation.schema import resolve_validation_params
from canvas.workflow.artifacts import digest

from .labeling import read_reference


def _number(x, minimum=0):
    return type(x) in (float, int) and isfinite(x) and x >= minimum


def _frame(row):
    if not isinstance(row, dict) or set(row) != {
        "lattice",
        "positions",
        "elements",
        "pbc",
    }:
        raise ValueError("Each property frame needs lattice, positions, elements, pbc")
    axes = np.asarray(row["pbc"])
    lattice, xyz = np.asarray(row["lattice"]), np.asarray(row["positions"])
    if (
        axes.shape != (3,)
        or axes.dtype.kind != "b"
        or lattice.shape != (3, 3)
        or lattice.dtype.kind not in "fiu"
        or not np.isfinite(lattice).all()
        or abs(np.linalg.det(lattice)) < 1e-12
        or not isinstance(row["elements"], list)
        or not row["elements"]
        or xyz.shape != (len(row["elements"]), 3)
        or xyz.dtype.kind not in "fiu"
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Expected finite Cartesian positions and nonsingular cell")
    return Structure._from_native(
        lattice=lattice,
        coords=xyz,
        coords_are_cartesian=True,
        species=row["elements"],
        pbc=row["pbc"],
    )


class Probe:
    """One complete physical observable. Its first axis after evaluation is model."""

    def __init__(self, row, *, labelled):
        fields = {
            "name",
            "property",
            "frames",
            "options",
            "unit",
            "component",
            "finite_disp",
            "strain_step",
            "phonon_supercell",
        }
        if labelled:
            fields.update(
                (
                    "role",
                    "source",
                    "reference",
                    "limit",
                    "max_increase",
                    "max_regression_fraction",
                    "min_eigenvalue",
                )
            )
        else:
            fields.add("scale")
        if not isinstance(row, dict) or row.keys() - fields:
            raise ValueError("Unknown property probe fields")
        for field in ("name", "unit", "property", *(["source"] if labelled else [])):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Missing property probe {field}")
        self.row = row
        self.name = row["name"]
        self.kind = kind = row["property"]
        from canvas.validation.property_contracts import LIVE, EXTENDED

        if kind not in LIVE:
            raise ValueError(f"Unsupported probe {kind}")
        if not isinstance(row.get("frames"), list) or not row["frames"]:
            raise ValueError("Property probes require a nonempty frames list")
        self.frames = [_frame(f) for f in row["frames"]]
        options = row.get("options", {})
        if not isinstance(options, dict) or {"path", "errors"} & options.keys():
            raise ValueError("Supply inline frames and physical options only")
        n = len(self.frames)
        if kind in EXTENDED:
            from canvas.validation.property_contracts import check_inline

            check_inline(kind, self.frames, options, row.get("component"))
        elif kind == "barrier":
            if n != 2 if "optimize" in options else n < 3:
                raise ValueError("Use two endpoints to optimize or >=3 fixed images")
        elif n < 2 if kind == "defect" else n != 1:
            raise ValueError("Provide one host, followed only by required defects")
        settings = {}
        for key, owner in (
            ("finite_disp", "phonon"),
            ("phonon_supercell", "phonon"),
            ("strain_step", "elastic"),
        ):
            if key in row:
                if kind != owner:
                    raise ValueError(f"{key} only applies to {owner}")
                settings[key] = row[key]
        if kind in ("defect", "barrier"):
            options = dict(options, path="inline.extxyz")
        self.params = {} if kind in EXTENDED else resolve_validation_params(
            dict(settings, propagation={kind: options})
        )
        self.options = options
        self.component = row.get("component")
        if kind not in EXTENDED and self.component is not None and (
            kind != "eos"
            or not options.get("fit")
            or self.component not in ("volume", "bulk_modulus", "b_prime")
        ):
            raise ValueError("EOS components require fit=true and a named SJEOS output")
        self.family = (
            kind,
            self.component,
            row["unit"],
            "relax" in options,
            "optimize" in options,
            options.get("optimize", {}).get("variable_cell", False),
        )
        if labelled:
            self.role = row.get("role", "validation")
            if self.role not in ("validation", "guard", "calibration"):
                raise ValueError("Use validation, guard or calibration property role")
            ref = np.asarray(row.get("reference"))
            if (
                not ref.size
                or ref.dtype.kind not in "fiu"
                or not np.isfinite(ref).all()
                or not _number(row.get("limit"))
                or row["limit"] == 0
            ):
                raise ValueError("Provide finite property reference and positive limit")
            if self.role == "calibration" and (
                {"max_increase", "max_regression_fraction"} & row.keys()
            ):
                raise ValueError("Calibration probes do not gate regression")
            self.reference = ref.astype(float)
            self.family += (ref.shape,)
            for field in ("max_increase", "max_regression_fraction"):
                if not _number(row.get(field, 0)):
                    raise ValueError(f"Invalid {field}")
            if "min_eigenvalue" in row and (
                kind not in ("elastic", "phonon")
                or self.role == "calibration"
                or not _number(row["min_eigenvalue"], -np.inf)
            ):
                raise ValueError(
                    "Stability floors require elastic or phonon validation"
                )
        elif not _number(row.get("scale")) or not row["scale"]:
            raise ValueError("Set a positive acquisition scale in the probe unit")

    def keys(self):
        frames = self.frames
        if self.kind == "eos":
            frames = volume_samples(frames[0], self.options["volume_ratios"])
        if self.kind in ("gsfe", "tensile"):
            from .target_stencils import _additional

            frames = frames + _additional(frames[0], self.kind, self.options)
        return {_key(f) for f in frames}

    def evaluate(self, ensemble):
        from canvas.validation import propagation as prop

        args = (
            self.frames[0],
            ensemble.members,
            ensemble.member_identities,
            self.params,
            self.options,
        )
        from canvas.validation.property_contracts import EXTENDED, inline

        if self.kind in EXTENDED:
            result = inline(self.kind, self.frames, ensemble, self.options,
                            self.component)
        elif self.kind in ("barrier", "defect"):
            fn = prop._migration if self.kind == "barrier" else prop._formation
            frames = self.frames if self.kind == "barrier" else self.frames[1:]
            result = fn(*args, frames, digest(self.row["frames"]))
        else:
            fn = {"phonon": prop._phonon, "elastic": prop._elastic, "eos": prop._eos}[
                self.kind
            ]
            with TemporaryDirectory() as tmp:
                result = fn(*args, Path(tmp))
        if self.component and self.kind == "eos":
            result = result["sjeos"][self.component]
        if result["unit"] != self.row["unit"]:
            raise ValueError(f"{self.name} requires {result['unit']}")
        values = np.asarray(result["values"])
        # A reference spectrum is an ordered multiset at each q, not a
        # polarization label tied to the first member of either committee.
        return np.sort(values, axis=-1) if self.kind == "phonon" else values


def _probes(config, labelled):
    rows = config.get("probes")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Provide a nonempty property probes list")
    probes = [Probe(row, labelled=labelled) for row in rows]
    if len({p.name for p in probes}) != len(probes):
        raise ValueError("Property probe names must be unique")
    return probes


class PropertyGate:
    """Protect independent validation and retention cases before publication."""

    def __init__(self, config, dataset, manifest, *, excluded=()):
        if not isinstance(config, dict) or config.keys() - {
            "coverage",
            "probes",
            "stop_on_pass",
        }:
            raise ValueError("Invalid property_gate")
        if type(config.get("stop_on_pass", False)) is not bool:
            raise ValueError("stop_on_pass must be boolean")
        self.probes = _probes(config, True)
        self.coverage = config.get("coverage")
        if "coverage" in config and (
            not _number(self.coverage) or not 0 < self.coverage < 1
        ):
            raise ValueError("Require 0 < property coverage < 1")
        if not any(p.role == "validation" for p in self.probes):
            raise ValueError("At least one independent validation probe is required")
        targets = {p.family for p in self.probes if p.role != "calibration"}
        if any(p.family not in targets for p in self.probes):
            raise ValueError("Calibration must match a validation property and shape")
        if not self.coverage and any(p.role == "calibration" for p in self.probes):
            raise ValueError("Calibration requires coverage")
        blocked = set(excluded)
        for part in ("train", "validation", "calibration", "test"):
            if part in manifest["files"]:
                blocked.update(
                    _key(ref.structure)
                    for ref in read_reference(dataset / f"{part}.extxyz")
                )
        groups = {
            s for group in manifest.get("source_groups", {}).values() for s in group
        }
        owners = {}
        for probe in self.probes:
            keys, source = probe.keys(), probe.row["source"]
            if blocked & keys or source in groups:
                raise ValueError(
                    f"{probe.name} overlaps training, splits or acquisition"
                )
            for key in (*keys, source):
                owner = (probe.role, source)
                if owners.setdefault(key, owner) != owner:
                    raise ValueError(
                        "Repeated property geometry or source across splits"
                    )

    def compare(self, models, previous):
        candidate = EnsemblePotential(models)
        baseline = EnsemblePotential(previous) if previous else None
        records, scores = [], {}
        for probe in self.probes:
            row = probe.row
            values = probe.evaluate(candidate)
            if values.shape[1:] != probe.reference.shape:
                raise ValueError(
                    f"{probe.name} reference must have shape {values.shape[1:]}"
                )
            limit = row["limit"]
            mean, sd = values.mean(0), values.std(0)
            error = np.abs(values - probe.reference)
            item = dict(
                name=probe.name,
                role=probe.role,
                source=row["source"],
                property=probe.kind,
                unit=row["unit"],
                reference=probe.reference,
                input_sha256=digest(row),
                values=values,
                mean=mean,
                model_std=sd,
                limit=limit,
                max_error=error.max(),
                worst_index=np.unravel_index(error.argmax(), error.shape),
            )
            records.append(item)
            if probe.role == "calibration":
                # Simultaneous bound across all components from the same source.
                residual = float(np.max(np.abs(mean - probe.reference) - sd))
                groups = scores.setdefault(probe.family, {})
                groups[row["source"]] = max(groups.get(row["source"], 0.0), residual)
                continue
            reasons = []
            if error.max() > limit:
                reasons.append("absolute_error")
            if baseline:
                old = probe.evaluate(baseline)
                before = np.abs(old - probe.reference).max(axis=0)
                delta = error.max(axis=0) - before
                margin = (
                    row.get("max_increase", 0)
                    + row.get("max_regression_fraction", 0) * before
                )
                item.update(
                    baseline=old, max_increase=delta.max(), regression_margin=margin
                )
                if np.any(delta > margin):
                    reasons.append(
                        "forgetting" if probe.role == "guard" else "regression"
                    )
            if "min_eigenvalue" in row:
                spectrum = (
                    values
                    if probe.kind == "phonon"
                    else np.linalg.eigvalsh((values + values.swapaxes(-1, -2)) / 2)
                )
                item["minimum"] = spectrum.min()
                if spectrum.min() < row["min_eigenvalue"]:
                    reasons.append("stability_floor")
            item["reasons"] = reasons
        for probe, item in zip(self.probes, records):
            if probe.role == "calibration" or not self.coverage:
                continue
            groups = scores.get(probe.family, {})
            rank = ceil((len(groups) + 1) * self.coverage)
            item.update(calibration_groups=len(groups), rank=rank)
            if rank > len(groups):
                item["reasons"].append("insufficient_calibration")
                continue
            q = sorted(groups.values())[rank - 1]
            bound = item["model_std"] + q
            item.update(
                correction=q,
                error_bound=bound,
                covered=bool(np.all(abs(item["mean"] - item["reference"]) <= bound)),
            )
            if np.max(bound) > item["limit"]:
                item["reasons"].append("uncertainty")
        violations = [
            dict(probe=r["name"], reasons=r["reasons"])
            for r in records
            if r.get("reasons")
        ]
        return sanitize_for_json(
            dict(
                accepted=not violations,
                probes=records,
                coverage=self.coverage,
                violations=violations,
            )
        )


class PropertyAcquisition:
    """Greedy reduction in normalized property variance under a linear update."""

    def __init__(self, config):
        if (not isinstance(config, dict) or not {"probes", "noise"} <= config.keys()
                or config.keys() - {"probes", "noise", "costs", "cost_limit",
                                    "weights", "adaptive", "gain_policy", "priority"}):
            raise ValueError("property_acquisition needs probes and label noise")
        noise = config["noise"]
        if (
            not isinstance(noise, dict)
            or not noise
            or noise.keys() - {"energy", "force", "stress"}
            or not all(_number(x) and x > 0 for x in noise.values())
        ):
            raise ValueError("Provide positive energy, force or stress noise scales")
        self.noise = noise
        self.probes = _probes(config, False)
        names = {probe.name for probe in self.probes}
        self.priority = config.get("priority", "gain")
        if self.priority not in ("gain", "coverage"):
            raise ValueError("Use priority=gain or coverage")
        policy = config.get("gain_policy", {})
        if (not isinstance(policy, dict)
                or set(policy) - {"switch_after", "stop_after", "min_gain_per_cost",
                                  "reject_negative"}
                or policy and not config.get("adaptive")
                or not _number(policy.get("min_gain_per_cost", 0))
                or type(policy.get("reject_negative", False)) is not bool):
            raise ValueError("Use gain_policy with adaptive property acquisition")
        for key in ("switch_after", "stop_after"):
            if key in policy and (type(policy[key]) is not int or policy[key] < 1):
                raise ValueError(f"{key} must be a positive round count")
        self.costs = config.get("costs", {})
        self.weights = config.get("weights", {})
        self.limit = config.get("cost_limit")
        for mapping in (self.costs, self.weights):
            if not isinstance(mapping, dict) or not all(
                isinstance(k, str) and k and _number(v) and v > 0
                for k, v in mapping.items()
            ):
                raise ValueError("Require named positive costs and weights")
        if self.weights.keys() - names or type(config.get("adaptive", False)) is not bool:
            raise ValueError("Check probe weights and the adaptive flag")
        if "cost_limit" in config and (not _number(self.limit) or not self.limit):
            raise ValueError("Expected a positive per-round cost_limit")
        self.spent = 0.0
        self.information = {}
        self.gains = {}

    def initialize(self, models):
        ensemble = EnsemblePotential(models)
        count = len(models)
        self.spent = 0.0
        self.precision = np.eye(count)
        self.target = np.zeros_like(self.precision)
        self.information.clear()
        self.gains.clear()
        self.summary = {}
        self.initial_gains = {}
        for probe in self.probes:
            values = probe.evaluate(ensemble)
            x = values.reshape(count, -1)
            y = (x - x.mean(0)) / probe.row["scale"]
            # Each probe has equal weight regardless of tensor size.
            self.target += self.weights.get(probe.name, 1) * (y @ y.T) / x.size
            self.summary[probe.name] = sanitize_for_json(
                dict(
                    unit=probe.row["unit"],
                    values=values,
                    model_std=values.std(0),
                )
            )
        if not np.isfinite(self.target).all():
            raise ValueError("Nonfinite property covariance")

    def observe(self, key, energies, forces, stresses):
        # Whiten label columns by their assumed independent noise scales.
        # X has M committee rows. Work in M dimensions even for large cells.
        count, atoms = forces.shape[:2]
        data = {"force": forces, "stress": stresses, "energy": energies}
        info = np.zeros_like(self.precision)
        for name, sigma in self.noise.items():
            x = np.asarray(data[name], float).reshape(count, -1)
            if name == "stress":
                if x.shape[1] != 9:
                    raise ValueError(
                        "Property acquisition requires full stress tensors"
                    )
                # Count each symmetric component once, no engineering shear.
                x = x[:, [0, 4, 8, 5, 2, 1]]
            if name == "energy":
                x = x / atoms
            if not np.isfinite(x).all():
                raise ValueError(f"Missing or invalid {name} for property selection")
            x = (x - x.mean(0)) / sigma
            info += x @ x.T / count
        if not np.isfinite(info).all():
            raise ValueError("Nonfinite acquisition information")
        self.information[key] = info
        self.initial_gains[key] = self.score(key)

    def score(self, key):
        # Posterior covariance C=(I+sum X X^T/M)^-1. Trace reduction
        # estimates information from one additional complete labelled frame.
        before = np.linalg.solve(self.precision, self.target)
        after = np.linalg.solve(self.precision + self.information[key], self.target)
        return float(np.trace(before - after))

    def affordable(self, key):
        return self.limit is None or self.spent + self.costs.get(key, 1) <= self.limit

    def utility(self, key):
        # A tie delegates ranking to the existing coverage/distance criterion.
        if self.priority == "coverage":
            return 0.0
        return self.score(key) / self.costs.get(key, 1)

    def select(self, key):
        if not self.affordable(key):
            raise ValueError("Selection exceeds per-round label cost")
        self.spent += self.costs.get(key, 1)
        self.gains[key] = self.score(key)
        self.precision += self.information[key]
