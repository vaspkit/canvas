"""Adaptive shadow inference during a locked task, isolated from driver forces."""

import numpy as np

from canvas.io.checkpoint import sanitize_for_json
from canvas.io.json_files import atomic_write
from canvas.md.neighborlist import neighbor_list


from .monitor import RiskPause
from .shadow import assess, trend

STRESS = {"stress_ev_a3", "pressure_std_ev_a3", "shear_ev_a3"}
DISAGREEMENT = STRESS | {"force_ev_a", "energy_ev_atom", "min_effective_rank"}


def validate_online(options, tasks, cell):
    """Resolve once before launching an isolated worker."""
    limits = {
        "strain",
        "min_distance_a",
        "temperature_k",
        "pressure_gpa",
        "environment",
        "drift",
        *DISAGREEMENT,
    }
    cfg = dict(
        interval=1, persistence=1, warning_ratio=0.75, cutoff_a=4.0, action="pause"
    )
    if (
        not isinstance(options, dict)
        or not options.keys() & limits
        or options.keys()
        - limits
        - cfg.keys()
        - {"reference", "drift_window", "workers", "plot", "portable", "reuse_evaluations"}
    ):
        raise ValueError("Specify online thresholds and supported monitoring options")
    cfg.update(options)
    if type(cfg.get("portable", False)) != bool:
        raise ValueError("Use boolean online.portable")
    reuse = cfg.get("reuse_evaluations", False)
    if type(reuse) is not bool or (reuse and not cfg.get("portable")):
        raise ValueError("Use boolean reuse_evaluations with portable monitoring")
    if reuse and not any(s["task"] not in ("md", "neb") for s in tasks):
        raise ValueError("Native checkpoints do not require force replay")
    if type(cfg.get("plot", False)) != bool:
        raise ValueError("Use boolean online.plot")
    if type(cfg.get("workers", 1)) != int or not 1 <= cfg.get("workers", 1) <= 64:
        raise ValueError("Use 1 to 64 independent committee workers")
    if "drift" in cfg or "drift_window" in cfg:
        if (
            "environment" not in cfg
            or "drift" not in cfg
            or type(cfg.get("drift_window")) != int
            or cfg["drift_window"] < 2
        ):
            raise ValueError("Pair drift with environment and drift_window >= 2")
    if STRESS & cfg.keys() and not all(cell.pbc):
        raise ValueError("Stress disagreement requires full periodicity")
    for k in ("interval", "persistence"):
        if type(cfg[k]) is not int or cfg[k] < 1:
            raise ValueError(f"online.{k} must be a positive integer")
    for k in cfg.keys() & (limits | {"cutoff_a", "warning_ratio"}):
        if type(cfg[k]) not in (int, float) or not 0 < cfg[k] < np.inf:
            raise ValueError(f"online.{k} must be positive and finite")
    if cfg["warning_ratio"] >= 1 or cfg["action"] not in ("warn", "pause"):
        raise ValueError("Require warning_ratio < 1 and action warn or pause")
    if ("environment" in cfg) != ("reference" in cfg) or cfg.get("environment", 0) > 1:
        raise ValueError("Pair environment threshold in (0,1] with an ExtXYZ reference")
    if cfg.get("min_distance_a", 0) > cfg["cutoff_a"]:
        raise ValueError("Neighbor cutoff must cover min_distance_a")
    if "pressure_gpa" in cfg and not all(cell.pbc):
        raise ValueError("Hydrostatic pressure requires 3D periodicity")
    if "strain" in cfg and not any(cell.pbc):
        raise ValueError("Cell strain requires periodic axes")
    thermal = {"temperature_k", "pressure_gpa"}
    if thermal & cfg.keys() and not any(t["task"] == "md" for t in tasks):
        raise ValueError("Temperature and pressure monitoring require an MD step")
    for step in tasks:
        if (step["task"] == "mc" and cfg.get("portable")
                and type(step["params"].get("random_seed")) is not int):
            raise ValueError("Portable MC replay requires an explicit random_seed")
        if (
            cfg.get("portable")
            and step["task"] not in ("md", "neb")
            and (step["params"].get("num_workers", 1) != 1)
        ):
            raise ValueError("Portable step replay requires an ordered serial scan")
        if step["task"] != "md" and not (limits - thermal) & cfg.keys():
            raise ValueError("Provide a nonthermal limit for each non-MD task")
        if step["params"].get("num_workers", 1) != 1 and step["task"] not in {
            "phonon",
            "soec",
            "toec",
            "neb",
        }:
            raise ValueError("Parallel screening requires ordered force submission")
        if step["params"].get("derivative_method") not in (
            None,
            "finite_difference",
        ) and step["task"] not in {"phonon", "neb"}:
            raise ValueError(
                "Automatic derivative screening needs an observed geometry"
            )
    return cfg


class OnlineMonitor:
    """Separate histories for each band image. Never integrate committee means."""

    def __init__(self, task, cell, models, policy, identity, detect=None):
        self.task, self.policy, self.identity = task, policy, identity
        self.committee = models if len(models) > 1 else None
        self.detect = detect
        self.basis = cell.lattice[np.asarray(cell.pbc, bool)].copy()
        self.states = {}
        self.events = []
        self.replayed = set()
        self.check_pressure = "pressure_gpa" in policy

    def checkpoint_settings(self, params, potential):
        return dict(params, online=self.identity)

    def observe(self, cell, step, **context):
        cfg = self.policy
        key = context.get("image_index", 0)
        state = self.states.setdefault(key, dict(due=0, streak={}, last=None))
        if (key, step) in self.replayed:
            self.replayed.remove((key, step))
            return
        hard, values = [], {}
        if self.task == "md":
            for name in ("temperature_k", "pressure_gpa"):
                if name in cfg:
                    value = float(context[name])
                    if not np.isfinite(value):
                        raise ValueError(f"Missing finite {name}")
                    values[name] = abs(value)
                    if abs(value) >= cfg[name]:
                        hard.append(name)
        if "strain" in cfg:
            # Row cells in angstrom. Nonzero singular values of B0^+ B
            # measure stretches of periodic vectors without vacuum axes.
            basis = cell.lattice[np.asarray(cell.pbc, bool)]
            stretches = np.linalg.svd(
                np.linalg.pinv(self.basis) @ basis, compute_uv=False
            )[: len(basis)]
            values["strain"] = float(np.max(abs(stretches - 1)))
            if values["strain"] >= cfg["strain"]:
                hard.append("strain")
        pairs = None
        if "min_distance_a" in cfg:
            pairs = neighbor_list("ijd", cell, cfg["cutoff_a"])
            if len(pairs[2]) and min(pairs[2]) <= cfg["min_distance_a"]:
                hard.append("min_distance_a")
        if not hard and step < state["due"]:
            return
        if pairs is None:
            pairs = neighbor_list("ijd", cell, cfg["cutoff_a"])
        i, j, distance = pairs
        if "checkpoint" in context:
            from pathlib import Path

            context["checkpoint"] = Path(context["checkpoint"]).name
        row = dict(step=int(step), context=context, measures=values)
        site = np.zeros(len(cell))
        if len(distance):
            row["minimum_a"] = float(min(distance))
            if "min_distance_a" in hard:
                site[int(i[np.argmin(distance)])] = np.inf
        if self.detect and not hard:
            domain = self.detect(cell)
            values["environment"] = domain["max_distance"]
            site = np.maximum(site, np.array(domain["distances"]) / cfg["environment"])
            if "drift" in cfg:
                shift = trend(state, values["environment"], cfg["drift_window"])
                if shift is not None:
                    values["drift"] = shift
        if self.committee and not hard:
            spread = assess(
                self.committee, cell, bool(STRESS & cfg.keys()), cfg.get("workers", 1)
            )
            if "stress_std_eV_A3" in spread:
                values.update(
                    stress_ev_a3=float(np.max(spread["stress_std_eV_A3"])),
                    pressure_std_ev_a3=spread["pressure_std_eV_A3"],
                    shear_ev_a3=spread["shear_std_eV_A3"],
                )
            if "min_effective_rank" in cfg:
                values["min_effective_rank"] = spread["effective_rank"]
            row["committee"] = spread
            values["force_ev_a"] = max(spread["force_std_eV_A"])
            values["energy_ev_atom"] = spread["energy_std_eV_atom"]
            if "force_ev_a" in cfg:
                site = np.maximum(
                    site, np.array(spread["force_std_eV_A"]) / cfg["force_ev_a"]
                )
        if site.max() > 0:
            index = int(site.argmax())
            row.update(site=index, neighbors=sorted(set(map(int, j[i == index]))))
        # Rate per step or evaluation in units of the user limit. A linear
        # forecast only increases sampling, never substitutes for data.
        soft = {
            k: values[k] / cfg[k]
            for k in sorted(values.keys() & cfg.keys())
            if k in {"environment", "drift", *DISAGREEMENT}
        }
        if "min_effective_rank" in soft:
            rank = soft["min_effective_rank"]
            soft["min_effective_rank"] = (
                1.0 / rank if 0 < rank < 1 else (1.0 if not rank else 0.0)
            )
        ratio = max(0.0, max(soft.values(), default=0.0))
        previous = state["last"]
        slope = 0.0
        if previous and step > previous[0]:
            slope = (ratio - previous[1]) / (step - previous[0])
        state["last"] = (step, ratio)
        state["streak"] = {
            k: state["streak"].get(k, 0) + 1 for k, v in soft.items() if v >= 1
        }
        triggers = hard + sorted(
            k for k, n in state["streak"].items() if n >= cfg["persistence"]
        )
        near = ratio >= cfg["warning_ratio"] or ratio + slope * cfg["interval"] >= 1
        state["due"] = int(step) + (1 if near or hard else cfg["interval"])
        row.update(
            triggers=triggers,
            streak=state["streak"],
            ratio=ratio,
            slope=slope,
            next_check=state["due"],
        )
        self.events.append(row)
        snapshot = dict(
            task=self.task,
            model_identity=self.identity,
            atom_ids=np.asarray(
                cell.site_properties.get("id", np.arange(len(cell)))
            ).tolist(),
            elements=list(cell.elements),
            lattice_a=cell.lattice.tolist(),
            frac_coords=cell.frac_coords.tolist(),
            mass_amu=np.asarray(cell.masses).tolist(),
            selective_mask=cell.selective_mask.tolist(),
            pbc=list(map(bool, cell.pbc)),
            **row,
        )
        if triggers:
            atomic_write(
                f"risks/alert-{len(self.events)}.json", sanitize_for_json(snapshot)
            )
            if cfg["action"] == "pause":
                raise RiskPause(f"Online {self.task} risk at {step}: {triggers}")
        elif not state["streak"]:
            atomic_write(f"screened-{key}.json", sanitize_for_json(snapshot))
