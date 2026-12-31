"""Transactional AKMC journal. Only the root checkpoint commits a step."""

import hashlib
import json
from pathlib import Path

from canvas.io.checkpoint import (
    _calculation_identity, atomic_dump_json, calculation_identity, sanitize_for_json,
)

_LIMITS = ("kmc_steps", "max_searches", "max_time_s")
_RUNTIME = {
    "cpu_threads", "num_workers", "inference_batch", "parallel_backend",
    "auto_plot", "lags_s",
}


def _digest(data):
    payload = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def identity(structure, potential, params, active, atom_ids):
    """Freeze scientific inputs, including site IDs and the actual loaded model."""
    config = {k: v for k, v in params.items() if k not in _LIMITS + tuple(_RUNTIME)}
    config.update(active=active, masses=structure.masses, atom_ids=atom_ids)
    config["kernels"] = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("rates.py", "search.py", "catalog.py", "branches.py")
    }
    return calculation_identity([structure], potential, config, "AKMCEngine")


def _pre_branch_params(params):
    return {k: v for k, v in params.items()
            if k not in ("branch_angle_deg", "periodic_seeds")}


def _coverage_identity(structure, potential, params, active, atom_ids):
    """Reconstruct the exact pre-branch checkpoint with its coverage controls."""
    if params.get("branch_angle_deg") is not None or params.get("periodic_seeds"):
        return None
    config = {k: v for k, v in _pre_branch_params(params).items()
              if k not in _LIMITS + tuple(_RUNTIME)}
    config.update(active=active, masses=structure.masses, atom_ids=atom_ids)
    config["kernels"] = {
        "rates.py": hashlib.sha256(Path(__file__).with_name("rates.py")
                                   .read_bytes()).hexdigest(),
        "catalog.py":
            "aec2136580a3dc613ce0a1027cec1bcc0b549e40f517ad4aa8628468500becca",
        "search.py":
            "fe05ae98bb1704f70be214f92a73df710fb268349d5dd63be2a9ce0c93468c3f",
    }
    engine = "9e429b65f1d9e715f95d1f4d05e034fd635d6898d5ce92a4f11bdd357d85fae5"
    return _calculation_identity([structure], potential, config, "AKMCEngine", engine)


def previous_identity(structure, potential, params, active, atom_ids):
    """Allow only the known 1.1.0 kernel trio under unchanged legacy controls."""
    if params.get("branch_angle_deg") is not None or params.get("periodic_seeds"):
        return None
    params = _pre_branch_params(params)
    if (params.get("verify_connectivity") or params.get("max_barrier_ev") is not None
            or params.get("search_confidence") is not None):
        return None
    # The old search, catalog and engine predate the optional checks.
    # Recompute every other component, including the actual model and rates.
    ignore = _LIMITS + tuple(_RUNTIME) + (
        "verify_connectivity", "max_barrier_ev", "search_confidence",
    )
    config = {k: v for k, v in params.items() if k not in ignore}
    config.update(active=active, masses=structure.masses, atom_ids=atom_ids)
    config["kernels"] = {
        "rates.py": hashlib.sha256(Path(__file__).with_name("rates.py")
                                   .read_bytes()).hexdigest(),
        "catalog.py":
            "049ae1f75a7e8f042c1967f740b7cf160d5de573803dfe87d8862b7785152fae",
        "search.py":
            "c69e8668acb4dbfe09bb0e3ba5060c7940d7dbacffc35fb997e84f3dd44d83ef",
    }
    engine = "b0dc006fb602239bd6e1190b4068f33f5eedb1a279c3c53ff3059fbfee4f41da"
    return _calculation_identity([structure], potential, config, "AKMCEngine", engine)


class Journal:
    """Immutable catalog snapshots and a backward chain of committed jumps.

    An interrupted write may leave unreferenced objects. Resume follows only
    checksummed links, never the newest file or the human-readable outputs.
    """

    def __init__(self, params, fingerprint):
        path = Path(params["checkpoint_file"]).expanduser()
        self.path = (Path(params["output_dir"]).expanduser() / path).resolve()
        self.folder = self.path.parent / (self.path.name + ".akmc")
        self.identity = fingerprint
        self.previous_identity = None
        self.coverage_identity = None
        self.limits = {k: params[k] for k in _LIMITS}

    def _put(self, data):
        data = sanitize_for_json(data)
        key = _digest(data)
        dest = self.folder / (key + ".json")
        if dest.exists():
            self._read(key)
        else:
            atomic_dump_json(data, dest)
        return key

    def _read(self, key):
        data = json.loads((self.folder / (key + ".json")).read_text())
        if _digest(data) != key:
            raise ValueError("Corrupt AKMC journal object")
        return data

    def open(self, resume, rng):
        if not resume:
            if self.path.exists():
                raise FileExistsError(f"AKMC checkpoint exists: {self.path}")
            state = dict(identity=self.identity, schema=1, current="s0", step=0,
                         time_s=0., head=None, catalog=None, pending=None,
                         status="initial", budgets=[self.limits], extra_calls=0)
            self.commit(state, rng)
            return state, None, []
        state = json.loads(self.path.read_text())
        integrity = state.pop("checksum", None)
        if integrity != _digest(state) or state.get("schema") != 1:
            raise ValueError("AKMC checkpoint identity or integrity mismatch")
        if state.get("identity") != self.identity:
            old_id = state.get("identity")
            allowed = (self.previous_identity, self.coverage_identity)
            if not old_id or old_id not in allowed:
                raise ValueError("AKMC checkpoint identity or integrity mismatch")
            state.update(previous_identity=old_id,
                         identity=self.identity)
        old = state["budgets"][-1]
        if self.limits != old:
            for key, value in self.limits.items():
                if old[key] is not None and value is not None and value < old[key]:
                    raise ValueError(f"Cannot decrease {key} during AKMC resume")
            if (self.limits["max_time_s"] is not None
                    and self.limits["max_time_s"] < state["time_s"]):
                raise ValueError("Time horizon precedes a committed jump")
            state["budgets"].append(self.limits)
        rng.bit_generator.state = state["rng"]
        catalog = self._read(state["catalog"]) if state["catalog"] else None
        events = []
        head = state["head"]
        while head:
            node = self._read(head)
            events.append(node["event"])
            head = node["previous"]
        if len(events) != state["step"]:
            raise ValueError("AKMC event count mismatch")
        return state, catalog, events[::-1]

    def commit(self, state, rng, *, catalog=None, event=None):
        """Write data before the pointer, preserving the last valid draw."""
        if catalog is not None:
            state["catalog"] = self._put(catalog)
        if event is not None:
            state["head"] = self._put(dict(previous=state["head"], event=event,
                                           catalog=state["catalog"]))
        state["rng"] = rng.bit_generator.state
        payload = sanitize_for_json(state)
        atomic_dump_json(dict(payload, checksum=_digest(payload)), self.path)
