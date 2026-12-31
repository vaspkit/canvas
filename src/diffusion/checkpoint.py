"""Portable exclusion-walk checkpoints with legacy NumPy PCG64 state."""

import numpy as np

from canvas.free_energy.window_cache import transfer_hash
from canvas.io.checkpoint import sanitize_for_json, validate_checkpoint_identity


def walk_contract(host, sites, params):
    """Bind site order, cell (Å) and every kinetic input per replica."""
    # The lower-level walker also accepts caller-built graphs and seeds larger
    # than a native uint64. Keep such records local to the original reader.
    if not params.get("hops") or params["random_seed"] >= 2**64:
        return None
    local = {"checkpoint_file", "output_prefix", "auto_plot", "resume_calc",
             "effective_thickness_angstrom", "master_equation"}
    return sanitize_for_json({
        "schema": "canvas.kmc-1",
        "controls": {k: v for k, v in params.items() if k not in local},
        "species": list(host.elements),
        "lattice": host.lattice.reshape(-1).tolist(),
        "fractional": host.frac_coords.tolist(),
        "pbc": [bool(axis) for axis in host.pbc],
        "mask": host.selective_mask.tolist(),
        "ordered_sites": sites.tolist(),
    })


def seal_walk(contract, record):
    """Hash 128-bit integers as exact decimal digits without changing the file."""
    if contract is not None:
        rng = record["rng"]
        words = {k: str(v) for k, v in rng["state"].items()}
        signed = {**record, "rng": {**rng, "state": words}}
        record["transfer_sha256"] = transfer_hash(contract, signed)
    return record


def restore_walk(saved, identity, contract, rng):
    """Restore zero-based occupations and event rows in seconds and Å."""
    digest = saved.pop("transfer_sha256", None)
    if "payload" not in saved:
        validate_checkpoint_identity(saved, identity)
        if digest is not None and seal_walk(contract, saved).get("transfer_sha256") != digest:
            raise ValueError("Corrupt or incompatible KMC state")
        rng.bit_generator.state = saved["rng"]
        return saved["positions"], saved["rows"]

    if (contract is None or not digest or transfer_hash(contract, saved) != digest
            or saved["payload"].get("format") != "reaction-1"):
        raise ValueError("Corrupt or incompatible KMC state")
    payload = saved["payload"]
    data = payload["data"]
    rows = data["events"]
    params = contract["controls"]
    if len(rows) > params["kmc_steps"] or (
            payload["complete"] and len(rows) != params["kmc_steps"]):
        raise ValueError("Inconsistent KMC checkpoint length")
    # One residence time and one categorical draw per event. Completed
    # reaction reports omit the two uint64 words and contain all events.
    rng.bit_generator.advance(2 * len(rows))
    words = list(divmod(rng.bit_generator.state["state"]["state"], 2**64))
    if not payload["complete"] and words != data["rng"]:
        raise ValueError("Incompatible PCG64 walk state")
    positions = [i - 1 for i in params["occupied"]]
    clock = 0.
    for row in rows:
        t, particle, site, *_ = row
        if (len(row) != 6 or t <= clock or type(particle) is not int
                or type(site) is not int or not 1 <= particle <= len(positions)
                or not 1 <= site <= len(contract["ordered_sites"])):
            raise ValueError("Invalid KMC checkpoint event")
        positions[particle - 1] = site - 1
        if len(set(positions)) != len(positions):
            raise ValueError("Checkpoint violates site exclusion")
        clock = t
    return positions, rows
