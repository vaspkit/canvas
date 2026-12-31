"""Verify portable, fixed-cell BAOAB records without changing native identities."""

import hashlib
import math
import struct

import numpy as np

from canvas.constants import AMU_TO_EV_FS2_PER_ANG2
from canvas.io.checkpoint import sanitize_for_json, validate_checkpoint_identity
from canvas.potentials.empirical.lennard_jones import LennardJonesPotential


def _encode(digest, item):
    """Match reaction/restart.cpp independently of JSON decimal formatting."""
    put = digest.update
    if isinstance(item, dict):
        put(struct.pack(">cQ", b"o", len(item)))
        for key in sorted(item):
            _encode(digest, key)
            _encode(digest, item[key])
    elif isinstance(item, list):
        put(struct.pack(">cQ", b"a", len(item)))
        for value in item:
            _encode(digest, value)
    elif isinstance(item, str):
        data = item.encode("utf-8")
        put(struct.pack(">cQ", b"s", len(data)) + data)
    elif isinstance(item, bool):
        put(b"t" if item else b"f")
    elif item is None:
        put(b"n")
    elif isinstance(item, int) and item > 2**53:
        # Never convert the two uint64 words of the PCG64 state to float.
        put(struct.pack(">cQ", b"u", item))
    elif isinstance(item, (int, float)) and math.isfinite(item):
        put(struct.pack(">cd", b"d", item))
    else:
        raise ValueError("Invalid sampler checkpoint value")


def transfer_hash(contract, record):
    """Bind the complete donor record, including its native key and checksum."""
    digest = hashlib.sha256()
    _encode(digest, contract)
    _encode(digest, record)
    return digest.hexdigest()


def sampling_contract(structure, potential, p):
    """Identify a deterministic stream, with Cartesian positions in angstroms."""
    if type(potential) is not LennardJonesPotential:
        return None
    lj = dict(backend="lennard_jones", epsilon_ev=potential.epsilon,
              sigma_angstrom=potential.sigma, cutoff_angstrom=potential.cutoff,
              energy_shifted=True)
    if potential.dtype != "float64":
        lj["dtype"] = potential.dtype
    spec = {
        "schema": "canvas.baoab-1", "potential": lj, "method": p["method"],
        "species": list(structure.elements),
        "lattice": np.asarray(structure.lattice).reshape(-1).tolist(),
        "positions": structure.cartesian_coords.tolist(),
        "pbc": [bool(x) for x in structure.pbc],
        "masses": np.asarray(structure.masses).tolist(),
    }
    for key in ("temperature_k", "timestep_fs", "friction_per_fs",
                "sampling_seed", "equilibration_steps", "sampling_steps"):
        spec[key] = p[key]
    spec["bin_edges"] = p.get("bin_edges", [])
    if p["method"] in ("ti", "umbrella"):
        spec.update(cv_atoms=p.get("cv_atoms", []),
                    spring_ev_a2=p.get("spring_ev_a2", 0),
                    block_size=p.get("block_size", 1),
                    bootstrap_replicates=p.get("bootstrap_replicates", 0))
    else:
        for key in ("collective_variables", "hill_widths", "hill_height_ev",
                    "bias_interval"):
            spec[key] = p[key]
        if p["method"] == "well_tempered":
            spec["bias_factor"] = p["bias_factor"]
    return sanitize_for_json(spec)


def _contract(job):
    structure, potential, p, state, _, index = job
    spec = sampling_contract(structure, potential, p)
    if spec is not None:
        spec.update(index=index, state=sanitize_for_json(state))
    return spec


def seal_window(job, data):
    """Use the stream index and state rather than the worker count or grid size."""
    spec = _contract(job)
    if spec is not None:
        data["transfer_sha256"] = transfer_hash(spec, data)


def unpack_record(saved, contract, identity):
    """Validate both the native identity and any portable integrity record."""
    record = saved.copy()
    seal = record.pop("transfer_sha256", None)
    if "payload" not in record:
        validate_checkpoint_identity(record, identity)
        if seal is not None and seal != transfer_hash(contract, record):
            raise ValueError("Corrupt sampling checkpoint")
        return record
    if contract is not None and "transfer_positions" in record:
        # An unconverted Cartesian POSCAR can differ from read_poscar() by
        # one ULP. Verify its exact round trip through the row lattice in Å
        # and keep the original binary64 values for validating the digest.
        xyz = np.asarray(record["transfer_positions"], dtype=float)
        if xyz.shape != (len(contract["species"]), 3) or not np.isfinite(xyz).all():
            raise ValueError("Invalid checkpoint positions")
        if not np.array_equal(xyz, contract["positions"]):
            cell = np.asarray(contract["lattice"]).reshape(3, 3)
            frac = np.linalg.solve(cell.T, xyz.T).T
            if not np.array_equal(frac @ cell, contract["positions"]):
                raise ValueError("Incompatible sampling positions")
        contract = dict(contract, positions=xyz.tolist())
    if contract is None or seal is None or seal != transfer_hash(contract, record):
        raise ValueError("Corrupt or incompatible sampling checkpoint")
    payload = record["payload"]
    if (payload.get("format") != "reaction-1"
            or type(payload.get("complete")) is not bool
            or not isinstance(payload.get("data"), dict)):
        raise ValueError("Invalid sampling checkpoint envelope")
    return payload


def read_window(job, saved, identity):
    """Check one complete series. TI requires its anchor mass in two units."""
    record = unpack_record(saved, _contract(job), identity)
    if "payload" not in saved:
        return record
    if not record["complete"]:
        raise ValueError("Incomplete window")
    data = record["data"].copy()
    if job[2]["method"] == "ti":
        mass = float(job[0].masses[0])
        data.update(mass_amu=mass, mass=mass * AMU_TO_EV_FS2_PER_ANG2)
    return data
