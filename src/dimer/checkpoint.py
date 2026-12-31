"""Fixed-cell Dimer handoff with a Cartesian, basis-independent axis."""

import numpy as np

from canvas.free_energy.window_cache import transfer_hash, unpack_record
from canvas.io.checkpoint import _calculation_identity, sanitize_for_json
from canvas.potentials.empirical.lennard_jones import LennardJonesPotential

# The previous writer had the same FIRE and rotational state structure.
# Accept that exact engine fingerprint only for old, local NumPy records.
_PRE_TRANSFER_ENGINE = "8511ec350ab5c2de28b9f904acb58e1442275f86ccd0cd334dfa1aa85f8aeb09"


def dimer_contract(engine):
    """Bind the selected structure and resolved relaxation controls."""
    s, model = engine.initial_structure, engine.potential
    if type(model) is not LennardJonesPotential or engine.params["random_seed"] >= 2**64:
        return None
    potential = dict(backend="lennard_jones", epsilon_ev=model.epsilon,
                     sigma_angstrom=model.sigma, cutoff_angstrom=model.cutoff,
                     energy_shifted=True)
    if model.dtype != "float64":
        potential["dtype"] = model.dtype
    local = {"auto_plot", "output_prefix", "checkpoint_file", "resume_calc"}
    if engine.params.get("derivative_method") == "finite_difference":
        local.add("derivative_method")
    return sanitize_for_json({
        "schema": "canvas.dimer-1", "potential": potential,
        "controls": {k: v for k, v in engine.params.items() if k not in local},
        "lattice": s.lattice.reshape(-1).tolist(), "positions": s.cartesian_coords,
        "mask": s.selective_mask, "species": list(s.elements), "pbc": list(s.pbc),
    })


def pack_dimer(contract, basis, identity, rows, **step):
    """Preserve local fields and publish a 3N Cartesian unit vector, if active."""
    record = dict(calculation_identity=identity, rows=rows, **step)
    if contract is not None:
        if step:
            record["cartesian_axis"] = (basis @ step["n"]).tolist()
        record["transfer_sha256"] = transfer_hash(contract, record)
    return record


def restore_dimer(engine, saved, identity, contract):
    """Map a Cartesian axis through Bᵀ for orthonormal active columns B."""
    if ("payload" not in saved and "transfer_sha256" not in saved
            and saved.get("calculation_identity") != identity):
        identity = _calculation_identity([engine.initial_structure], engine.potential,
                                         engine.params, "DimerEngine",
                                         legacy_engine=_PRE_TRANSFER_ENGINE)
    state = unpack_record(saved, contract, identity)
    if "payload" not in saved:
        return state
    data = state["data"]
    if state["complete"]:
        data = {"rows": data["searches"]}
    active = "step" in data
    count = len(data["rows"])
    if count + int(active) > engine.params["starts"] or (
            state["complete"] and count != engine.params["starts"]):
        raise ValueError("Invalid Dimer search count")
    if active:
        axis = np.asarray(data["cartesian_axis"], float)
        x = np.asarray(data["xyz"], float)
        b = engine.basis
        if (x.shape != (len(engine.initial_structure), 3)
                or axis.shape != (b.shape[0],)
                or not 0 <= data["step"] <= engine.params["max_iters"]):
            raise ValueError("Invalid Dimer checkpoint dimensions")
        n = b.T @ axis
        if abs(np.linalg.norm(n) - 1) > 1e-10 or np.linalg.norm(b @ n - axis) > 1e-10:
            raise ValueError("Incompatible Dimer active subspace")
        data = dict(data, n=n.tolist(), x=x.ravel().tolist())
    return data
