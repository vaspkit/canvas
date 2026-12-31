"""Label-preserving fixed-cell basins and explicitly directed saddle channels."""

import math

import numpy as np

from .rates import paired_rates, total_rate
from .search import match_residual


def _state(minimum):
    return dict(minimum, history=[], outgoing=[], valid_hits=0, repeats=0,
                unresolved=0, stop="unsearched")


def new_catalog(initial):
    """The run identity fixes cell, atom labels, masses, constraints and model."""
    return dict(version=0, states={"s0": _state(initial)}, channels={},
                revisions=[])


def exits(catalog, key):
    return [catalog["channels"][k] for k in catalog["states"][key]["outgoing"]]


def _size(delta):
    return np.linalg.norm(delta, axis=1).max()


def _match(catalog, candidate, structure, active, params):
    """Align allowed rigid shifts only. Atom order and integer images survive.

    Return the label and the small Cartesian residual to subtract from the
    candidate. Removing the full raw difference would erase lattice winding.
    Multiple matching representatives are deliberately not merged.
    """
    matches = []
    for key, state in catalog["states"].items():
        if abs(state["energy_eV"] - candidate["energy_eV"]) > params["energy_tol"]:
            continue
        delta = np.subtract(candidate["xyz"], state["xyz"])
        residual, distance = match_residual(
            delta, structure, active, params["position_tol"]
        )
        if distance <= params["position_tol"]:
            matches.append((key, residual))
    if len(matches) == 1:
        return matches[0]
    return "s" + str(len(catalog["states"])), np.zeros_like(candidate["xyz"])


def _insert(catalog, key, hit, structure, active, params, events):
    source = catalog["states"][key]
    saddle = hit["saddle"]
    candidate = hit["target"]
    if saddle["status"] != "first_order" or candidate["status"] != "minimum":
        raise ValueError("A transition needs one saddle and two minima")
    target_id, correction = _match(catalog, candidate, structure, active, params)
    target = catalog["states"].get(target_id, candidate)
    # Connect exact representatives to prevent residual relaxation drift after
    # repeated visits. The difference is still an *unwrapped* (N, 3) jump in Å.
    jump = np.asarray(hit["displacement_A"]) - correction
    apex = np.asarray(hit["saddle_displacement_A"])
    tol = params["position_tol"]
    if not (np.isfinite(jump).all() and np.isfinite(apex).all()):
        raise ValueError("Invalid transition coordinates")
    if target_id == key and _size(jump) <= tol:
        raise ValueError("Return to same labelled image")
    if np.any(np.abs(jump[~active]) > tol) or np.any(np.abs(apex[~active]) > tol):
        raise ValueError("Transition displaced constrained components")
    # An explicit energy window must preserve reversible pairs. Check both
    # barriers against stored basin energies, never a rounded printed value.
    limit = params.get("max_barrier_ev")
    if limit is not None:
        barriers = [saddle["energy_eV"] - v["energy_eV"] for v in (source, target)]
        if not all(math.isfinite(b) and b > params["energy_tol"] for b in barriers):
            raise ValueError("Nonpositive or unresolved activation barrier")
        if max(barriers) > limit:
            return dict(status="outside_barrier_window", barrier_ev=barriers[0],
                        reverse_barrier_ev=barriers[1], max_barrier_ev=limit,
                        reason="Pair outside requested barrier window"), False
    pair = paired_rates(source, target, saddle, params)
    for edge in exits(catalog, key):
        if (edge["target"] == target_id
                and abs(edge["barrier_ev"] - pair[0]["barrier_ev"])
                <= params["energy_tol"]
                and _size(jump - edge["displacement"]) <= tol
                and _size(apex - edge["saddle_displacement_A"]) <= tol):
            edge["hits"] += 1
            return edge, False
        if (params.get("branch_angle_deg") is not None
                and _size(apex - edge["saddle_displacement_A"]) <= tol
                and abs(edge["barrier_ev"] - pair[0]["barrier_ev"])
                <= params["energy_tol"]):
            raise ValueError("One saddle has conflicting source-connected paths")
    # Integer lattice shift between the destination label and the endpoint.
    delta = np.asarray(source["xyz"]) + jump - target["xyz"]
    images = np.rint(delta @ np.linalg.inv(structure.lattice)).astype(int)
    if (images[:, ~np.asarray(structure.pbc, bool)].any()
            or _size(images @ structure.lattice - delta) > tol):
        raise ValueError("Cannot reconstruct labelled image shift")
    catalog["version"] += 1
    version = catalog["version"]
    if target_id not in catalog["states"]:
        catalog["states"][target_id] = _state(candidate)
    keys = [key, target_id]
    ids = [f"c{len(catalog['channels']) + i}" for i in range(2)]
    for i, origin in enumerate(keys):
        # A reverse edge starts at the product, so the saddle offset changes
        # from S-A to S-B. A winding self-loop has two distinct directions.
        state = catalog["states"][origin]
        sign = 1 if i == 0 else -1
        offset = apex - i * jump
        geom = (np.asarray(state["xyz"]) + offset).tolist()
        edge = dict(
            pair[i], id=ids[i], reverse=ids[1-i], version=version,
            source=origin, target=keys[1-i], hits=1-i,
            saddle=dict(saddle, xyz=geom), saddle_displacement_A=offset.tolist(),
            displacement=(sign * jump).tolist(), image_shift=(sign * images).tolist(),
            participants=np.flatnonzero(np.linalg.norm(jump, axis=1) > tol).tolist(),
        )
        catalog["channels"][ids[i]] = edge
        state["outgoing"].append(ids[i])
        state.update(repeats=0, stop="new_exit")
        affected = [e["step"] for e in events if e["source"] == origin]
        if affected:
            catalog["revisions"].append(dict(
                state=origin, version=version, added=ids[i],
                affected_steps=affected,
            ))
    return catalog["channels"][ids[0]], True


def record_attempt(catalog, key, hit, structure, active, params, events=()):
    """Commit a numbered trial. Failed searches cost budget, never clock time."""
    state = catalog["states"][key]
    if hit["attempt"] != len(state["history"]):
        raise ValueError("Out-of-order AKMC attempt")
    row = {k: v for k, v in hit.items() if k not in ("target", "saddle")}
    before = total_rate(exits(catalog, key))
    if hit["status"] == "connected":
        try:
            edge, new = _insert(catalog, key, hit, structure, active, params, events)
        except (ArithmeticError, ValueError) as exc:
            state["unresolved"] += 1
            row.update(status="rate_invalid", reason=str(exc))
        else:
            if edge.get("status") == "outside_barrier_window":
                row.update(edge)
            else:
                state["valid_hits"] += 1
                if new:
                    state["repeats"] = 0
                elif "periodic_axis" not in row:
                    state["repeats"] += 1
                row.update(channel=edge["id"], new=new)
    total = total_rate(exits(catalog, key))
    row.update(version=catalog["version"], total_rate=total,
               unique=len(state["outgoing"]), valid_hits=state["valid_hits"],
               repeats=state["repeats"], unresolved=state["unresolved"],
               added_rate_fraction=(total - before) / total if total else 0.)
    state["history"].append(row)
    state["stop"] = search_status(state, active, params)
    return row


def search_diagnostics(state, active):
    """Describe local evidence, not a probability of physical completeness.

    R counts verified repeat hits since the last graph addition at this
    state. A reverse insertion from another state also resets R. Failures
    and excluded barriers do not constitute successful proposals.
    """
    repeats = state["repeats"]
    centers = np.flatnonzero(active.any(axis=1))
    counts = {int(i): 0 for i in centers}
    sampled = set()
    hits = 0
    excluded = 0
    for row in reversed(state["history"]):
        if row["status"] == "outside_barrier_window":
            excluded += 1
        if row["status"] == "connected":
            sampled.add(row["channel"])
            if hits < repeats and "periodic_axis" not in row:
                counts[row["center"]] += 1
                hits += 1

    # For each center use its first m verified repeats, m = minimum count.
    # For a fixed catalog, P(no new exit) = product_i (1-p_i)^m
    # <= (1-mean(p_i))^(m*N) by AM-GM. Allocate 0.05/[j(j+1)m(m+1)]
    # to look m in epoch j. Both series telescope to one, so repeated
    # looks and new exits are covered. Outgoing counts increase strictly
    # across epochs, including a winding pair added in one operation.
    # This per-basin bound assumes independent, stationary proposals per
    # center conditional on passing verification and the barrier window.
    m = min(counts.values(), default=0)
    j = len(state["outgoing"])
    upper = 1.
    if j and m:
        alpha = .05 / (j*(j+1)*m*(m+1))
        upper = -math.expm1(math.log(alpha) / (len(counts)*m))
    return dict(
        periodic_attempts=sum("periodic_axis" in h for h in state["history"]),
        split_attempts=[h["attempt"] for h in state["history"]
                        if h.get("bifurcation")],
        recovered_attempts=[h["attempt"] for h in state["history"]
                            if h.get("selected_direction")
                            and h["status"] == "connected"],
        repeat_score=max(0., 1.-1./max(1, repeats)),
        repeat_hits_by_center={str(i): n for i, n in counts.items()},
        balanced_repeats=m, unseen_hit_upper_95=upper,
        unconfirmed_reverse=[k for k in state["outgoing"] if k not in sampled],
        excluded_attempts=excluded,
        unsuccessful_attempts=len(state["history"]) - state["valid_hits"] - excluded,
    )


def search_status(state, active, params):
    """Empirical repeat window, never a completeness probability."""
    if state["unresolved"]:
        return "rate_invalid"
    history = state["history"]
    centers = {h["center"] for h in history if "periodic_axis" not in h}
    if (state["outgoing"] and state["valid_hits"] >= params["min_searches"]
            and state["repeats"] >= params["repeat_window"]
            and set(np.flatnonzero(active.any(axis=1))) <= centers):
        threshold = params.get("search_confidence")
        if threshold is None:
            return "repeat_window_met"
        info = search_diagnostics(state, active)
        if info["repeat_score"] >= threshold and info["balanced_repeats"]:
            return "repeat_window_met"
    if len(history) >= params["max_searches"]:
        return "search_incomplete" if state["outgoing"] else "no_verified_event"
    return "searching"
