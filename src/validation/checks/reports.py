"""Observable checks for reports. Inputs and outputs are JSON data."""

import hashlib
import json
from collections import Counter

import numpy as np
from numpy import asarray as arr

from .registry import contract, reduction


@reduction(
    "scan_mean",
    "input units",
    "Arithmetic means of all metric replicates in scan order",
)
def assess_joint_scan(p, r):
    keys = sorted(p["points"][0]["samples"])
    return [[x["mean"] for x in r["metrics"][k]["rows"]] for k in keys], [
        [np.mean(x["samples"][k]) for x in p["points"]] for k in keys
    ]


@contract("source_sha256", "exact", "SHA-256 of the original UTF-8 SCF text")
def audit_scf(p, r):
    return int(r["source_sha256"] == hashlib.sha256(p["text"].encode()).hexdigest()), 1


@contract("force_calls", "count", "Chronological prefix within force budget")
def budget_fronts(p, r):
    calls = np.cumsum([x["force_calls"] for x in p["records"]])
    return r["force_calls"], max([0, *calls[calls <= p["force_budget"]]])


@contract(
    "matched_records",
    "exact",
    "Filter archive keys by all metadata and requested conditions",
)
def campaign_report(p, r):
    keys = set()
    for k, row in p["archive"]["records"].items():
        info = row["identity"]
        if all(
            v is None or info[x] == v
            for x, v in p.items()
            if x not in ("archive", "conditions")
        ) and all(
            info["conditions"].get(x) == v
            for x, v in (p.get("conditions") or {}).items()
        ):
            keys.add(k)
    return [r["matches"], int([x["key"] for x in r["records"]] == sorted(keys))], [
        len(keys),
        1,
    ]


@contract("added_nodes", "exact", "New node identities from graph set difference")
def compare_definitions(p, r):
    ids = {x["id"] for x in p["after"]["nodes"]}
    old = {x["id"] for x in p["before"]["nodes"]}
    return int(
        set(r["nodes"]) == ids
        and {k for k, x in r["nodes"].items() if x["added"]} == ids - old
    ), 1


@reduction(
    "maximum_absolute",
    lambda p: p["actual"]["unit"],
    "Infinity norm of the flattened difference",
)
def compare_physical_records(p, r):
    return r["maximum_absolute"], np.linalg.norm(
        (arr(p["actual"]["values"]) - p["reference"]["values"]).ravel(), ord=np.inf
    )


@contract(
    "mixed_reference", "exact", "Require two known matching reference and code fields"
)
def compare_settings(p, r):
    return int(r["mixed_reference"]), int(
        any(
            p["first"].get(k) is None or p["first"][k] != p["second"].get(k)
            for k in ("code", "energy_reference")
        )
    )


@contract(
    "comparison_verdict",
    "exact",
    "Independent nested verdict including exact discrete checks",
)
def cross_verify(p, r):
    x, y = arr(r["actual"]), arr(r["reference"])
    if x.shape != y.shape or not x.size or not np.isfinite([x, y]).all():
        raise ValueError("Invalid nested arrays")
    exact = r["evidence_type"] in ("discrete_check", "contract")
    mask = x != y if exact else abs(x - y) > p["atol"] + p["rtol"] * abs(y)
    bad = int(mask.sum())
    return [
        int(r["passed"]),
        int("outside_count" not in r["errors"] or r["errors"]["outside_count"] == bad),
    ], [int(bad == 0), 1]


@contract("undersampled", "exact", "Detect insufficient effective sample count")
def diagnose_run(p, r):
    samples = p.get("effective_samples")
    return int(any(x["kind"] == "undersampled" for x in r["issues"])), int(
        samples is not None and samples < p["minimum_samples"]
    )


@contract("missing", "exact", "All absent properties have an explanation and no value")
def phase_field_parameters(p, r):
    absent = set(p["required"]) - {x["property"] for x in p["records"]}
    return int(
        all(
            r["missing"].get(k) == "missing" and k not in r["parameters"]
            for k in absent
        )
        and set(p["required"]) <= set(r["missing"]) | set(r["parameters"])
    ), 1


@contract(
    "markdown",
    "exact",
    "Decode each JSON field and check the full observation sequence",
)
def research_report(p, r):
    lines = [
        x.split("`")[1] for x in r["markdown"].splitlines() if x.startswith("- **")
    ]
    keys = (
        "task",
        "observable",
        "value",
        "unit",
        "formula",
        "conditions",
        "error",
        "limitations",
        "evidence",
    )
    return [
        r["observations"],
        int(list(map(json.loads, lines)) == [x[k] for x in p["records"] for k in keys]),
    ], [len(p["records"]), 1]


@contract(
    "reviewed_ports",
    "exact",
    "Input atom count, cell and disjoint available or skipped port sets",
)
def review_properties(p, r):
    names = set(r["properties"])
    covered = names.union(r["skipped"])
    valid = (
        not names.intersection(r["skipped"]) and covered and set(p["ports"]) <= covered
    )
    return [
        r["structure"]["atom_count"],
        int(bool(valid)),
        int(np.array_equal(r["structure"]["lattice_a"], p["structure"]["lattice_a"])),
    ], [len(p["structure"]["elements"]), 1, 1]


@contract(
    "attempts", "count", "Count executed jobs and distinct successful archive receipts"
)
def run_campaign(p, r):
    return [r["attempts"], len(r["archive"]["records"])], [
        sum(j["executed"] for j in r["jobs"]),
        len(
            set((p.get("archive") or {}).get("records", {}))
            | {j["key"] for j in r["jobs"] if j["status"] == "completed"}
        ),
    ]


@contract("budget_used", "count", "Planned trial count matches consumed budget")
def scan_plan(p, r):
    return r["budget_used"], len(r["trials"])


@contract("verdict", "exact", "Recount all statuses and verify the aggregate verdict")
def verify_campaign(p, r):
    counts = Counter(x["status"] for x in r["checks"])
    return [r["total"], int(r["passed"]), int(r["counts"] == counts)], [
        len(r["checks"]),
        int(counts["passed"] == len(r["checks"]) > 0),
        1,
    ]


@contract(
    "reverse_barriers",
    "exact",
    "Exchange forward and reverse barriers for the paired saddle",
)
def verify_reverse_event(p, r):
    ok = all(
        abs(p["event"][k] - p["reverse"][v]) <= p.get("energy_tol_ev", 1e-6)
        for k, v in [("forward_eV", "reverse_eV"), ("reverse_eV", "forward_eV")]
    )
    return int(r), int(ok)
