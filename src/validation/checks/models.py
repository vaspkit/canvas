"""Observable checks for models. Inputs and outputs are JSON data."""

import numpy as np
from numpy import asarray as arr

from .pair import energy_rmse
from .registry import contract, discrete, identity, reduction


@identity(
    "history_values", "objective", "Incumbent scores from the blinded measurement table"
)
def compare_design(p, r):
    rows = [
        x
        for arm in r["arms"].values()
        for x in arm["history"]
        if x.get("value") is not None
    ]
    return [x["value"] for x in rows], [
        p["measurements"][x["best"]]["value"] for x in rows
    ]


@reduction(
    "scratch_delta",
    "response units",
    "Difference of from-scratch and fine-tuned holdout RMSE",
)
def compare_field_runs(p, r):
    return [x["scratch_delta"] for x in r["comparison"]], [
        p["runs"]["from_scratch"]["rmse"][k] - p["runs"]["fine_tuned"]["rmse"][k]
        for k in p["required"]
    ]


@discrete("excluded", "count", "All hits plus excluded searches must exhaust each run")
def compare_searches(p, r):
    return [x["excluded"] + sum(x["hits"]) for x in r], [
        len(x["searches"]) for x in p["runs"]
    ]


@contract("selected", "count", "Per-arm selection totals across disjoint strata")
def compare_selections(p, r):
    return [sum(x["selected"] for x in r[k]) for k in p["selections"]], [
        len(set(a)) for a in p["selections"].values()
    ]


@identity("improvement", "response units", "Baseline minus deletion holdout error")
def deletion_influence(p, r):
    return [x["improvement"] for x in r["impacts"]], [
        r["rmse"] - x["rmse"] for x in r["impacts"]
    ]


@identity(
    "student_energy_rmse", "eV", "Independent shifted LJ sum on held-out structures"
)
def distill_lj_pair(p, r):
    return r["student_reference"]["energy"], energy_rmse(p["test"], r["fit"]["params"])


@contract("species", "exact", "Parent header species union newly mapped species")
def extend_nep4(p, r):
    return int(
        set(r["species"]) == set(p["records"][0].split()[2:]) | set(p["parents"])
    ), 1


@reduction(
    "delta_pressure_ev_a3",
    "eV/angstrom^3",
    "Difference of mean coarse and reference pressures per state",
)
def fit_lj_beads(p, r):
    return [r["states"][k]["delta_pressure_ev_a3"] for k in p["tests"]], [
        np.diff(np.mean(x["pressure_ev_a3"], axis=1))[0] for x in p["tests"].values()
    ]


@identity("low_rmse", "eV", "Independent shifted LJ energy error of low-level holdout")
def fit_lj_levels(p, r):
    return r["low_rmse"]["energy"], energy_rmse(p["low_test"], r["low_params"])


@identity("holdout_rmse", "eV", "Independent shifted LJ energy error of fitted model")
def fit_lj_parameters(p, r):
    return r["holdout_rmse"]["energy"], energy_rmse(p["test"], r["fit"]["params"])


@identity(
    "restored_rmse", "eV", "Restore the baseline and per-element offsets on the holdout"
)
def fit_lj_residual(p, r):
    return r["restored_rmse"]["energy"], energy_rmse(
        p["test"], r["fit"]["params"], p["baseline"], p["reference_ev"]
    )


@reduction(
    "rmse",
    "property unit",
    "Pooled component error norm per head, domain, property and unit",
)
def holdout_errors(p, r):
    def rmse(metric):
        values = [
            (arr(x["prediction"]) - x["reference"]).ravel()
            for x in p["rows"]
            if all(metric[k] == x[k] for k in ("head", "domain", "property", "unit"))
        ]
        return np.sqrt(np.mean(np.concatenate(values) ** 2))

    return [x["rmse"] for x in r], [rmse(x) for x in r]


@contract(
    "available", "exact", "Energy, forces and stress flags from supplied frame fields"
)
def inspect_labels(p, r):
    return [
        [int(x[k]) for k in ("energy", "forces", "stress")] for x in r["available"]
    ], [
        [
            int(x["info"].get("energy") is not None),
            int(x["properties"].get("forces") is not None),
            int(x["info"].get("stress") is not None),
        ]
        for x in p["frames"]
    ]


@reduction(
    "observed_rate_s_inv",
    "1/s",
    "Sum unique discovered reference rates without duplicate hits",
)
def observed_rate_coverage(p, r):
    return [x["observed_rate_s_inv"] for x in r["searches"]], [
        sum(p["reference_rates"].get(k, 0) for k in set(p["discoveries"][x["seed"]]))
        for x in r["searches"]
    ]


@reduction("forces_ev_a", "eV/angstrom", "Largest absolute force component discrepancy")
def precision_difference(p, r):
    return r["forces_ev_a"], np.max(
        abs(arr(p["first"]["forces_ev_a"]) - p["second"]["forces_ev_a"])
    )


@identity("total", "loss", "Sum of weighted loss contributions")
def property_gradients(p, r):
    return r["total"], sum(r["terms"][k]["loss"] for k in p["labels"])


@identity(
    "profile_cost",
    "chi squared",
    "Weighted profile chi-square for unpenalized reverse Monte Carlo",
)
def reverse_monte_carlo(p, r):
    if r["energy_weight_per_ev"] != 0:
        raise ValueError("Check requires zero energy penalty")
    active = {t["source"] for t in p["targets"] if not t.get("held_out")}
    return [x["cost"] for x in r["candidates"]], [
        sum(q["chi2"] * q["weight"] for k, q in x["profiles"].items() if k in active)
        for x in r["candidates"]
    ]


@contract("labels_total", "count", "Cumulative label budget including rejected updates")
def review_updates(p, r):
    return [x["labels_total"] for x in r["history"]], np.cumsum(
        [x["costs"]["labels"] for x in [p["initial"], *p["updates"]]]
    )


@contract(
    "screening_order",
    "exact",
    "Preserve candidate identifiers under input-index permutation",
)
def screen_structures(p, r):
    return int(
        sorted((x["input_index"], x["candidate_id"]) for x in r)
        == list(enumerate(x["candidate_id"] for x in p["records"]))
    ), 1


@reduction("population_variance", "input unit squared", "Pair differences / M²")
def property_spread(p, r):
    x = arr(p["values"])
    return arr(r["model_std"])**2, sum(
        (a-b)**2 for i, a in enumerate(x) for b in x[:i]
    ) / len(x)**2


@reduction("signed_bias", "input unit", "Global signed mean of all model errors")
def holdout_risk(p, r):
    ref = np.mean([v - item["reference"] for item in p["records"]
                   for v in item["predictions"].values()])
    return sum(g["mean_bias"]*g["count"] for g in r["groups"])/len(p["records"]), ref
