"""Free-energy estimator inputs. Energies are per simulated system."""

from math import isfinite

from canvas.io.schema import ParamSpec

TASK_NAME = "free_energy"
TASK_DESCRIPTION = "TI, pinned crystals, FEP, BAR, MBAR and umbrella profiles"
TASK_ALIASES = ()
FREE_ENERGY_SPECS = [
    ParamSpec(
        key,
        value,
        type(value),
        section="FREE_ENERGY",
        description=help_text,
        is_path=key in ("output_prefix", "hill_checkpoint"),
    )
    for key, value, help_text in [
        (
            "estimator",
            "",
            "ti, frenkel_ladd, fep, bar, mbar, wham, umbrella, sample_umbrella, "
            "metadynamics, pimd, instanton, abf, fes, uncertainty or melting.",
        ),
        ("cv_samples", [], "Two-coordinate observations for fes."),
        ("periodic_axes", [], "Two booleans for full-period torsion axes."),
        ("log_weights", [], "Optional log weights by observation."),
        ("cycle_series_ev", [], "Ordered signed increment samples per cycle leg."),
        ("block_size", 1, "Adjacent observations per block."),
        ("bootstrap_replicates", 0, "Number of bootstrap draws, zero disables."),
        ("temperature_k", 0.0, "Common positive temperature in kelvin."),
        ("lambda_grid", [], "Strictly increasing couplings from zero to one."),
        ("derivatives_ev", [], "One ordered dU/dlambda series per coupling."),
        ("reference_thz", [], "Positive classical Einstein frequencies after pinning."),
        ("site_count", 0, "Equivalent sites for monatomic anchor release."),
        ("volume_a3", 0.0, "Full cell volume in cubic angstrom."),
        ("anchor_mass_amu", 0.0, "Pinned atom or ring coordinate mass in amu."),
        ("beads", 16, "Imaginary-time samples for pimd or instanton."),
        ("ring_dt_fs", .25, "Ring propagation step in fs."),
        ("ring_friction_fs_inv", .05, "Ring thermostat friction in 1/fs."),
        ("ring_burn_in", 1000, "Discarded initial ring steps."),
        ("size_series", [], "Other [N, F/N in eV] at fixed density and T."),
        ("gibbs_table", [], "Rows [K, solid G, liquid G] in eV/atom."),
        ("enthalpy_table", [], "Rows [K, liquid minus solid H] in eV/atom."),
        ("reference_delta_g", [], "First liquid minus solid G in eV/atom."),
        ("growth_rates", [], "Rows [K, solid growth rates ...] in m/s."),
        ("forward_ev", [], "B minus A energies in ensemble A."),
        ("reverse_ev", [], "A minus B energies in ensemble B."),
        ("energies_ev", [], "State by sample energies, grouped by source ensemble."),
        ("sample_counts", [], "Positive sample counts by source state."),
        ("windows", [], "Harmonic bias center, stiffness and samples per window."),
        ("wham_measure", "coordinate", "coordinate, radial_2d, radial_3d or angle."),
        ("bin_edges", [], "Increasing coordinate edges covering all windows."),
        (
            "potential_curve",
            [],
            "Ordered [coordinate, energy_ev] pairs for 1D sampling.",
        ),
        ("sampling_steps", 10000, "Production steps per window or adaptive walk."),
        ("sampling_seed", 0, "Nonnegative integer random seed."),
        ("proposal_width", 0.0, "Maximum MC displacement in coordinate units."),
        ("bias_factor", 0., "Zero for standard hills or gamma > 1 for well-tempered."),
        ("hill_checkpoint", "", "Optional bias and RNG checkpoint for a 1D walk."),
        ("resume_hills", False, "Restore a compatible metadynamics checkpoint."),
        ("hill_height_ev", 0.0, "Metadynamics Gaussian height in eV."),
        ("hill_width", 0.0, "Gaussian standard deviation in coordinate units."),
        ("bias_interval", 100, "Steps between bias updates."),
        ("output_prefix", "canvas", "Output path stem."),
    ]
]


def resolve_free_energy_params(params=None):
    """Check method-specific input presence before numerical analysis."""
    p = {s.name: (params or {}).get(s.name, s.default) for s in FREE_ENERGY_SPECS}
    if p["wham_measure"] not in ("coordinate", "radial_2d", "radial_3d", "angle"):
        raise ValueError("Unknown WHAM integration measure")
    if p["wham_measure"] != "coordinate" and p["estimator"] != "wham":
        raise ValueError("wham_measure applies only to WHAM")
    gamma = p["bias_factor"]
    if type(gamma) not in (int, float) or not isfinite(gamma) or gamma and gamma <= 1:
        raise ValueError("Use bias_factor = 0 or a finite value greater than one")
    if p["resume_hills"] and not p["hill_checkpoint"]:
        raise ValueError("Restoring hills requires hill_checkpoint")
    if (gamma or p["hill_checkpoint"]) and p["estimator"] != "metadynamics":
        raise ValueError("Hill controls require metadynamics")
    if p["estimator"] == "uncertainty" or p["bootstrap_replicates"]:
        from canvas.free_energy.uncertainty import validate_blocks

        validate_blocks(p)
        supported = ("wham", "fep", "bar", "mbar", "ti", "frenkel_ladd", "uncertainty")
        if p["estimator"] not in supported:
            raise ValueError(
                "Bootstrap supports TI, FEP, BAR, MBAR, WHAM or cycle increments."
            )
        if p["estimator"] == "uncertainty":
            if not p["cycle_series_ev"]:
                raise ValueError("Supply signed samples per leg in cycle_series_ev.")
            return p
    if p["estimator"] == "melting":
        return p
    t = p["temperature_k"]
    if type(t) not in (float, int) or not isfinite(t) or t <= 0:
        raise ValueError("Supply positive temperature_k in kelvin.")
    required = {
        "fes": ["bin_edges", "cv_samples"],
        "ti": ["lambda_grid", "derivatives_ev"],
        "frenkel_ladd": ["lambda_grid", "derivatives_ev", "reference_thz"],
        "fep": ["forward_ev"],
        "bar": ["forward_ev", "reverse_ev"],
        "mbar": ["energies_ev", "sample_counts"],
        "wham": ["windows", "bin_edges"],
        "umbrella": ["windows", "bin_edges"],
        "sample_umbrella": ["windows", "bin_edges", "potential_curve"],
        "metadynamics": ["bin_edges", "potential_curve"],
        "pimd": ["potential_curve"],
        "instanton": ["potential_curve"],
        "abf": ["bin_edges", "potential_curve"],
    }
    method = p["estimator"]
    if not isinstance(method, str) or method not in required:
        raise ValueError("Choose estimator from " + ", ".join(required))
    for name in required[method]:
        if not isinstance(p[name], list) or not p[name]:
            raise ValueError(f"{method} requires a nonempty list for {name}.")
    return p
