"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.mc.schema
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL SPECIFICATIONS:
================================================================================
1. Autonomous Discovery Metadata:
   - Exports TASK_NAME and TASK_DESCRIPTION for dynamic CLI reflection.

2. Canonical Two-Word Parameter Conventions & Precondition Contracts:
   - Standardizes on cooling_schedule, initial_temperature_k, temperature_k,
     total_steps, force_tol, random_seed, print_interval, traj_interval,
     kmc_mode, attempt_frequency, base_barrier, bep_alpha, max_time_s, etc.
   - Categorizes parameters into 8 logical physical sub-domains with explicit
     activation conditions ('Active only when ...') directly in descriptions.

3. Stochastic Sampling & Dynamics Paradigms:
   - Canonical Lattice Monte Carlo (Metropolis-Hastings swap trials).
   - Simulated Annealing (Geometric exponential, linear, or isothermal schedules).
   - Parallel Tempering (Replica Exchange Monte Carlo / REMC).
   - Real-Space Lattice Genetic Algorithm (GA with cut-and-splice crossovers).
   - Semi-Grand Canonical Monte Carlo (SGCMC transmutation moves).
   - Kinetic Monte Carlo (BKL / Gillespie vacancy & exchange diffusion).
   - Multi-Shell Warren-Cowley Short-Range Order (WC-SRO) tensor evaluations.
   - Wang-Landau Density of States (DOS) flat-histogram sampling.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from canvas.io.schema import (
    ParamSpec,
    specs_to_aliases,
    specs_to_defaults,
)

# Autonomous discovery metadata for dynamic CLI catalog reflection
TASK_NAME: str = "mc"
TASK_ALIASES = ('monte_carlo', 'anneal', 'annealing', 'lmc')
TASK_DESCRIPTION: str = "Monte Carlo, Simulated Annealing, SGCMC, GCMC, & Kinetic Monte Carlo (KMC)"

# ==============================================================================
# Canonical Parameter Specifications for Canvas Monte Carlo
# ==============================================================================

MC_SPECS: List[ParamSpec] = [
    # --------------------------------------------------------------------------
    # Category 1: Thermal Schedules & Core Annealing Controls
    # --------------------------------------------------------------------------
    ParamSpec(
        name="output_prefix",
        default="mc",
        type=str,
        aliases=("prefix",),
        section="MC",
        category="1. Thermal Schedules & Core Annealing Controls",
        description="Prefix prepended to generated trajectories, movie files, plots, and reports.",
        is_path=True,
    ),
    ParamSpec(
        name="cooling_schedule",
        default="exponential",
        type=str,
        choices=["exponential", "linear", "isothermal"],
        aliases=("schedule", "cooling_scheme", "cooling_type"),
        section="MC",
        category="1. Thermal Schedules & Core Annealing Controls",
        description="Temperature scheduling scheme: 'exponential' (geometric), 'linear', or 'isothermal'.",
    ),
    ParamSpec(
        name="initial_temperature_k",
        default=1500.0,
        type=float,
        aliases=("initial_temp", "init_temp", "t_init", "t_start", "t_high"),
        section="MC",
        category="1. Thermal Schedules & Core Annealing Controls",
        description="Initial annealing temperature in Kelvin. [Active only when cooling_schedule in ('exponential', 'linear')].",
    ),
    ParamSpec(
        name="temperature_k",
        default=300.0,
        type=float,
        aliases=(
            "temperature",
            "temp",
            "t",
            "target_temperature",
            "target_t",
            "final_temp",
            "final_temperature_k",
            "t_final",
            "t_low",
        ),
        section="MC",
        category="1. Thermal Schedules & Core Annealing Controls",
        description="Target simulation temperature (final T for simulated annealing, constant T for isothermal MC and KMC).",
    ),
    ParamSpec(
        name="total_steps",
        default=5000,
        type=int,
        aliases=("steps", "n_steps", "max_steps", "nsteps", "num_steps"),
        section="MC",
        category="1. Thermal Schedules & Core Annealing Controls",
        description="Total number of Monte Carlo trial swap iterations or KMC transition events to perform.",
    ),

    # --------------------------------------------------------------------------
    # Category 2: Swap Kinetics & Local Coordinate Relaxation
    # --------------------------------------------------------------------------
    ParamSpec(
        name="swap_mode",
        default="hybrid",
        type=str,
        choices=["random", "neighbor", "hybrid"],
        aliases=("mode", "swap_scheme", "move_type"),
        section="MC",
        category="2. Swap Kinetics & Coordinate Relaxation",
        description="Site exchange trial strategy: 'random' (global), 'neighbor' (Kawasaki local), or 'hybrid'.",
    ),
    ParamSpec(
        name="hybrid_ratio",
        default=0.20,
        type=float,
        aliases=("hybrid_prob", "nonlocal_ratio", "global_swap_ratio"),
        section="MC",
        category="2. Swap Kinetics & Coordinate Relaxation",
        description="Probability fraction of non-local global swaps attempted. [Active only when swap_mode='hybrid'].",
    ),
    ParamSpec(
        name="neighbor_cutoff",
        default=3.2,
        type=float,
        aliases=("cutoff", "rcut"),
        section="MC",
        category="2. Swap Kinetics & Coordinate Relaxation",
        description="Maximum radial cutoff distance (Angstroms) defining nearest-neighbor connectivity graph.",
    ),
    ParamSpec(
        name="relax_substeps",
        default=0,
        type=int,
        aliases=("relax_steps", "substeps", "local_relax_steps"),
        section="MC",
        category="2. Swap Kinetics & Coordinate Relaxation",
        description="Ionic relaxation steps per accepted trial (0: Rigid-lattice MCMC, >0: Relaxed basin-hopping).",
    ),
    ParamSpec(
        name="force_tol",
        default=0.05,
        type=float,
        aliases=("relax_force_tol", "fmax", "f_tol", "force_tolerance"),
        section="MC",
        category="2. Swap Kinetics & Coordinate Relaxation",
        description="Atomic force tolerance (eV/Angstrom) for local coordinate micro-relaxation. [Active only when relax_substeps > 0].",
    ),

    # --------------------------------------------------------------------------
    # Category 3: Warren-Cowley SRO & Physical Sampling
    # --------------------------------------------------------------------------
    ParamSpec(
        name="sample_interval",
        default=10,
        type=int,
        aliases=("sample_freq", "sampling_interval", "nsample", "energy_interval", "record_interval"),
        section="MC",
        category="3. Short-Range Order & Physical Sampling",
        description="Cadence of thermodynamic state recording and trajectory streaming (steps).",
    ),
    ParamSpec(
        name="sro_interval",
        default=100,
        type=int,
        aliases=("sro_freq", "nsro"),
        section="MC",
        category="3. Short-Range Order & Physical Sampling",
        description="Cadence of Warren-Cowley Short-Range Order (WC-SRO) evaluations (steps).",
    ),
    ParamSpec(
        name="shell_cutoff",
        default=None,
        type=float,
        section="MC",
        category="3. Short-Range Order & Physical Sampling",
        description="Pairwise distance cutoff (Angstroms) for 1st coordination shell (leave 'none' for auto).",
    ),
    ParamSpec(
        name="sro_cutoffs",
        default=None,
        type=list,
        aliases=("multishell_cutoffs", "shell_radii"),
        section="MC",
        category="3. Short-Range Order & Physical Sampling",
        description="Ascending sequence of radial cutoff radii (Angstroms) defining multi-shells [r1, r2, r3].",
    ),

    # --------------------------------------------------------------------------
    # Category 4: Parallel Tempering (Replica Exchange) Presets
    # --------------------------------------------------------------------------
    ParamSpec(
        name="tempering_replicas",
        default=4,
        type=int,
        aliases=("replicas", "n_replicas"),
        section="MC",
        category="4. Parallel Tempering (Replica Exchange)",
        description="Number of parallel temperature replicas for replica exchange simulations.",
    ),
    ParamSpec(
        name="tempering_swap_interval",
        default=10,
        type=int,
        aliases=("pt_interval", "exchange_interval"),
        section="MC",
        category="4. Parallel Tempering (Replica Exchange)",
        description="Cadence of inter-replica configuration swap attempts (steps).",
    ),
    ParamSpec(
        name="tempering_temperatures",
        default=None,
        type=list,
        aliases=("temp_ladder", "temperatures"),
        section="MC",
        category="4. Parallel Tempering (Replica Exchange)",
        description="Explicit list of temperature setpoints (K) across the replica ladder (e.g., [300, 500, 800, 1200]).",
    ),

    # --------------------------------------------------------------------------
    # Category 5: Real-Space Lattice Genetic Algorithm Presets
    # --------------------------------------------------------------------------
    ParamSpec(
        name="population_size",
        default=24,
        type=int,
        aliases=("pop_size",),
        section="MC",
        category="5. Lattice Genetic Algorithm Presets",
        description="Total number of candidate crystal supercell configurations maintained in GA pool.",
    ),
    ParamSpec(
        name="total_generations",
        default=50,
        type=int,
        aliases=("generations", "n_generations", "ngen"),
        section="MC",
        category="5. Lattice Genetic Algorithm Presets",
        description="Total number of evolutionary generations for genetic algorithm search.",
    ),
    ParamSpec(
        name="crossover_rate",
        default=0.80,
        type=float,
        aliases=("cx_rate",),
        section="MC",
        category="5. Lattice Genetic Algorithm Presets",
        description="Probability rate of spatial cut-and-splice crossover per mating trial.",
    ),
    ParamSpec(
        name="mutation_rate",
        default=0.15,
        type=float,
        aliases=("mut_rate",),
        section="MC",
        category="5. Lattice Genetic Algorithm Presets",
        description="Probability rate of stochastic site-exchange mutation applied to offspring.",
    ),
    ParamSpec(
        name="mutation_swaps",
        default=2,
        type=int,
        section="MC",
        category="5. Lattice Genetic Algorithm Presets",
        description="Number of pairwise site exchanges performed during a mutation event.",
    ),
    ParamSpec(
        name="elite_count",
        default=2,
        type=int,
        aliases=("elitism",),
        section="MC",
        category="5. Lattice Genetic Algorithm Presets",
        description="Number of lowest-energy structures directly preserved into the next generation.",
    ),
    ParamSpec(
        name="tournament_size",
        default=3,
        type=int,
        section="MC",
        category="5. Lattice Genetic Algorithm Presets",
        description="Number of candidate individuals sampled in tournament selection.",
    ),

    # --------------------------------------------------------------------------
    # Category 6: Semi-Grand Canonical & Flat-Histogram DOS (SGCMC & Wang-Landau)
    # --------------------------------------------------------------------------
    ParamSpec(
        name="chemical_potentials",
        default=None,
        type=dict,
        aliases=("chem_pot", "mu_dict", "delta_mu"),
        section="MC",
        category="6. SGCMC & Flat-Histogram Extensions",
        description="Relative chemical potentials Delta mu (eV) per species for SGCMC (e.g., {'Ni': -0.15}).",
    ),
    ParamSpec(
        name="enable_vacancy_hopping",
        default=False,
        type=bool,
        aliases=("vacancy_mode", "vac_hopping"),
        section="MC",
        category="6. SGCMC & Flat-Histogram Extensions",
        description="Restrict trial moves strictly to vacancy nearest-neighbor exchanges.",
    ),
    ParamSpec(
        name="vacancy_element",
        default="Vac",
        type=str,
        aliases=("vac_elem", "vac_token"),
        section="MC",
        category="6. SGCMC & Flat-Histogram Extensions",
        description="Placeholder chemical element token representing an empty lattice vacancy site.",
    ),
    ParamSpec(
        name="wl_energy_bounds",
        default=None,
        type=list,
        aliases=("energy_bounds", "wl_bounds", "wl_window"),
        section="MC",
        category="6. SGCMC & Flat-Histogram Extensions",
        description="Total potential energy bounds [E_min, E_max] (eV) for Wang-Landau sampling.",
    ),
    ParamSpec(
        name="wl_bins",
        default=100,
        type=int,
        aliases=("num_bins", "energy_bins"),
        section="MC",
        category="6. SGCMC & Flat-Histogram Extensions",
        description="Discretization bin count partitioning the Wang-Landau energy window.",
    ),
    ParamSpec(
        name="wl_flatness",
        default=0.80,
        type=float,
        aliases=("flatness", "flatness_criterion"),
        section="MC",
        category="6. SGCMC & Flat-Histogram Extensions",
        description="Histogram flatness convergence ratio required before refining ln(f).",
    ),
    ParamSpec(
        name="wl_f_final",
        default=1e-7,
        type=float,
        aliases=("f_final", "target_f"),
        section="MC",
        category="6. SGCMC & Flat-Histogram Extensions",
        description="Stopping threshold for modification factor ln(f) in Wang-Landau sampling.",
    ),

    # --------------------------------------------------------------------------
    # Category 7: Kinetic Monte Carlo (KMC) Parameters
    # --------------------------------------------------------------------------
    ParamSpec(
        name="kmc_mode",
        default="vacancy",
        type=str,
        choices=["vacancy", "exchange"],
        aliases=("kmc_mechanism", "diffusion_mode"),
        section="MC",
        category="7. Kinetic Monte Carlo (KMC) Parameters",
        description="KMC migration mechanism: 'vacancy' (hops into vacant sites) or 'exchange' (direct pair swaps).",
    ),
    ParamSpec(
        name="attempt_frequency",
        default=1e13,
        type=float,
        aliases=("nu_0", "v0", "freq", "attempt_freq"),
        section="MC",
        category="7. Kinetic Monte Carlo (KMC) Parameters",
        description="Harmonic transition state theory attempt frequency nu_0 in s^-1 (typical Debye scale: 1e12 to 1e13).",
    ),
    ParamSpec(
        name="base_barrier",
        default=0.65,
        type=float,
        aliases=("e0_barrier", "barrier", "e_barrier", "migration_barrier"),
        section="MC",
        category="7. Kinetic Monte Carlo (KMC) Parameters",
        description="Reference baseline migration barrier E_0 in eV for the Bell-Evans-Polanyi (BEP) principle.",
    ),
    ParamSpec(
        name="bep_alpha",
        default=0.50,
        type=float,
        aliases=("alpha_bep", "transfer_coeff", "bep_coefficient"),
        section="MC",
        category="7. Kinetic Monte Carlo (KMC) Parameters",
        description="Bell-Evans-Polanyi linear transfer coefficient alpha in [0.0, 1.0] scaling reaction heat Delta E.",
    ),
    ParamSpec(
        name="max_time_s",
        default=None,
        type=float,
        aliases=("total_time", "t_max_s", "max_physical_time"),
        section="MC",
        category="7. Kinetic Monte Carlo (KMC) Parameters",
        description="Upper physical simulation time threshold (seconds) terminating KMC trajectory.",
    ),

    # --------------------------------------------------------------------------
    # Category 8: Logging, Trajectory Streaming & Pseudo-RNG Controls
    # --------------------------------------------------------------------------
    ParamSpec(
        name="random_seed",
        default=None,
        type=int,
        aliases=("seed",),
        section="MC",
        category="8. Logging, Trajectory & RNG Controls",
        description="Integer random seed for deterministic pseudo-random trajectory reproducibility.",
    ),
    ParamSpec(
        name="print_interval",
        default=10,
        type=int,
        aliases=("log_interval", "nprint", "dump_interval"),
        section="MC",
        category="8. Logging, Trajectory & RNG Controls",
        description="Cadence of stdout terminal progress reporting (steps).",
    ),
    ParamSpec(
        name="traj_interval",
        default=100,
        type=int,
        aliases=("trajectory_interval", "ntraj", "trajectory_freq"),
        section="MC",
        category="8. Logging, Trajectory & RNG Controls",
        description="Cadence of ExtXYZ structural movie snapshot dumping (steps).",
    ),
]

MC_SPECS.append(ParamSpec(
    name='mc_mode', default='sa', type=str, section='MC',
    choices=['sa', 'canonical', 'sgcmc', 'gcmc', 'vcsgc', 'npt', 'gibbs', 'wang_landau', 'pt', 'ga', 'kmc'],
    description='Monte Carlo workflow; independent of the atomic swap_mode.',
))

MC_SPECS.extend([
    ParamSpec("auto_convergence", False, bool, section="MC", category="Sampling",
              description="Monitor independent equilibrium chains."),
    ParamSpec("chain_count", 4, int, section="MC", category="Sampling",
              description="Number of independent equilibrium replicas."),
    ParamSpec("batch_steps", 1000, int, section="MC", category="Sampling",
              description="Attempts per diagnostic batch per chain."),
    ParamSpec("min_blocks", 20, int, section="MC", category="Sampling",
              description="Minimum complete blocks in every chain."),
    ParamSpec("min_effective_samples", 1000, int, section="MC", category="Sampling",
              description="Minimum summed effective sample count."),
    ParamSpec("convergence_targets", None, dict, section="MC", category="Sampling",
              description="Column names and maximum standard errors."),
    ParamSpec("record_boxes", False, bool, section="MC", category="Sampling",
              description="Archive labelled Gibbs boxes at each production sample."),
    ParamSpec("rigid_group_ids", None, list, section="MC", category="Sampling",
              description="One integer molecule ID per atom, coordinates unwrapped."),
    ParamSpec("cell_shape", "fixed", str, section="MC", category="Sampling",
              choices=["fixed", "independent", "shear"],
              description="NPT cell degrees of freedom under scalar pressure."),
    ParamSpec("strain_bound", 0.15, float, section="MC", category="Sampling",
              description="Bound on log row stretches and reduced shear."),
    ParamSpec("measure_bounds", None, list, section="MC", category="Sampling",
              description="Hard [lower, upper] per box in cubic or square angstrom."),
    ParamSpec("measure_step", None, float, section="MC", category="Sampling",
              description="Linear proposal half-width in A^3 or A^2 instead of log."),
    ParamSpec("scale_axes", "periodic", str, section="MC", category="Sampling",
              description="NPT cell rows to scale together, e.g. xy or z."),
    ParamSpec("insertion_cavity", None, list, section="MC",
              category="Grand canonical",
              description="Fractional cavity bounds and optional mixture weight."),
    ParamSpec("extend_steps", 0, int, section="MC",
              category="Sampling", description="Extra attempts on resume with a unique extension_id."),
    ParamSpec("extension_id", '', str, section="MC",
              category="Sampling", description="Idempotency key for an extension."),
    ParamSpec("vc_target", None, dict, section="MC",
              category="Sampling", description="Target site fractions excluding the reference species."),
    ParamSpec("vc_kappa_ev", None, list, section="MC",
              category="Sampling", description="Row-major symmetric stiffness matrix in eV/site."),
    ParamSpec("mc_pressure_gpa", 0.0, float, section="MC",
              category="Sampling", description="3D external hydrostatic pressure in GPa."),
    ParamSpec("surface_pressure_nm", 0.0, float, section="MC",
              category="Sampling", description="2D compressive in-plane pressure in N/m."),
    ParamSpec("log_volume_step", 0.05, float, section="MC",
              category="Sampling", description="Maximum symmetric log measure or log ratio change."),
    ParamSpec("box_fraction", 0.5, float, section="MC",
              category="Sampling", description="Initial volume fraction in Gibbs box one."),
    ParamSpec("cell_move_probability", 0.2, float, section="MC",
              category="Sampling", description="Probability of a measure move per attempt."),
    ParamSpec("transfer_probability", 0.4, float, section="MC",
              category="Sampling", description="Probability of a Gibbs transfer attempt."),

    ParamSpec("activity_a3_inv", None, dict, section="MC",
              category="Grand canonical", description="Reservoir activities in inverse cubic angstroms by component."),
    ParamSpec("reservoir_mu_ev", None, dict, section="MC",
              category="Grand canonical", description="Atomic chemical potentials in eV on the potential energy scale."),
    ParamSpec("equilibration_steps", 0, int, section="MC",
              category="Grand canonical", description="Initial attempts excluded from production averages."),
    ParamSpec("move_weights", None, dict, section="MC",
              category="Grand canonical", description="Relative insert/delete/translate/rotate probabilities."),
    ParamSpec("translation_step", 0.25, float, section="MC",
              category="Grand canonical", description="Maximum component of a symmetric translation (angstrom)."),
    ParamSpec("exchange_region", None, list, section="MC",
              category="Grand canonical", description="Fractional bounds xmin,xmax,ymin,ymax,zmin,zmax for centers."),
    ParamSpec("guest_indices", None, list, section="MC",
              category="Grand canonical", description="One-based initial exchangeable atom indices."),
    ParamSpec("activity_factors", None, list, section="MC",
              category="Grand canonical", description="Scan multipliers of all reservoir activities."),
    ParamSpec("pressures", None, list, section="MC",
              category="Grand canonical",
              description="Positive total pressures in pressure_unit."),
    ParamSpec("pressure_unit", 'bar', str, section="MC",
              category="Grand canonical",
              description="Pa, kPa, MPa, bar or atm."),
    ParamSpec("reservoir_model", 'ideal_gas', str, section="MC",
              category="Grand canonical",
              description="ideal_gas or supplied fugacity."),
    ParamSpec("reservoir_species", None, str, section="MC",
              category="Grand canonical",
              description="Gas species for a pure feed."),
    ParamSpec("guest_species", None, str, section="MC",
              category="Grand canonical",
              description="Exchanged species for a pure feed."),
    ParamSpec("feed_mole_fractions", None, dict, section="MC",
              category="Grand canonical",
              description="Positive gas fractions keyed by guest."),
    ParamSpec("fugacity_coefficients", None, dict, section="MC",
              category="Grand canonical",
              description="Guest coefficients, scalar or per point."),
    ParamSpec("guest_reference_ev", None, dict, section="MC",
              category="Grand canonical",
              description="Isolated guest energies in eV for pressure and heat."),
    ParamSpec("standard_mu_ev", None, float, section="MC",
              category="Grand canonical",
              description="Diatomic gas chemical potential at 1 bar and T."),
    ParamSpec("dissociative_adsorption", False, bool, section="MC",
              category="Grand canonical",
              description="Equilibrate X with X2 gas."),
    ParamSpec("calculate_loading", False, bool, section="MC",
              category="Grand canonical",
              description="Compute loading and selectivities."),
    ParamSpec("calculate_isotherm", False, bool, section="MC",
              category="Grand canonical",
              description="Export adsorption versus pressure or activity."),
    ParamSpec("calculate_isosteric_heat", False, bool, section="MC",
              category="Grand canonical",
              description="Estimate differential heat from fluctuations."),
    ParamSpec("widom_trials", 0, int, section="MC",
              category="Grand canonical",
              description="Test insertions into initial geometry per species."),
    ParamSpec("replica_exchange", False, bool, section="MC",
              category="Grand canonical",
              description="Exchange configurations between GCMC temperatures."),
    ParamSpec("trace_moves", False, bool, section="MC",
              category="Grand canonical", description="Save per-attempt proposal log ratios and outcomes."),
    ParamSpec("scan_restart", False, bool, section="MC",
              category="Grand canonical", description="Carry the previous scan geometry into the next point."),
    ParamSpec("rigid_guests", None, dict, section="MC",
              category="Grand canonical", description="Component to symbols and Cartesian positions (angstrom)."),
    ParamSpec("trial_count", 1, int, section="MC",
              category="Grand canonical", description="Number of whole-guest Rosenbluth proposals."),
    ParamSpec("md_steps", 0, int, section="MC",
              category="Grand canonical", description="Velocity Verlet steps per Metropolized MD proposal."),
    ParamSpec("md_interval", 10, int, section="MC",
              category="Grand canonical", description="Trial interval between MD proposals."),
    ParamSpec("md_timestep_fs", 0.5, float, section="MC",
              category="Grand canonical", description="Hybrid MD time step (fs)."),
    ParamSpec("mobile_host", False, bool, section="MC",
              category="Grand canonical", description="Allow unconstrained host components to move in hybrid MD."),
    ParamSpec("auto_plot", True, bool, section="MC",
              category="Grand canonical", description="Export separate GCMC diagnostic figures."),
])

SPECS: List[ParamSpec] = MC_SPECS

DEFAULT_MC_PARAMS: Dict[str, Any] = specs_to_defaults(MC_SPECS)
MC_ALIASES: Dict[str, str] = specs_to_aliases(MC_SPECS)
_SPEC_MAP: Dict[str, ParamSpec] = {spec.name: spec for spec in MC_SPECS}

SCHEDULE_ALIASES: Dict[str, str] = {
    "exp": "exponential",
    "exponential": "exponential",
    "geometric": "exponential",
    "geom": "exponential",
    "lin": "linear",
    "linear": "linear",
    "iso": "isothermal",
    "isothermal": "isothermal",
    "const": "isothermal",
    "constant": "isothermal",
}

SWAP_MODE_ALIASES: Dict[str, str] = {
    "random": "random",
    "canonical": "random",
    "rand": "random",
    "global": "random",
    "neighbor": "neighbor",
    "nn": "neighbor",
    "local": "neighbor",
    "nearest_neighbor": "neighbor",
    "hybrid": "hybrid",
    "mix": "hybrid",
    "mixed": "hybrid",
    "dual": "hybrid",
}


@dataclass
class MCParams:
    """
    Validated dataclass holding active configuration parameters for Lattice Monte Carlo.
    """
    cooling_schedule: Literal["exponential", "linear", "isothermal"] = "exponential"
    initial_temperature_k: float = 1500.0
    temperature_k: float = 300.0
    total_steps: int = 5000

    swap_mode: Literal["random", "neighbor", "hybrid"] = "hybrid"
    hybrid_ratio: float = 0.20
    neighbor_cutoff: float = 3.2

    relax_substeps: int = 0
    force_tol: float = 0.05

    sample_interval: int = 10
    sro_interval: int = 100
    shell_cutoff: Optional[float] = None
    sro_cutoffs: Optional[List[float]] = None

    tempering_replicas: int = 4
    tempering_swap_interval: int = 10
    tempering_temperatures: Optional[List[float]] = None

    population_size: int = 24
    total_generations: int = 50
    crossover_rate: float = 0.80
    mutation_rate: float = 0.15
    mutation_swaps: int = 2
    elite_count: int = 2
    tournament_size: int = 3

    chemical_potentials: Optional[Dict[str, float]] = None
    enable_vacancy_hopping: bool = False
    vacancy_element: str = "Vac"

    wl_energy_bounds: Optional[List[float]] = None
    wl_bins: int = 100
    wl_flatness: float = 0.80
    wl_f_final: float = 1e-7

    # KMC Parameters
    kmc_mode: Literal["vacancy", "exchange"] = "vacancy"
    attempt_frequency: float = 1e13
    base_barrier: float = 0.65
    bep_alpha: float = 0.50
    max_time_s: Optional[float] = None

    random_seed: Optional[int] = None
    print_interval: int = 10
    traj_interval: int = 100
    output_prefix: str = "mc"
    mc_mode: str = 'sa'
    activity_a3_inv: Optional[dict] = None
    reservoir_mu_ev: Optional[dict] = None
    equilibration_steps: int = 0
    move_weights: Optional[dict] = None
    translation_step: float = 0.25
    exchange_region: Optional[list] = None
    guest_indices: Optional[list] = None
    activity_factors: Optional[list] = None
    trace_moves: bool = False
    scan_restart: bool = False
    rigid_guests: Optional[dict] = None
    trial_count: int = 1
    md_steps: int = 0
    md_interval: int = 10
    md_timestep_fs: float = 0.5
    mobile_host: bool = False
    auto_plot: bool = True
    pressures: Optional[list] = None
    pressure_unit: str = 'bar'
    reservoir_model: str = 'ideal_gas'
    reservoir_species: Optional[str] = None
    guest_species: Optional[str] = None
    feed_mole_fractions: Optional[dict] = None
    fugacity_coefficients: Optional[dict] = None
    guest_reference_ev: Optional[dict] = None
    standard_mu_ev: Optional[float] = None
    dissociative_adsorption: bool = False
    calculate_loading: bool = False
    calculate_isotherm: bool = False
    calculate_isosteric_heat: bool = False
    widom_trials: int = 0
    replica_exchange: bool = False

    auto_convergence: bool = False
    chain_count: int = 4
    batch_steps: int = 1000
    min_blocks: int = 20
    min_effective_samples: int = 1000
    convergence_targets: Optional[dict] = None
    measure_step: Optional[float] = None
    scale_axes: str = "periodic"
    insertion_cavity: Optional[list] = None
    extend_steps: int = 0
    extension_id: str = ''
    vc_target: Optional[dict] = None
    vc_kappa_ev: Optional[list] = None
    mc_pressure_gpa: float = 0.0
    surface_pressure_nm: float = 0.0
    log_volume_step: float = 0.05
    box_fraction: float = 0.5
    cell_move_probability: float = 0.2
    transfer_probability: float = 0.4
    measure_bounds: Optional[list] = None
    rigid_group_ids: Optional[list] = None
    cell_shape: str = "fixed"
    strain_bound: float = 0.15
    record_boxes: bool = False

    def __getattr__(self, name):
        """Retain aliases consumed by existing MC workflow implementations."""
        canonical = MC_ALIASES.get(name)
        if (canonical and canonical != name
                and canonical in self.__dataclass_fields__):
            return object.__getattribute__(self, canonical)
        raise AttributeError(name)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes dataclass parameters into a standard Python dictionary."""
        return asdict(self)


def sanitize_mc_params(user_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Cleans, validates, alias-resolves, and applies default values for MC parameters.
    """
    params: Dict[str, Any] = DEFAULT_MC_PARAMS.copy()

    if user_params:
        for raw_key, raw_val in user_params.items():
            norm_key = MC_ALIASES.get(str(raw_key).strip().lower(), str(raw_key).strip().lower())
            if norm_key in _SPEC_MAP:
                spec = _SPEC_MAP[norm_key]
                if raw_val is None or (isinstance(raw_val, str) and raw_val.lower() in ("none", "null")):
                    params[norm_key] = None
                elif spec.type == list and isinstance(raw_val, str):
                    cleaned = raw_val.strip("[]() ")
                    params[norm_key] = [float(x.strip()) for x in cleaned.replace(",", " ").split() if x.strip()]
                elif spec.type == dict and isinstance(raw_val, str):
                    raw_str = raw_val.strip()
                    try:
                        params[norm_key] = ast.literal_eval(raw_str)
                    except Exception:
                        c_dict = {}
                        for item in raw_str.replace(";", ",").split(","):
                            if ":" in item:
                                k, v = item.split(":", 1)
                                c_dict[k.strip().strip("'\"")] = float(v.strip())
                        params[norm_key] = c_dict
                else:
                    params[norm_key] = spec.cast(raw_val)
            else:
                params[norm_key] = raw_val

    mode = params["mc_mode"]
    if params["record_boxes"] and mode != "gibbs":
        raise ValueError("record_boxes requires Gibbs sampling")
    if params["rigid_group_ids"] is not None and mode not in ("npt", "gibbs"):
        raise ValueError("Rigid groups require NPT or Gibbs sampling")
    if params["cell_shape"] != "fixed" and mode != "npt":
        raise ValueError("Variable shape requires NPT sampling")
    if params["mc_mode"] in ("vcsgc", "npt", "gibbs"):
        for key in user_params or {}:
            key = str(key).strip().lower()
            if MC_ALIASES.get(key, key) == "cooling_schedule":
                schedule = str(params["cooling_schedule"]).strip().lower()
                if SCHEDULE_ALIASES.get(schedule) != "isothermal":
                    raise ValueError("This ensemble requires an isothermal schedule")
        params["cooling_schedule"] = "isothermal"
    if params["mc_mode"] == "gcmc":
        from .gcmc import validate
        validate(params)
        for key in user_params or {}:
            key = str(key).strip().lower()
            if MC_ALIASES.get(key, key) == "cooling_schedule":
                schedule = str(params["cooling_schedule"]).strip().lower()
                if SCHEDULE_ALIASES.get(schedule) != "isothermal":
                    raise ValueError("GCMC requires an isothermal reservoir")
        params["cooling_schedule"] = "isothermal"

    raw_sched = str(params["cooling_schedule"]).strip().lower()
    if raw_sched not in SCHEDULE_ALIASES:
        valid_scheds = sorted(list(set(SCHEDULE_ALIASES.values())))
        raise ValueError(
            f"[MC Schema] Unknown cooling schedule '{raw_sched}'. Valid options include: {valid_scheds}"
        )
    params["cooling_schedule"] = SCHEDULE_ALIASES[raw_sched]

    raw_swap = str(params["swap_mode"]).strip().lower()
    if raw_swap not in SWAP_MODE_ALIASES:
        valid_swaps = sorted(list(set(SWAP_MODE_ALIASES.values())))
        raise ValueError(
            f"[MC Schema] Unknown swap_mode '{raw_swap}'. Valid options include: {valid_swaps}"
        )
    params["swap_mode"] = SWAP_MODE_ALIASES[raw_swap]

    params["hybrid_ratio"] = float(params["hybrid_ratio"])
    if not (0.0 <= params["hybrid_ratio"] <= 1.0):
        raise ValueError(
            f"[MC Schema] 'hybrid_ratio' must reside in [0.0, 1.0] (received: {params['hybrid_ratio']})."
        )

    params["total_steps"] = int(params["total_steps"])
    if params["total_steps"] < 1:
        raise ValueError(
            f"[MC Schema] 'total_steps' must be an integer >= 1 (received: {params['total_steps']})."
        )

    params["initial_temperature_k"] = float(params["initial_temperature_k"])
    if params["initial_temperature_k"] < 0.0:
        raise ValueError(
            f"[MC Schema] 'initial_temperature_k' must be non-negative (received: {params['initial_temperature_k']} K)."
        )

    params["temperature_k"] = float(params["temperature_k"])
    if params["temperature_k"] < 0.0:
        raise ValueError(
            f"[MC Schema] 'temperature_k' must be non-negative (received: {params['temperature_k']} K)."
        )

    if (params["mc_mode"] != "canonical"
            and params["cooling_schedule"] != "isothermal"):
        if params["initial_temperature_k"] < params["temperature_k"]:
            raise ValueError(
                f"[MC Schema] For annealing schedule '{params['cooling_schedule']}', initial temperature "
                f"({params['initial_temperature_k']} K) must be >= final temperature "
                f"({params['temperature_k']} K)."
            )

    params["neighbor_cutoff"] = float(params["neighbor_cutoff"])
    if params["neighbor_cutoff"] <= 0.0:
        raise ValueError(
            f"[MC Schema] 'neighbor_cutoff' must be strictly positive (received: {params['neighbor_cutoff']} Å)."
        )

    params["relax_substeps"] = max(0, int(params.get("relax_substeps", 0)))
    params["force_tol"] = float(params.get("force_tol", 0.05))
    if params["force_tol"] <= 0.0:
        raise ValueError(
            f"[MC Schema] 'force_tol' must be positive (received: {params['force_tol']} eV/Å)."
        )

    params["sample_interval"] = max(1, int(params.get("sample_interval", 10)))
    params["sro_interval"] = max(1, int(params["sro_interval"]))
    if params.get("shell_cutoff") is not None:
        params["shell_cutoff"] = float(params["shell_cutoff"])
        if params["shell_cutoff"] <= 0.0:
            raise ValueError("[MC Schema] 'shell_cutoff' must be positive.")

    # Validate KMC Parameters
    raw_kmc = str(params.get("kmc_mode", "vacancy")).strip().lower()
    if raw_kmc not in ("vacancy", "exchange"):
        raise ValueError(f"[MC Schema] 'kmc_mode' must be 'vacancy' or 'exchange' (received: {raw_kmc}).")
    params["kmc_mode"] = raw_kmc

    params["attempt_frequency"] = float(params.get("attempt_frequency", 1e13))
    if params["attempt_frequency"] <= 0.0:
        raise ValueError("[MC Schema] 'attempt_frequency' must be strictly positive.")

    params["base_barrier"] = float(params.get("base_barrier", 0.65))
    if params["base_barrier"] < 0.0:
        raise ValueError("[MC Schema] 'base_barrier' cannot be negative.")

    params["bep_alpha"] = float(params.get("bep_alpha", 0.50))
    if not (0.0 <= params["bep_alpha"] <= 1.0):
        raise ValueError("[MC Schema] 'bep_alpha' must reside in [0.0, 1.0].")

    if params.get("max_time_s") is not None:
        params["max_time_s"] = float(params["max_time_s"])
        if params["max_time_s"] <= 0.0:
            raise ValueError("[MC Schema] 'max_time_s' must be positive.")

    if params.get("random_seed") is not None:
        params["random_seed"] = int(params["random_seed"])

    params["print_interval"] = max(1, int(params["print_interval"]))
    params["traj_interval"] = max(1, int(params["traj_interval"]))
    params["output_prefix"] = str(params["output_prefix"]).strip()

    params["tempering_replicas"] = max(2, int(params["tempering_replicas"]))
    params["tempering_swap_interval"] = max(1, int(params["tempering_swap_interval"]))
    if params.get("tempering_temperatures") is not None:
        temps = [float(t) for t in params["tempering_temperatures"]]
        if any(t <= 0.0 for t in temps):
            raise ValueError("[MC Schema] All temperatures in 'tempering_temperatures' must be > 0 K.")
        params["tempering_temperatures"] = sorted(temps)
        params["tempering_replicas"] = len(params["tempering_temperatures"])

    params["population_size"] = max(4, int(params["population_size"]))
    params["total_generations"] = max(1, int(params["total_generations"]))
    params["crossover_rate"] = float(params["crossover_rate"])
    params["mutation_rate"] = float(params["mutation_rate"])
    if not (0.0 <= params["crossover_rate"] <= 1.0):
        raise ValueError("[MC Schema] 'crossover_rate' must reside in [0.0, 1.0].")
    if not (0.0 <= params["mutation_rate"] <= 1.0):
        raise ValueError("[MC Schema] 'mutation_rate' must reside in [0.0, 1.0].")

    params["mutation_swaps"] = max(1, int(params["mutation_swaps"]))
    params["elite_count"] = max(0, min(int(params["elite_count"]), params["population_size"]))
    params["tournament_size"] = max(1, min(int(params["tournament_size"]), params["population_size"]))

    if params.get("chemical_potentials") is not None:
        if isinstance(params["chemical_potentials"], str):
            raw_str = params["chemical_potentials"].strip()
            try:
                params["chemical_potentials"] = ast.literal_eval(raw_str)
            except Exception:
                c_dict = {}
                for item in raw_str.replace(";", ",").split(","):
                    if ":" in item:
                        k, v = item.split(":", 1)
                        c_dict[k.strip().strip("'\"")] = float(v.strip())
                params["chemical_potentials"] = c_dict
        if not isinstance(params["chemical_potentials"], dict):
            raise ValueError("[MC Schema] 'chemical_potentials' must be a dictionary or key:val string.")

    if params.get("sro_cutoffs") is not None:
        cutoffs = params["sro_cutoffs"]
        if isinstance(cutoffs, str):
            cleaned = cutoffs.strip("[]() ")
            cutoffs = [float(x.strip()) for x in cleaned.replace(",", " ").split() if x.strip()]
        if any(c <= 0.0 for c in cutoffs):
            raise ValueError("[MC Schema] All radii in 'sro_cutoffs' must be strictly positive.")
        params["sro_cutoffs"] = sorted(cutoffs)

    if params.get("wl_energy_bounds") is not None:
        bounds = params["wl_energy_bounds"]
        if isinstance(bounds, str):
            cleaned = bounds.strip("[]() ")
            bounds = [float(x.strip()) for x in cleaned.replace(",", " ").split() if x.strip()]
        # Compare numerical energies, including numeric strings in JSON lists.
        bounds = [float(bound) for bound in bounds]
        if len(bounds) != 2 or bounds[0] >= bounds[1]:
            raise ValueError(
                f"[MC Schema] 'wl_energy_bounds' must be a sequence of 2 floats [E_min, E_max] "
                f"with E_min < E_max (got {bounds})."
            )
        params["wl_energy_bounds"] = [float(bounds[0]), float(bounds[1])]
        params["wl_bins"] = max(10, int(params.get("wl_bins", 100)))
        params["wl_flatness"] = float(params.get("wl_flatness", 0.80))
        params["wl_f_final"] = float(params.get("wl_f_final", 1e-7))

    # Backward compatibility bridge for legacy scripts
    params["mode"] = params["swap_mode"]
    params["steps"] = params["total_steps"]
    params["n_steps"] = params["total_steps"]
    params["temperature"] = params["temperature_k"]
    params["temp"] = params["temperature_k"]
    params["t_final"] = params["temperature_k"]
    params["t_init"] = params["initial_temperature_k"]
    params["seed"] = params["random_seed"]
    params["log_interval"] = params["print_interval"]
    params["trajectory_interval"] = params["traj_interval"]
    params["cutoff"] = params["neighbor_cutoff"]

    return params


def resolve_mc_params(user_params: Optional[Union[Dict[str, Any], MCParams]] = None) -> MCParams:
    """
    Parses, validates, and packages input parameters into a strongly typed MCParams instance.
    """
    if isinstance(user_params, MCParams):
        return user_params
    clean_dict = sanitize_mc_params(user_params)
    if user_params and any(k in user_params for k in (
        "num_workers", "inference_batch", "cpu_threads", "parallel_backend",
    )):
        from canvas.core.execution import validate_execution_support

        validate_execution_support(clean_dict, "mc")

    valid_fields = set(MCParams.__dataclass_fields__.keys())
    dataclass_kwargs = {k: v for k, v in clean_dict.items() if k in valid_fields}
    return MCParams(**dataclass_kwargs)


def validate_json_params(params):
    """Validate workflow selection in addition to the standard MC controls."""
    resolved = resolve_mc_params(params)
    if resolved.mc_mode == 'wang_landau' and resolved.wl_energy_bounds is None:
        raise ValueError('wl_energy_bounds is required for Wang-Landau MC')
    return resolved


def generate_template(output_filename: Union[str, Path] = "task.in") -> Path:
    """
    Directly generates a self-documenting configuration template for Monte Carlo simulations.
    """
    from canvas.io.template import generate_template as _generate
    return _generate(task="mc", output_filename=output_filename, custom_specs=MC_SPECS)


__all__ = [
    'validate_json_params',
    "TASK_NAME", "TASK_ALIASES",
    "TASK_DESCRIPTION",
    "MC_SPECS",
    "SPECS",
    "MC_ALIASES",
    "SCHEDULE_ALIASES",
    "SWAP_MODE_ALIASES",
    "DEFAULT_MC_PARAMS",
    "MCParams",
    "sanitize_mc_params",
    "resolve_mc_params",
    "generate_template",
]
