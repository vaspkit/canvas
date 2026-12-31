r"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.crystor.engine
Author: CANVAS Core Development Team

Theoretical Foundations & Workflow Orchestrator:
================================================
Orchestrates Ab Initio Random Structure Searching (AIRSS) under crystallographic
symmetry constraints and interatomic potential energy surface (PES) quenching:
1. Multi-Dimensional Symmetry-Constrained Geometry Generation:
   - 3D Bulk (Space Groups 1-230): Wyckoff occupation in fractional space $\mathbf{s} \pmod 1$.
   - 2D Slabs (Layer Groups 1-80): In-plane fractional wrapping $s_{x,y} \pmod 1$ while
     preserving out-of-plane $z \in [-d_{\text{slab}}/(2L_z), +d_{\text{slab}}/(2L_z)]$
     centered at $z = 0.5$ without destructive periodic boundary wrapping across $z=0$.
   - 1D Nanowires (Rod Groups 1-75): Axial periodic wrapping $s_z \pmod 1$ with radial
     disk confinement $r_{xy} \le R_{\text{wire}}$, shifted to box axis $(0.5, 0.5, s_z)$.
   - 0D Clusters (Point Groups 1-56): Pure Cartesian occupation in $\mathrm{\AA}$, centered at box center.
2. Dimensionally Constrained Enthalpy Quenching:
   Minimizes $H = E + P V$ (with $1\text{ GPa}\cdot\text{\AA}^3 = 0.006241509\text{ eV}$):
   - 2D: Enforces `relax_axes='xy'`.
   - 1D: Enforces `relax_axes='z'`.
   - 0D: Enforces `relax_cell=False`.
   - 3D: Full variable-cell relaxation (`relax_axes='xyz'`).
3. Strict 80-Column Terminal Telemetry, ExtXYZ Trajectory Streaming & 4-Panel Dashboard.
"""

from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack
from itertools import islice
import multiprocessing
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Dict, List, Optional

import numpy as np

from canvas.core.structure import Structure
from canvas.crystor.basin import BasinHopper
from canvas.crystor.dedup import PolymorphDeduplicator
from canvas.crystor.distance import DistanceChecker
from canvas.crystor.lattice import LatticeGenerator, validate_symmetry_group
from canvas.crystor.result import CrystorResult
from canvas.crystor.schema import CRYSTOR_ALIASES, resolve_crystor_params
from canvas.crystor.geometry import with_boundary
from canvas.crystor.symmetry import SymmetryRepository
from canvas.crystor.wyckoff import ASUSampler, WyckoffCombinator
from canvas.potentials.base import BasePotential
from canvas.potentials.empirical.lennard_jones import LennardJonesPotential
from canvas.potentials.mlip.ml import INFERENCE_TYPES, from_parameters
from canvas.potentials.mlip.mace import MACEPotential


def _initialize_quench_worker(params, recipe, threads):
    """Create a private potential and limit native threads in a worker."""
    global _worker_engine
    from canvas.core import execution

    os.environ.setdefault("MPLBACKEND", "Agg")
    if recipe[0] == "mace":
        import torch

        torch.set_num_interop_threads(1)
    execution._initialize_force_worker(recipe, threads)
    # A local optimizer must never recursively schedule more candidates.
    local = dict(params, num_workers=1, quench_workers=1, parallel_backend="serial")
    _worker_engine = CrystorEngine(local, potential=execution._WORKER_POTENTIAL)


def _quench_in_worker(trial_id, structure):
    """Use the trial's global number for standalone relaxation artifacts."""
    _worker_engine._quench_count = trial_id - 1
    try:
        return _worker_engine._quench_structure(structure)
    except Exception as error:
        error.force_calls = structure.info.get("force_calls")
        raise


class CrystorEngine:
    """
    Master execution engine for symmetry-constrained crystal and cluster structure prediction.
    """

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        potential: Optional[BasePotential] = None,
        **kwargs: Any,
    ) -> None:
        raw_params = dict(params or {})
        for key, value in kwargs.items():
            canonical = CRYSTOR_ALIASES.get(str(key).lower(), str(key).lower())
            for old in list(raw_params):
                if CRYSTOR_ALIASES.get(str(old).lower(),str(old).lower()) == canonical:
                    del raw_params[old]
            raw_params[canonical] = value
        self.params = resolve_crystor_params(raw_params)
        self._input_settings = raw_params.copy()
        if "auto_plot" in raw_params:
            from canvas.io.values import parse_bool as _parse_bool

            self.params["auto_plot"] = _parse_bool(raw_params["auto_plot"], "auto_plot")

        self.lattice_dimension: str = str(
            self.params.get("lattice_dim", self.params.get("lattice_dimension", "3D"))
        ).upper()
        self.target_formula: str = str(
            self.params.get("target_formula", self.params.get("composition", ""))
        )
        self.composition: Dict[str, int] = self.params.get(
            "parsed_composition", {"Ti": 1, "O": 2}
        )

        if "allowable_z_pool" in self.params and self.params["allowable_z_pool"]:
            self.allowable_z_pool: List[int] = list(self.params["allowable_z_pool"])
        else:
            raw_z = self.params.get("formula_units", self.params.get("num_formula_units"))
            self.allowable_z_pool = [int(raw_z)] if raw_z is not None else [1]

        self.z_bias_power: float = float(self.params.get("z_bias_power", 1.0))
        self.candidate_groups: List[int] = self.params.get(
            "parsed_groups", list(range(1, 231))
        )

        self.target_phases: int = int(
            self.params.get("target_phases", self.params.get("num_structures", 10))
        )
        self.max_trials: int = int(
            self.params.get("max_trials", self.target_phases * 3)
        )

        self.stop_on_target_phases: bool = self.params["stop_on_target_phases"]

        self.volume_factor: float = float(self.params.get("volume_factor", 1.0))
        self.volume_fluctuation: float = float(self.params.get("volume_fluctuation", 0.15))
        self.target_pressure: float = float(
            self.params.get("target_pressure", self.params.get("pressure", 0.0))
        )
        self.vacuum_buffer: float = float(self.params.get("vacuum_buffer", 18.0))
        self.min_distance_ratio: float = float(self.params.get("min_distance_ratio", 0.70))
        self.max_attempts_per_site: int = int(self.params.get("max_attempts_per_site", 50))
        self.max_attempts_per_structure: int = int(self.params.get("max_attempts_per_structure", 100))
        self.random_seed: int = int(self.params.get("random_seed", 42))

        # Explicit user-configurable physical confinement parameters (Angstroms)
        self.cluster_radius: Optional[float] = (
            float(self.params["cluster_radius"]) if self.params.get("cluster_radius") is not None else None
        )
        self.wire_radius: Optional[float] = (
            float(self.params["wire_radius"]) if self.params.get("wire_radius") is not None else None
        )
        self.layer_thickness: Optional[float] = (
            float(self.params["layer_thickness"]) if self.params.get("layer_thickness") is not None else None
        )

        self.quench_relaxation: bool = bool(
            self.params.get("relax_atoms", self.params.get("quench_relaxation", True))
        )
        self.quench_steps: int = int(
            self.params.get("relax_steps", self.params.get("quench_steps", 60))
        )
        self.force_tolerance: float = float(
            self.params.get("force_tol", self.params.get("force_tolerance", 0.02))
        )

        user_relax_cell = bool(self.params.get("relax_cell", True))
        user_relax_axes = self.params.get("relax_axes")

        if self.lattice_dimension == "2D":
            self.relax_cell = user_relax_cell
            self.relax_axes = "xy" if user_relax_axes is None else str(user_relax_axes)
        elif self.lattice_dimension == "1D":
            self.relax_cell = user_relax_cell
            self.relax_axes = "z" if user_relax_axes is None else str(user_relax_axes)
        elif self.lattice_dimension == "0D":
            self.relax_cell = False
            self.relax_axes = "xyz"
        else:
            self.relax_cell = user_relax_cell
            self.relax_axes = "xyz" if user_relax_axes is None else str(user_relax_axes)

        self.phase_deduplication: bool = bool(
            self.params.get("phase_deduplication", self.params.get("dedup", True))
        )
        self.energy_tolerance: float = float(
            self.params.get("energy_tol", self.params.get("energy_tolerance", 0.005))
        )
        self.similarity_tolerance: float = float(
            self.params.get("similarity_tol", self.params.get("similarity_tolerance", 0.95))
        )

        out_dir_raw = self.params.get(
            "output_directory", self.params.get("output_dir", "./crystor_output")
        )
        self.output_directory: Path = Path(out_dir_raw).resolve()
        self.output_prefix: str = str(self.params.get("output_prefix", "crystor"))
        self.export_format: str = str(
            self.params.get("export_format", self.params.get("output_format", "poscar"))
        )
        self.output_directory.mkdir(parents=True, exist_ok=True)

        self.repo = SymmetryRepository()
        self.lattice_gen = LatticeGenerator(
            vacuum_buffer=self.vacuum_buffer,
            random_seed=self.random_seed,
        )
        self.dist_checker = DistanceChecker(min_distance_ratio=self.min_distance_ratio)
        self.deduplicator = PolymorphDeduplicator(
            energy_tol=self.energy_tolerance,
            similarity_tol=self.similarity_tolerance,
            dimension=self.lattice_dimension,
        )
        self.deduplicator._retain_unresolved = True
        self.rng = np.random.default_rng(self.random_seed)

        self.potential = potential
        if self.potential is None and self.quench_relaxation:
            self._init_potential_from_params(raw_params)
        if type(self.potential) is LennardJonesPotential:
            from canvas.crystor.potential_adapter import _CrystorLennardJones
            self.potential = _CrystorLennardJones(**self.potential.config)

    def _init_potential_from_params(self, raw_params: Dict[str, Any]) -> None:
        """
        Initializes the interatomic potential evaluator from the configuration manifest.
        Supports flat dictionaries, nested INI sections ([POTENTIAL]), and automatic
        multi-level parent directory resolution for model checkpoint paths.
        """
        # 1. Merge top-level params with any nested [POTENTIAL] section
        pot_cfg: Dict[str, Any] = {}
        for k, v in self.params.items():
            pot_cfg[str(k).lower()] = v
        for k, v in raw_params.items():
            if isinstance(v, dict):
                for sub_k, sub_v in v.items():
                    pot_cfg[str(sub_k).lower()] = sub_v
            else:
                pot_cfg[str(k).lower()] = v

        pot_type = str(
            pot_cfg.get("potential_type", pot_cfg.get("potential", "mace"))
        ).strip().lower()

        if pot_type in ("none", "null", "false", ""):
            raise ValueError("Quenching requires a potential; set relax_atoms=False for geometric generation.")

        if pot_type in INFERENCE_TYPES:
            if pot_type == "hyff":
                pot_cfg.setdefault("compute_device", pot_cfg.get("device", "cpu"))
                pot_cfg.setdefault("dataset_type", pot_cfg.get("head"))
            self.potential = from_parameters(dict(pot_cfg, potential_type=pot_type))
        elif pot_type == "mace":
            raw_m_path = str(
                pot_cfg.get(
                    "potential_file",
                    pot_cfg.get("potential_path", pot_cfg.get("model_path", "mace-mh-1.model")),
                )
            ).strip()

            explicit = any(key in pot_cfg and pot_cfg[key] is not None
                           for key in ("potential_file", "potential_path", "model_path"))
            model_file = (Path(raw_m_path).expanduser() if explicit else
                          Path(__file__).resolve().parents[2] / "models" / raw_m_path)
            resolved_model = BasePotential.require_potential_file(model_file, owner="CrystorEngine")
            device_str = str(pot_cfg.get("compute_device", pot_cfg.get("device", "cpu")))
            dtype_str = str(pot_cfg.get("tensor_dtype", pot_cfg.get("dtype", "float64")))
            self.potential = MACEPotential(
                model_path=str(resolved_model), device=device_str, dtype=dtype_str,
                dataset_type=pot_cfg.get("dataset_type", pot_cfg.get("head")),
            )
        elif pot_type in ("sw", "tersoff", "meam"):
            from canvas.potentials import get_potential
            from canvas.potentials.empirical.meam import meam_options

            if pot_cfg.get("compute_device", pot_cfg.get("device", "cpu")) != "cpu":
                raise ValueError(f"{pot_type} requires compute_device=cpu")
            path = pot_cfg.get(
                "potential_file", pot_cfg.get("potential_path", pot_cfg.get("model_path"))
            )
            self.potential = get_potential(
                pot_type, model_path=path, **meam_options(pot_cfg)
            )
        elif pot_type == "eam":
            from canvas.potentials.empirical.eam import EAMPotential

            self.potential = EAMPotential(
                pot_cfg.get("potential_file", pot_cfg.get("potential_path", pot_cfg.get("model_path"))),
                pair_style=pot_cfg.get("pair_style"),
            )
        elif pot_type in ("lj", "lennard_jones", "lennard-jones"):
            self.potential = LennardJonesPotential(
                epsilon=float(pot_cfg.get("lj_epsilon", 0.01032)),
                sigma=float(pot_cfg.get("lj_sigma", 3.405)),
                cutoff=float(pot_cfg.get("lj_cutoff", 5.50)),
            )
        else:
            raise ValueError(f"Unsupported Crystor potential type: {pot_type!r}")

        if pot_type in ("lj", "lennard_jones", "lennard-jones", "eam",
                        "sw", "tersoff", "meam"):
            from canvas.potentials.precision import configure_precision

            configure_precision(self.potential, pot_cfg.get("tensor_dtype", "auto"))

    def _feasible_group_pairs(self):
        """Find conventionally counted (group, Z) pairs with joint occupations."""
        pairs = []
        for number in self.candidate_groups:
            group = self.repo.get_group(self.lattice_dimension, number)
            combinator = WyckoffCombinator(group)
            for z in self.allowable_z_pool:
                counts = tuple(count * z for count in self.composition.values())
                if combinator._is_compatible(counts):
                    pairs.append((number, z))
        return pairs

    def _group_pair_probabilities(self, pairs):
        """Preserve the relative weights of the original draws after filtering."""
        log_z = np.log([z for _, z in pairs])
        reference = log_z.min() if self.z_bias_power >= 0 else log_z.max()
        with np.errstate(over="ignore", under="ignore"):
            weights = np.exp(-self.z_bias_power * (log_z - reference))
        return weights / weights.sum()

    def _sample_group_pair(self, pairs, probabilities=None):
        if probabilities is None:
            probabilities = self._group_pair_probabilities(pairs)
        return pairs[int(self.rng.choice(len(pairs), p=probabilities))]

    def _stratified_group_pairs(self, pairs):
        """Balance symmetry order and Z, cycling within each occupied stratum."""
        rng = np.random.default_rng(np.random.SeedSequence([self.random_seed, 1]))
        strata = {}
        for number, z in pairs:
            group = self.repo.get_group(self.lattice_dimension, number)
            order = max(site.multiplicity for site in group.sites.values())
            band = 0 if order <= 4 else 1 if order <= 16 else 2
            strata.setdefault((z, band), []).append((number, z))
        groups = list(strata.values())
        remaining = [[] for _ in groups]
        while True:
            for i in rng.permutation(len(groups)):
                if not remaining[i]:
                    remaining[i] = rng.permutation(len(groups[i])).tolist()
                yield groups[i][remaining[i].pop()]

    def _quench_pool(self, stack, workers):
        """Start isolated processes for supported CPU potentials."""
        from canvas.core.execution import current_execution
        from canvas.crystor.potential_adapter import _CrystorLennardJones
        from canvas.potentials.workers import _potential_recipe

        potential_type = type(self.potential)
        if potential_type not in (MACEPotential, _CrystorLennardJones):
            raise ValueError("Parallel quenching supports built-in CPU MACE and LJ.")
        if potential_type is MACEPotential and self.potential.device != "cpu":
            raise ValueError("Parallel quenching currently requires CPU MACE.")
        return stack.enter_context(ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize_quench_worker,
            initargs=(self.params, _potential_recipe(self.potential),
                      current_execution(self.params)["cpu_threads"] or 1),
        ))

    @staticmethod
    def _append_structure_to_extxyz(
        file_handle: Any,
        struct: Structure,
        trial_id: int,
        formula_units: int,
        space_group: str,
    ) -> None:
        """Appends a single quenched structure to an open ExtXYZ trajectory stream."""
        lat_flat = " ".join(f"{val:.8f}" for val in struct.lattice.flatten())
        info = getattr(struct, "info", {})
        e = info.get("energy")
        epa = info.get("energy_per_atom")
        h = info.get("enthalpy") if info.get("enthalpy") is not None else e
        hpa = info.get("enthalpy_per_atom") if info.get("enthalpy_per_atom") is not None else epa
        vol_at = struct.volume / max(1, struct.num_atoms)

        header = (
            f'Lattice="{lat_flat}" Properties=species:S:1:pos:R:3 '
            f'trial_id={trial_id} formula_units={formula_units} space_group="{space_group}" '
            f'volume_per_atom={vol_at:.8g} '
            f'pbc="{" ".join("T" if flag else "F" for flag in struct.pbc)}" '
            f'crystor_status="{info.get("crystor_status","unknown")}"'
        )
        for key,value in (("energy",e),("energy_per_atom",epa),("enthalpy",h),("enthalpy_per_atom",hpa)):
            if value is not None and np.isfinite(value):
                header += f' {key}={float(value):.10g}'

        cart_coords = getattr(struct, "cartesian_coords", getattr(struct, "cart_coords", None))
        if cart_coords is None:
            cart_coords = np.asarray(struct.frac_coords) @ np.asarray(struct.lattice)

        file_handle.write(f"{struct.num_atoms}\n")
        file_handle.write(f"{header}\n")
        for elem, coord in zip(struct.elements, cart_coords):
            file_handle.write(f"{elem:<3} {coord[0]:15.8f} {coord[1]:15.8f} {coord[2]:15.8f}\n")
        file_handle.flush()

    def run(self) -> CrystorResult:
        """Execute the search, closing trial streams even when evaluation fails."""
        if any(self.params[k] for k in (
            "composition_elements", "search_seeds", "resume_search",
            "save_database", "screen_tasks",
        )):
            from canvas.crystor.campaign import run_campaign

            return run_campaign(self)
        with ExitStack() as stack:
            primary = self._run_search(stack)
        if self.params["additional_formulas"]:
            from canvas.crystor.screening import screen

            primary.metadata["screening"] = screen(self, primary)
        return primary

    def _run_search(self, stack) -> CrystorResult:
        """Private implementation; public run() contract is unchanged."""
        strategy = self.params["search_strategy"]
        self.deduplicator._geometry_cache.clear()
        workers = min(self.params["quench_workers"], self.max_trials)
        executor = self._quench_pool(stack, workers) if workers > 1 else None
        self._quench_count = 0
        staged = strategy == "airss_staged_basin_hopping"
        hop_rng = (
            np.random.default_rng(np.random.SeedSequence([self.random_seed, 2]))
            if staged else self.rng
        )
        hopper = (
            BasinHopper(self.params, self.dist_checker, hop_rng)
            if strategy != "airss" else None
        )
        if strategy in ("airss_genetic", "airss_pso"):
            from canvas.crystor.population import Population

            hopper = Population(self.params, self.dist_checker, hop_rng)
        trial_origins = Counter()
        feasible_pairs = self._feasible_group_pairs()
        total_pairs = len(self.candidate_groups) * len(self.allowable_z_pool)
        if not feasible_pairs:
            raise ValueError(
                f"No compatible Wyckoff occupations for {self.target_formula} "
                f"in {self.lattice_dimension} groups {self.candidate_groups} "
                f"with Z={self.allowable_z_pool}. Z counts formula units in the "
                "generated cell (the conventional cell for 3D space groups)."
            )
        group_sampling = self.params["group_sampling"]
        stratified_pairs = (
            self._stratified_group_pairs(feasible_pairs)
            if group_sampling == "stratified" else None
        )
        pair_probabilities = (
            self._group_pair_probabilities(feasible_pairs)
            if stratified_pairs is None else None
        )
        sampling_description = (
            f"Random (Z exponent {self.z_bias_power:.1f})"
            if stratified_pairs is None else "Stratified by Z and group order"
        )
        if group_sampling == "adaptive":
            sampling_description = "Adaptive group/Z coverage"
        generation_rejections = Counter()
        self._generation_rejections = generation_rejections
        deduplication_seconds = 0.0
        geometry_match_calls = 0

        def deduplicate(structures):
            nonlocal deduplication_seconds, geometry_match_calls
            started = time.perf_counter()
            unique = self.deduplicator.deduplicate(structures)
            deduplication_seconds += time.perf_counter() - started
            geometry_match_calls += self.deduplicator.last_match_count
            return unique

        if self.lattice_dimension == "2D":
            cell_mode = f"In-Plane Variable-Cell (relax_axes='{self.relax_axes}')"
        elif self.lattice_dimension == "1D":
            cell_mode = f"Axial Variable-Cell (relax_axes='{self.relax_axes}')"
        elif self.lattice_dimension == "0D":
            cell_mode = "Fixed-Box / Positions Only (relax_cell=False)"
        else:
            cell_mode = f"Full Variable-Cell (relax_axes='{self.relax_axes}')"

        quench_status = (
            f"ENABLED ({cell_mode}, {self.potential.__class__.__name__})"
            if (self.potential is not None and self.quench_relaxation)
            else "DISABLED (Geometric Search Only)"
        )
        z_str = ", ".join(map(str, self.allowable_z_pool))

        w_term = 80
        sep_term_double = "=" * w_term
        sep_term_single = "-" * w_term

        if self.lattice_dimension == "0D":
            c_desc = f"cluster_radius = {self.cluster_radius:.2f} A" if self.cluster_radius is not None else "Auto-Estimated"
        elif self.lattice_dimension == "1D":
            c_desc = f"wire_radius = {self.wire_radius:.2f} A" if self.wire_radius is not None else "Auto-Estimated"
        elif self.lattice_dimension == "2D":
            c_desc = f"layer_thickness = {self.layer_thickness:.2f} A" if self.layer_thickness is not None else "Auto-Estimated"
        else:
            c_desc = "None (Periodic Boundary Enclosed)"

        sys.stdout.write(
            f"\n{sep_term_double}\n"
            f"{'CRYSTAL STRUCTURE PREDICTOR (CRYSTOR) -- AIRSS PROTOCOL':^{w_term}}\n"
            f"{sep_term_double}\n"
            f"  Target Formula       : {self.target_formula}\n"
            f"  Lattice Dimension    : {self.lattice_dimension}\n"
            f"  Geometric Constraint : {c_desc}\n"
            f"  Cell Relaxation Mode : {cell_mode}\n"
            f"  Multiplicity Pool (Z): [{z_str}]\n"
            f"  Group Sampling       : {sampling_description}\n"
            f"  Quench Workers       : {workers}\n"
            f"  Target Unique Phases : {self.target_phases}\n"
            f"  Max Trials Budget    : {self.max_trials}\n"
            f"  Search Strategy      : {strategy}\n"
            f"  Stop at Phase Quota  : {self.stop_on_target_phases and self.phase_deduplication}\n"
            f"  Target Pressure      : {self.target_pressure:.2f} GPa\n"
            f"  PES Quenching Mode   : {quench_status}\n"
            f"  Initial Vol Fluct    : +/- {self.volume_fluctuation * 100:.1f}%\n"
            f"  Phase Deduplication  : {'ENABLED (Chemical RDF + Structure Match)' if self.phase_deduplication else 'DISABLED'}\n"
            f"{sep_term_single}\n"
        )
        sys.stdout.flush()

        log_file_path = self.output_directory / self.params["output_logfile"]
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = stack.enter_context(log_file_path.open("w", encoding="utf-8"))

        w_log = 112
        sep_double = "=" * w_log
        sep_single = "-" * w_log

        metric_header = "Enthalpy (eV/at)" if self.target_pressure != 0.0 else "Energy (eV/at)"
        geo_col_header = (
            "Area (A^2/at)" if self.lattice_dimension == "2D"
            else ("Rg (A)" if self.lattice_dimension == "0D" else ("L (A/at)" if self.lattice_dimension == "1D" else "Vol (A^3/at)"))
        )

        log_file.write(f"{sep_double}\n")
        log_file.write(f"{'CRYSTAL STRUCTURE PREDICTION (CRYSTOR) -- ALL TRIALS LOG':^{w_log}}\n")
        log_file.write(f"{sep_double}\n")
        log_file.write(f"Target Formula       : {self.target_formula}\n")
        log_file.write(f"Lattice Dimension    : {self.lattice_dimension}\n")
        log_file.write(f"Multiplicity Pool (Z): [{z_str}]\n")
        log_file.write(f"Target Pressure      : {self.target_pressure:.2f} GPa\n")
        log_file.write(f"Relax Axes           : {self.relax_axes}\n")
        log_file.write(f"Force Tolerance      : {self.force_tolerance} eV/A\n")
        log_file.write(f"{sep_single}\n")
        log_file.write(
            f"{'Trial':<7} | {'Z':<3} | {'Init Group':<12} | {'Relaxed Group':<16} | "
            f"{geo_col_header:<13} | {metric_header:<18} | {'Status':<14} | Best (eV/at)\n"
        )
        log_file.write(f"{sep_single}\n")
        log_file.flush()

        quenched_extxyz_path = self.output_directory / f"{self.output_prefix}_all_quenched_trials.extxyz"
        quenched_extxyz_file = stack.enter_context(open(quenched_extxyz_path,"w",encoding="utf-8"))

        start_time = time.time()
        raw_quenched_pool: List[Structure] = []
        all_trial_records: List[Dict[str, Any]] = []
        group_hit_distribution: Dict[int, int] = {}
        attempts_by_pair = Counter()
        accepted_by_pair = Counter()
        evaluated_by_pair = Counter()
        best_metric = None
        stopping_reason = None
        quota_uncertain = False
        potential_name = type(self.potential).__name__ if self.quench_relaxation else None
        model_path = getattr(self.potential, "model_path", None)
        model_head = getattr(getattr(self.potential, "_calculator", None), "head", None)
        model_head = model_head or getattr(self.potential, "dataset_type", None)
        log_file.write(
            f"Seed: {self.random_seed} | Potential: {potential_name or 'N/A'} "
            f"| Model: {model_path or 'N/A'} | Head: {model_head or 'N/A'}\n"
        )

        total_generation_attempts = 0
        evaluated_trials = 0
        max_macro_attempts = self.max_trials * max(30, self.max_attempts_per_structure)
        first_error_caught = False

        seen_inputs = {}
        previous_count = 0
        repeated = 0

        def candidates():
            nonlocal total_generation_attempts
            trial_id = 0
            while trial_id < self.max_trials and total_generation_attempts < max_macro_attempts:
                total_generation_attempts += 1
                hopping_active = hopper is not None and (
                    not staged or trial_id >= (self.max_trials + 1) // 2
                )
                proposed = hopper.propose() if hopping_active else None
                parent_trial = None
                if proposed is None:
                    origin = "airss"
                    if group_sampling == "adaptive":
                        from canvas.crystor.campaign import choose_pair

                        group, z = choose_pair(
                            self.rng, feasible_pairs, attempts_by_pair, accepted_by_pair
                        )
                    elif stratified_pairs is None:
                        group, z = self._sample_group_pair(
                            feasible_pairs, pair_probabilities
                        )
                    else:
                        group, z = next(stratified_pairs)
                    try:
                        struct = self._generate_single_structure(group, z)
                    except Exception as err:
                        raise RuntimeError(
                            f"Crystor generation failed in {self.lattice_dimension} "
                            f"group {group}, Z={z}, seed={self.random_seed}, "
                            f"attempt={total_generation_attempts}: {err}"
                        ) from err
                else:
                    struct, group, z, parent_trial = proposed
                    origin = getattr(hopper, "origin", "basin_hopping")
                attempts_by_pair[group, z] += 1
                if struct is None:
                    generation_rejections["failed_structures"] += 1
                    continue
                if self.params["skip_duplicates"]:
                    from canvas.crystor.campaign import duplicate_input

                    if duplicate_input(struct, seen_inputs):
                        generation_rejections["duplicate_input"] += 1
                        continue
                trial_id += 1
                struct.info.pop("force_calls", None)
                yield trial_id, struct, group, z, origin, parent_trial

        def pending_trials():
            trials = candidates()
            if executor is None:
                for trial in trials:
                    yield trial, None
                return
            def submit(trial):
                return trial, executor.submit(_quench_in_worker, trial[0], trial[1])

            pending = deque(submit(trial) for trial in islice(trials, workers))
            while pending:
                trial, future = pending.popleft()
                yield trial, future
                following = next(trials, None)
                if following is not None:
                    pending.append(submit(following))

        for trial, future in pending_trials():
            evaluated_trials, struct, grp_num, chosen_z, origin, parent_trial = trial
            pair = (grp_num, chosen_z)
            trial_origins[origin] += 1
            evaluated_by_pair[pair] += 1
            accepted = True
            # Preserve initial symmetry group prior to quenching
            init_sym_tag = str(getattr(struct, "info", {}).get("space_group", f"Group_{grp_num}"))
            trial_status = "Generated"

            if self.potential is not None and self.quench_relaxation:
                try:
                    struct = (
                        self._quench_structure(struct) if future is None
                        else future.result()
                    )
                    trial_status = "Converged"
                except (FileNotFoundError, BrokenProcessPool):
                    raise
                except Exception as q_err:
                    accepted = False
                    struct.info['converged'] = False
                    struct.info['optimization_error'] = str(q_err)
                    if future is not None:
                        struct.info['force_calls'] = getattr(q_err, "force_calls", None)
                    trial_status = "Failed"
                    if not first_error_caught:
                        sys.stderr.write(f"\n[-] [Quenching Optimization Error]: {q_err}\n")
                        traceback.print_exc(file=sys.stderr)
                        first_error_caught = True

            struct.info["trial_id"] = evaluated_trials
            struct.info['crystor_status'] = trial_status
            if accepted:
                raw_quenched_pool.append(struct)
                accepted_by_pair[pair] += 1
                if hopper is not None:
                    hopper.observe(struct, grp_num, chosen_z, parent_trial)
            group_hit_distribution[grp_num] = group_hit_distribution.get(grp_num, 0) + 1

            info = getattr(struct, "info", {})
            epa = info.get("energy_per_atom")
            hpa = info.get("enthalpy_per_atom", epa)
            verified = bool(info.get("symmetry_verified")) and trial_status == "Converged"
            relaxed_sym_tag = str(info["space_group"]) if verified else None
            vol_per_atom = struct.volume / max(1, struct.num_atoms)
            val_metric = hpa if self.target_pressure != 0.0 else epa
            if accepted and val_metric is not None:
                best_metric = val_metric if best_metric is None else min(best_metric, val_metric)

            _, geo_metric_val = CrystorResult._compute_geometric_metric(struct, self.lattice_dimension)

            trial_record: Dict[str, Any] = {
                "trial_id": evaluated_trials,
                "formula_units": chosen_z,
                "initial_space_group": init_sym_tag,
                "origin": origin,
                **({"partner_trial": hopper.partner} if origin == "genetic" else {}),
                "parent_trial_id": parent_trial,
                "relaxed_space_group": relaxed_sym_tag,
                "symmetry_verified": verified,
                "best_metric_per_atom": best_metric,
                "volume_per_atom": vol_per_atom,
                "geometric_metric_val": geo_metric_val,
                "energy_per_atom": epa,
                "enthalpy_per_atom": hpa,
                "num_atoms": struct.num_atoms,
                "status": trial_status,
                "force_calls": 0 if trial_status == "Generated" else info.get("force_calls"),
                "rejection_reason": None if accepted else info["optimization_error"],
            }
            all_trial_records.append(trial_record)

            self._append_structure_to_extxyz(
                file_handle=quenched_extxyz_file,
                struct=struct,
                trial_id=evaluated_trials,
                formula_units=chosen_z,
                space_group=relaxed_sym_tag or init_sym_tag,
            )

            val_log_str = f"{val_metric:<18.5f}" if val_metric is not None else f"{'N/A':<18}"
            relaxed_label = relaxed_sym_tag or "Unverified"
            best_text = f"{best_metric:.8f}" if best_metric is not None else "N/A"
            log_file.write(
                f"#{evaluated_trials:<6d} | {chosen_z:<3d} | {init_sym_tag:<12} | {relaxed_label:<16} | "
                f"{geo_metric_val:<13.3f} | {val_log_str} | {trial_status:<14} | {best_text}\n"
            )
            if parent_trial is not None:
                move = {
                    "genetic": "Genetic crossover",
                    "pso": "PSO update",
                    "basin_hopping": "Basin hop",
                }[origin]
                parents = f"#{parent_trial}"
                if origin == "genetic":
                    parents += f" and #{hopper.partner}"
                log_file.write(
                    f"  {move} from trial {parents} (ancestral group {grp_num})\n"
                )
            log_file.flush()

            metric_tag = "H" if self.target_pressure != 0.0 else "E"
            val_term_str = f"{val_metric:10.4f} eV/at" if val_metric is not None else "N/A"
            sys.stdout.write(
                f"  -> [Trial #{evaluated_trials:03d}/{self.max_trials}] {relaxed_sym_tag or init_sym_tag:<14} (Z={chosen_z}) "
                f"| {metric_tag}: {val_term_str} | Metric: {geo_metric_val:6.2f}\n"
            )
            sys.stdout.flush()

            if accepted and self.params["search_patience"]:
                count = len(deduplicate(raw_quenched_pool))
                uncertain = bool(self.deduplicator.last_unresolved_pairs)
                repeated = repeated + 1 if count == previous_count and not uncertain else 0
                previous_count = count
                if (repeated >= self.params["search_patience"]
                        and len(accepted_by_pair) == len(feasible_pairs)):
                    stopping_reason = "repeated_basins"
                    break

            if (accepted and self.stop_on_target_phases and self.phase_deduplication
                    and not quota_uncertain
                    and len(raw_quenched_pool) >= self.target_phases):
                clustered = deduplicate(raw_quenched_pool)
                quota_uncertain = bool(self.deduplicator.last_unresolved_pairs)
                if len(clustered) >= self.target_phases and not quota_uncertain:
                    sys.stdout.write(
                        f"\n>>> [CrystorEngine] Target phase quota ({self.target_phases}) met. "
                        f"Finalizing search.\n"
                    )
                    sys.stdout.flush()
                    stopping_reason = "target_phases_reached"
                    break

        if stopping_reason is None:
            stopping_reason = (
                "trial_budget_exhausted" if evaluated_trials >= self.max_trials
                else "generation_budget_exhausted"
            )
        pair_statistics = [
            {"group": group, "formula_units": z, "attempts": attempts_by_pair[group, z],
             "evaluated": evaluated_by_pair[group, z], "accepted": accepted_by_pair[group, z]}
            for group, z in sorted(attempts_by_pair)
        ]
        log_file.write(f"{sep_double}\n")
        log_file.write(
            f"Termination: {stopping_reason} | Evaluated: {evaluated_trials} "
            f"| Accepted: {len(raw_quenched_pool)} "
            f"| Generation attempts: {total_generation_attempts}\n"
        )
        log_file.write("Group | Z | Attempts | Evaluated | Accepted\n")
        for row in pair_statistics:
            log_file.write(
                f"{row['group']} | {row['formula_units']} | {row['attempts']} "
                f"| {row['evaluated']} | {row['accepted']}\n"
            )
        quenched_extxyz_file.close()

        sys.stdout.write(f">>> [CrystorEngine] Comprehensive trial log saved to: '{log_file_path}'\n")
        sys.stdout.write(f">>> [CrystorEngine] All quenched coordinates saved to: '{quenched_extxyz_path}'\n")
        sys.stdout.flush()

        mapping_retries = []
        if self.phase_deduplication and raw_quenched_pool:
            unique = clustered if stopping_reason == "target_phases_reached" else deduplicate(raw_quenched_pool)
            retry_started = time.perf_counter()
            match_count_before = self.deduplicator.last_match_count
            mapping_retries = self.deduplicator._retry_finalists(
                unique[:self.target_phases], self.params["mapping_retry_budget"]
            )
            deduplication_seconds += time.perf_counter() - retry_started
            geometry_match_calls += self.deduplicator.last_match_count - match_count_before
            if any(item["outcome"] != "unresolved" for item in mapping_retries):
                unique = deduplicate(raw_quenched_pool)
            final_structures = unique[:self.target_phases]
            unique_count = len(unique)
        else:
            if self.quench_relaxation:
                raw_quenched_pool.sort(key=lambda struct: struct.info['enthalpy_per_atom'])
            final_structures = raw_quenched_pool[: self.target_phases]
            unique_count = len(raw_quenched_pool)

        window = self.params["energy_window_ev_atom"]
        excluded = []
        if window >= 0 and final_structures:
            floor = min(s.info["enthalpy_per_atom"] for s in final_structures)
            excluded = [
                s.info["trial_id"] for s in final_structures
                if s.info["enthalpy_per_atom"] - floor > window
            ]
            final_structures = [
                s for s in final_structures if s.info["trial_id"] not in excluded
            ]

        retained = {s.info["trial_id"] for s in final_structures}
        ranked = unique if self.phase_deduplication and raw_quenched_pool else raw_quenched_pool
        distinct = {s.info["trial_id"] for s in ranked}
        for row in all_trial_records:
            trial = row["trial_id"]
            if trial in retained or row["status"] == "Failed":
                continue
            row["rejection_reason"] = (
                "energy_window" if trial in excluded else
                "output_limit" if trial in distinct else "duplicate"
            )

        unresolved = (
            self.deduplicator.last_unresolved_pairs
            if self.phase_deduplication and raw_quenched_pool else []
        )
        if unresolved:
            log_file.write(
                f"Provisional deduplication: {len(unresolved)} unresolved comparisons.\n"
            )
            for pair in unresolved:
                log_file.write(f"  {pair['reason']}\n")
            if self.quench_relaxation:
                all_ranked = sorted(
                    raw_quenched_pool, key=lambda struct: struct.info["enthalpy_per_atom"]
                )
                CrystorResult(all_ranked, dimension=self.lattice_dimension).save_extxyz(
                    self.output_directory / f"{self.output_prefix}_ranked_candidates.extxyz"
                )
        for retry in mapping_retries:
            log_file.write(
                f"Finalist mapping retry {retry['trial_a']} vs {retry['trial_b']}: "
                f"{retry['outcome']}\n"
            )
        if not self.phase_deduplication and self.quench_relaxation and final_structures:
            ground = final_structures[0].info['enthalpy_per_atom']
            for rank,phase in enumerate(final_structures,start=1):
                phase.info.update(csp_rank=rank,hit_count=1,
                                  relative_energy_mev=(phase.info['enthalpy_per_atom']-ground)*1000)
        review_directory = None
        audit_file = None
        flagged_count = 0
        if self.lattice_dimension == "3D" and self.quench_relaxation and final_structures:
            from canvas.crystor.review import audit_ranked_candidates, prepare_vasp_review
            from canvas.io.checkpoint import atomic_dump_json

            ranked_pool = unique if self.phase_deduplication else raw_quenched_pool
            audit = audit_ranked_candidates(
                ranked_pool,
                pressure=self.target_pressure,
                use_peer_statistics=self.phase_deduplication and not unresolved,
            )
            audit_file = self.output_directory / f"{self.output_prefix}_candidate_audit.json"
            atomic_dump_json(audit, audit_file)
            rows = audit["candidates"]
            flagged_count = sum(bool(row["review_flags"]) for row in rows)
            log_file.write(f"Candidate review flags: {flagged_count}; see {audit_file}\n")
            review_count = self.params["review_candidates"]
            if review_count:
                shortlist = []
                for row in sorted(rows, key=lambda row: row["review_priority"])[:review_count]:
                    structure = ranked_pool[row["model_rank"] - 1].copy()
                    for key in ("model_rank", "review_flags", "review_priority"):
                        structure.info[key] = row[key]
                    shortlist.append(structure)
                review_directory = prepare_vasp_review(
                    shortlist,
                    self.output_directory / f"{self.output_prefix}_vasp_review",
                    pressure=self.target_pressure,
                )
                log_file.write(f"VASP single-point review inputs: {review_directory}\n")
        log_file.write(
            f"Candidates before output limit: {unique_count} | "
            f"Duplicates removed: {len(raw_quenched_pool) - unique_count}\n"
        )
        log_file.close()
        elapsed = time.time() - start_time
        result = CrystorResult(
            structures=final_structures,
            dimension=self.lattice_dimension,
            target_count=self.target_phases,
            elapsed_time=elapsed,
            statistics={
                "energy_window_exclusions": excluded,
                "trial_origins": dict(trial_origins),
                "quench_workers": workers,
                "group_sampling": group_sampling,
                "group_distribution": group_hit_distribution,
                "group_pair_statistics": pair_statistics,
                "termination_reason": stopping_reason,
                "unique_before_output_limit": None if unresolved else unique_count,
                "provisional_candidates": unique_count if unresolved else None,
                "unresolved_mapping_pairs": unresolved,
                "trial_log_file": str(log_file_path),
                "mapping_retries": mapping_retries,
                "candidate_audit_file": str(audit_file) if audit_file else None,
                "flagged_candidates": flagged_count,
                "vasp_review_directory": (
                    str(review_directory) if review_directory is not None else None
                ),
                "duplicates_removed": len(raw_quenched_pool) - unique_count,
                "total_generation_attempts": total_generation_attempts,
                "raw_generated": evaluated_trials,
                "feasible_group_pairs": len(feasible_pairs),
                "incompatible_group_pairs": total_pairs - len(feasible_pairs),
                "generation_rejections": dict(generation_rejections),
                "deduplication_seconds": deduplication_seconds,
                "geometry_match_calls": geometry_match_calls,
                "accepted": len(raw_quenched_pool),
                "failed": evaluated_trials-len(raw_quenched_pool),
                "quenched": (self.potential is not None and self.quench_relaxation),
                "target_pressure": self.target_pressure,
                "relax_axes": self.relax_axes,
                "all_trial_records": all_trial_records,
            },
            metadata={
                "search_strategy": strategy,
                "target_formula": self.target_formula,
                "allowable_z_pool": self.allowable_z_pool,
                "z_bias_power": self.z_bias_power,
                "random_seed": self.random_seed,
                "potential": potential_name,
                "model_path": str(model_path) if model_path else None,
                "model_head": model_head,
            },
        )

        if self.export_format in ("poscar", "both") and final_structures:
            result.save_poscars(self.output_directory, prefix=f"{self.output_prefix}")
        if self.export_format in ("extxyz", "both") and final_structures:
            result.save_extxyz(self.output_directory / f"{self.output_prefix}_ranked_phases.extxyz")
        result.save_summary_txt(
            self.output_directory / f"{self.output_prefix}_csp_summary.txt"
        )

        sys.stdout.write("\n" + result.summary() + "\n")
        sys.stdout.flush()

        if not self.params.get("auto_plot", True):
            return result

        try:
            from canvas.crystor.plotter import CrystorPlotter
            plotter = CrystorPlotter(
                output_directory=self.output_directory,
                output_prefix=self.output_prefix,
            )
            plotter.plot_dashboard(
                all_trials=all_trial_records,
                unique_phases=final_structures,
                target_pressure=self.target_pressure,
                dimension=self.lattice_dimension,
            )
        except ImportError:
            pass
        except Exception as p_err:
            sys.stderr.write(f"\n[!] Warning: Automated dashboard plotting skipped: {p_err}\n")

        return result

    def _quench_structure(self, struct: Structure) -> Structure:
        """Executes local energy minimization with dimension-specific constraints."""
        from canvas.relax.engine import RelaxEngine
        self._quench_count = getattr(self, '_quench_count', 0)+1
        trial_prefix = self.output_directory / f"{self.output_prefix}_trial_{self._quench_count:05d}"
        relax_params = {
            "force_tol": self.force_tolerance, "relax_steps": self.quench_steps,
            "relax_cell": self.relax_cell, "relax_axes": self.relax_axes,
            "target_pressure": self.target_pressure,
            "preserve_symmetry": bool(self.params.get('preserve_symmetry', False)),
            "output_prefix": str(trial_prefix),
            "output_structure": str(trial_prefix)+'.vasp',
            "output_trajectory": str(trial_prefix)+'_trajectory.extxyz',
            "print_interval": 0, "traj_interval": 0,
        }
        if self.lattice_dimension != '3D':
            relax_params['preserve_symmetry'] = False
        for key in ('auto_plot', 'stress_tol', 'in_plane_stress_tol', 'axial_force_tol', 'optimizer_type','grad_tol', 'relax_method',
                    'fire_steps', 'fire_fmax', 'relax_restarts', 'stall_window',
                    'stall_relative_improvement', 'max_step', 'min_distance'):
            if key in self.params:
                relax_params[key] = self.params[key]
        from .budget import CountedPotential
        counter = CountedPotential(self.potential, struct.info)
        res = RelaxEngine(struct=struct.copy(), potential=counter, params=relax_params).run()
        if not getattr(res, 'converged', False):
            unit = getattr(res, "cell_residual_unit", "GPa")
            residual = (
                getattr(res, "final_cell_residual", float("nan")) if unit != "GPa"
                else getattr(res, "final_stress_residual", float("nan"))
            )
            raise RuntimeError(
                "Crystor quench did not converge; candidate excluded from ranking. "
                f"Reason: {getattr(res, 'termination_reason', 'unknown')}; "
                f"steps={getattr(res, 'total_steps', 'unknown')}, "
                f"Fmax={getattr(res, 'final_fmax', float('nan')):.6g} eV/Angstrom, "
                f"force_tol={self.force_tolerance:.6g}, "
                f"cell_residual={residual:.6g} {unit}. "
                f"See {trial_prefix}_relax_report.txt"
            )
        relaxed_struct = getattr(res, 'structure', None)
        if not isinstance(relaxed_struct, Structure):
            raise RuntimeError("Relaxation returned no valid native Structure.")
        relaxed_struct = with_boundary(relaxed_struct, struct.pbc)
        if (Counter(relaxed_struct.elements) != Counter(struct.elements)
                or not np.all(np.isfinite(relaxed_struct.frac_coords))
                or not np.isfinite(relaxed_struct.volume) or relaxed_struct.volume <= 1e-8):
            raise RuntimeError("Relaxation returned an invalid cell or composition.")
        if not self.relax_cell and not np.allclose(relaxed_struct.lattice, struct.lattice, atol=1e-9, rtol=1e-9):
            raise RuntimeError("Fixed-cell quench changed the lattice.")
        energy, forces, stress = counter.compute(relaxed_struct)
        relaxed_struct.info["force_calls"] = struct.info["force_calls"]
        if not np.isfinite(energy) or forces is None or np.shape(forces) != (struct.num_atoms,3) or not np.all(np.isfinite(forces)):
            raise ValueError("Potential returned invalid final energy or forces.")
        active = np.where(relaxed_struct.selective_mask, forces, 0.)
        if np.max(np.linalg.norm(active, axis=1)) > self.force_tolerance * (1+1e-6):
            raise RuntimeError("Final forces do not satisfy the quench tolerance.")
        if self.relax_cell:
            from canvas.relax.gradients import (
                _normalize_stress_tensor, low_dimensional_cell_residual,
            )
            if stress is None or np.size(stress) not in (6, 9):
                raise ValueError("Variable-cell quench requires a valid stress tensor.")
            stress = _normalize_stress_tensor(stress)
            axes = ["xyz".index(k) for k in self.relax_axes]
            if not np.all(np.isfinite(stress)):
                raise ValueError("Potential returned nonfinite stress.")
            surface_tol = relax_params.get("in_plane_stress_tol")
            axial_tol = relax_params.get("axial_force_tol")
            if surface_tol is not None or axial_tol is not None:
                dimension = 2 if surface_tol is not None else 1
                tolerance = surface_tol if dimension == 2 else axial_tol
                residual = low_dimensional_cell_residual(
                    relaxed_struct, stress, axes, dimension
                )
                cell_ok = residual < tolerance
            else:
                residual = stress * 160.21766208 + np.eye(3) * self.target_pressure
                cell_ok = np.max(abs(residual[np.ix_(axes, axes)])) <= (
                    relax_params.get("stress_tol", .01) * (1 + 1e-6)
                )
            if not cell_ok:
                raise RuntimeError("Final cell residual does not satisfy the quench tolerance.")
        relaxed_struct.info['converged'] = True
        if not hasattr(relaxed_struct, "info"):
            relaxed_struct.info = {}

        # Carry over formula_units and initial metadata from unrelaxed structure
        if hasattr(struct, "info") and "formula_units" in struct.info:
            relaxed_struct.info["formula_units"] = struct.info["formula_units"]

        num_atoms = max(1, relaxed_struct.num_atoms)
        relaxed_struct.info['initial_space_group'] = struct.info.get('space_group','Unknown')
        relaxed_struct.info['symmetry_verified'] = False
        relaxed_struct.info["energy"] = float(energy)
        relaxed_struct.info["energy_per_atom"] = float(energy) / num_atoms

        if self.target_pressure != 0.0:
            pv_work = self.target_pressure * 0.006241509 * float(relaxed_struct.volume)
            enthalpy = float(energy) + pv_work
            relaxed_struct.info["enthalpy"] = enthalpy
            relaxed_struct.info["enthalpy_per_atom"] = enthalpy / num_atoms
        else:
            relaxed_struct.info["enthalpy"] = float(energy)
            relaxed_struct.info["enthalpy_per_atom"] = float(energy) / num_atoms

        if "space_group" not in relaxed_struct.info and "space_group" in struct.info:
            relaxed_struct.info["space_group"] = struct.info["space_group"]
            relaxed_struct.info["space_group_number"] = struct.info.get("space_group_number", 0)

        if self.lattice_dimension == "3D":
            try:
                sg_info = relaxed_struct.get_spacegroup_info(symprec=0.04)
                spg_num = sg_info.get("international_number", 0)
                spg_sym = sg_info.get("space_group", "Unknown")
                if spg_num > 0:
                    relaxed_struct.info["space_group"] = f"SG-{spg_num} {spg_sym}"
                    relaxed_struct.info["space_group_number"] = spg_num
                    relaxed_struct.info["symmetry_verified"] = True
            except Exception:
                pass

        return relaxed_struct

    def _generate_single_structure(self, group_number: int, num_fu: int) -> Optional[Structure]:
        """
        Synthesizes a single collision-free crystalline configuration via Wyckoff site occupation.
        Decouples 0D isolated Cartesian sampling from 1D-3D periodic fractional pipelines and
        strictly enforces user-configured or auto-estimated dimensional confinement bounds.
        """
        validate_symmetry_group(self.lattice_dimension, group_number)
        group = self.repo.get_group(self.lattice_dimension, group_number)
        is_0d = self.lattice_dimension == "0D"
        is_1d = self.lattice_dimension == "1D"
        is_2d = self.lattice_dimension == "2D"

        if self.lattice_dimension == "3D" and self.volume_fluctuation > 0.0:
            scale_jitter = float(
                self.rng.uniform(1.0 - self.volume_fluctuation, 1.0 + self.volume_fluctuation)
            )
            current_vol_factor = self.volume_factor * scale_jitter
        else:
            current_vol_factor = self.volume_factor

        lat_mat, _, pbc, _ = self.lattice_gen.generate(
            dimension=self.lattice_dimension,
            group_number=group_number,
            species_counts=self.composition,
            num_formula_units=num_fu,
            volume_factor=current_vol_factor,
            vacuum_override=self.vacuum_buffer,
        )

        # ----------------------------------------------------------------------
        # Resolve dimension-specific physical constraint scale (Angstroms)
        # ----------------------------------------------------------------------
        if is_0d:
            if self.cluster_radius is not None:
                geom_scale = float(self.cluster_radius)
            else:
                total_cov_vol = 0.0
                for elem, count_per_fu in self.composition.items():
                    r_cov = self.dist_checker.radii.get(elem, 1.40)
                    total_cov_vol += (count_per_fu * num_fu) * (r_cov ** 3)
                geom_scale = (total_cov_vol ** (1.0 / 3.0)) * self.volume_factor * 1.35
            box_ref = float(lat_mat[0, 0])
        elif is_1d:
            if self.wire_radius is not None:
                geom_scale = float(self.wire_radius)
            else:
                max_rcov = max(self.dist_checker.radii.get(el, 1.40) for el in self.composition)
                geom_scale = max_rcov * 2.4 * self.volume_factor
            box_ref = float(lat_mat[0, 0])
        elif is_2d:
            if self.layer_thickness is not None:
                geom_scale = float(self.layer_thickness)
            else:
                max_rcov = max(self.dist_checker.radii.get(el, 1.40) for el in self.composition)
                geom_scale = max_rcov * 2.0 * self.volume_factor
            box_ref = float(lat_mat[2, 2])
        else:
            geom_scale = 1.0
            box_ref = 1.0

        if is_1d:
            side = 2*geom_scale+self.vacuum_buffer
            lat_mat[:2] *= side/np.linalg.norm(lat_mat[0])
            box_ref = side
        elif is_2d:
            lat_mat[2,2] = geom_scale+self.vacuum_buffer
            box_ref = lat_mat[2,2]

        asu_sampler = ASUSampler(
            group,
            dimension=self.lattice_dimension,
            random_seed=int(self.rng.integers(0, 1000000)),
        )
        if is_1d:
            asu_sampler._rod_transverse_basis = lat_mat[:2, :2]
        combinator = WyckoffCombinator(group)
        rejections = getattr(self, "_generation_rejections", Counter())
        # Randomize the bounded DFS traversal so the same first 50 partitions
        # do not permanently exclude larger/general Wyckoff occupations.
        self.rng.shuffle(combinator.sorted_sites)

        occupied_special_tags = set()
        accumulated_coords: List[np.ndarray] = []
        accumulated_elements: List[str] = []

        species_items = list(self.composition.items())
        counts = tuple(count * num_fu for _, count in species_items)
        remaining_attempts = [self.max_attempts_per_structure]

        def populate(index):
            if index == len(species_items):
                return True
            if remaining_attempts[0] <= 0:
                return False
            element, _ = species_items[index]
            partitions = combinator._solve_partitions(
                counts[index], occupied_special_tags,
                remaining_counts=counts[index + 1:],
            )
            self.rng.shuffle(partitions)
            for chosen_partition in partitions:
                if remaining_attempts[0] <= 0:
                    break
                remaining_attempts[0] -= 1
                n_orbits,n_atoms = len(accumulated_coords),len(accumulated_elements)
                old_occupied = occupied_special_tags.copy()
                placed = True
                for site in chosen_partition:
                    site_accepted = False

                    for _ in range(self.max_attempts_per_site):
                        try:
                            seed = asu_sampler.sample_seed(
                                site, scale=geom_scale, box_length=box_ref
                            )
                            scattered_points = site.scatter(seed)
                        except Exception as err:
                            raise RuntimeError(
                                f"Wyckoff site {site.tag}: {err}"
                            ) from err

                        if self.lattice_dimension == "3D":
                            wrapped = np.round(scattered_points % 1.0, 9) % 1.0
                            if len(np.unique(wrapped, axis=0)) != site.multiplicity:
                                rejections["degenerate_orbits"] += 1
                                continue

                        # Bug Fix: Dimension-selective coordinate wrapping
                        # Never wrap 2D z-coordinates in [-z_half, +z_half] modulo 1.0!
                        if is_0d:
                            pass
                        elif is_1d:
                            scattered_points[:, 2] = np.mod(scattered_points[:, 2], 1.0)
                        elif is_2d:
                            scattered_points[:, :2] = np.mod(scattered_points[:, :2], 1.0)
                        else:
                            scattered_points = np.mod(scattered_points, 1.0)

                        # 1D Radial Safeguard
                        if is_1d:
                            dr_xy_ang = scattered_points[:, :2] @ lat_mat[:2, :2]
                            radial_distances = np.linalg.norm(dr_xy_ang, axis=-1)
                            if np.any(radial_distances > geom_scale * (1+1e-10)):
                                continue

                        # 2D Thickness Safeguard (now operates on un-wrapped continuous z around 0.0)
                        if is_2d:
                            z_span_ang = np.ptp(scattered_points[:, 2]) * lat_mat[2, 2]
                            if z_span_ang > geom_scale * (1+1e-10):
                                continue

                        if is_0d and np.any(np.linalg.norm(scattered_points, axis=1) > geom_scale*(1+1e-10)):
                            continue
                        # Intra-site collision rejection
                        if self.dist_checker.check_intra_site_clash(
                            scattered_points,
                            element,
                            lattice_matrix=lat_mat if not is_0d else None,
                            pbc=pbc if not is_0d else (False, False, False),
                            is_cartesian=is_0d,
                        ):
                            rejections["orbit_collisions"] += 1
                            continue

                        # Inter-site cross collision rejection
                        if len(accumulated_coords) > 0:
                            existing_arr = np.concatenate(accumulated_coords, axis=0)
                            if self.dist_checker.check_inter_site_clash(
                                scattered_points,
                                element,
                                existing_arr,
                                accumulated_elements,
                                lattice_matrix=lat_mat if not is_0d else None,
                                pbc=pbc if not is_0d else (False, False, False),
                                is_cartesian=is_0d,
                            ):
                                rejections["orbit_collisions"] += 1
                                continue

                        accumulated_coords.append(scattered_points)
                        accumulated_elements.extend([element] * len(scattered_points))
                        # Bug Fix: Lock any fixed site lacking continuous degrees of freedom
                        if len(site.get_free_variables()) == 0:
                            occupied_special_tags.add(site.tag)
                        site_accepted = True
                        break

                    if not site_accepted:
                        rejections["exhausted_orbit_placements"] += 1
                        placed = False
                        break

                if placed and populate(index+1):
                    return True
                del accumulated_coords[n_orbits:]
                del accumulated_elements[n_atoms:]
                occupied_special_tags.clear()
                occupied_special_tags.update(old_occupied)
            return False

        if not populate(0):
            if remaining_attempts[0] == 0:
                rejections["exhausted_partition_budgets"] += 1
            return None

        if not accumulated_coords:
            return None

        # ----------------------------------------------------------------------
        # Coordinate Alignment & Box Centering Across Spatial Dimensions
        # ----------------------------------------------------------------------
        if is_0d:
            all_cart = np.concatenate(accumulated_coords, axis=0)
            geom_center = np.mean(all_cart, axis=0)
            if np.any(np.linalg.norm(all_cart-geom_center,axis=1) > geom_scale*(1+1e-10)):
                return None
            required_length = 2 * geom_scale + self.vacuum_buffer
            if min(np.linalg.norm(lat_mat,axis=1)) < required_length:
                lat_mat = np.eye(3)*required_length
            box_center = np.sum(lat_mat, axis=0) / 2.0
            centered_cart = (all_cart - geom_center) + box_center
            inv_lat = np.linalg.inv(lat_mat)
            all_frac = centered_cart @ inv_lat

        elif is_1d:
            all_frac = np.concatenate(accumulated_coords, axis=0)
            all_frac[:, 0] += 0.5
            all_frac[:, 1] += 0.5
            all_frac[:, 2] = np.mod(all_frac[:, 2], 1.0)

            core_r_xy = np.linalg.norm((all_frac[:, :2] - 0.5) @ lat_mat[:2, :2], axis=-1)
            if np.any(core_r_xy > geom_scale * (1+1e-10)):
                return None

        elif is_2d:
            all_frac = np.concatenate(accumulated_coords, axis=0)
            inv_lat = np.linalg.inv(lat_mat)
            cart = all_frac @ lat_mat

            total_z_span = np.ptp(cart[:, 2])
            if total_z_span > geom_scale * (1+1e-10):
                return None

            z_mean = np.mean(cart[:, 2])
            cart[:, 2] = (cart[:, 2] - z_mean) + (lat_mat[2, 2] / 2.0)
            all_frac = cart @ inv_lat
            all_frac[:, :2] = np.mod(all_frac[:, :2], 1.0)

        else:
            all_frac = np.concatenate(accumulated_coords, axis=0)
            all_frac = np.mod(all_frac, 1.0)

        if self.lattice_dimension == "0D":
            sym_tag = f"PG-{group_number} {group.schoenflies}"
        elif self.lattice_dimension == "1D":
            sym_tag = f"RG-{group_number} {group.hermann_mauguin}"
        elif self.lattice_dimension == "2D":
            sym_tag = f"LG-{group_number} {group.hermann_mauguin}"
        else:
            sym_tag = f"SG-{group_number} {group.hermann_mauguin}"

        comment_str = f"Crystor_{self.lattice_dimension}_{sym_tag.replace(' ', '_')}_Z{num_fu}"
        struct = Structure._from_native(
            lattice=lat_mat,
            frac_coords=all_frac,
            elements=accumulated_elements,
            comment=comment_str,
        )

        struct = with_boundary(struct, pbc)
        if Counter(struct.elements) != Counter({el:n*num_fu for el,n in self.composition.items()}):
            raise RuntimeError("Generated structure does not match the requested stoichiometry.")
        struct.info["energy"] = None
        struct.info["energy_per_atom"] = None
        struct.info["enthalpy"] = None
        struct.info["enthalpy_per_atom"] = None
        struct.info["space_group"] = sym_tag
        struct.info["space_group_number"] = group_number
        struct.info["formula_units"] = num_fu

        return struct


__all__ = ["CrystorEngine"]
