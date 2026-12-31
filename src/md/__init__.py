"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.md
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Molecular Dynamics Simulation Engine:
   - MDEngine orchestrating symplectic integrators and atomic potentials.
   - Comprehensive ensemble library: NVE, NVT (Bussi, NHC, Langevin, Berendsen, Andersen),
     NPT (Isotropic MTK, Berendsen), and NPH (Parrinello-Rahman).
2. Trajectory Ingestion & Structural Storage:
   - MDResult high-capacity data container for coordinates, energies, cells, and velocities.
   - Streaming disk-level ExtXYZ concatenation and periodic boundary condition coordinate unwrapping.
3. Analysis Engine & Submodule Facades:
   - TrajectoryAnalyzer unifying transport kinetics, spatial topology, and spectroscopy.
   - Direct functional access to structural, transport, and thermodynamic analytics.
4. Telemetry Visualization:
   - MDPlotter generating publication-quality dashboards and spectral graphs.

Mathematical & Theoretical Foundations:
========================================
1. Phase-Space Conservation (Liouville's Theorem):
       df / dt = { H, f }_PB = 0
   Integrator accuracy and ensemble sampling depend on method and timestep.
   Berendsen weak coupling is intended for equilibration, not fluctuation statistics.
2. Fluctuation-Dissipation Theorem (FDT):
       gamma * M * <v_i^2> = 2 * k_B * T
   Governs stochastic thermalization thermostats (Langevin, CSVR).
"""

from canvas.md.analysis import TrajectoryAnalyzer
from canvas.md.engine import MDEngine
from canvas.md.initialization import (
    remove_center_of_mass_drift,
    remove_rigid_rotation,
    scale_to_exact_temperature,
    thermalize_velocities,
)
from canvas.md.nph import ParrinelloRahmanNPH
from canvas.md.npt import BerendsenNPT, IsotropicMTKNPT
from canvas.md.nve import VelocityVerlet
from canvas.md.nvt import (
    AndersenNVT,
    BerendsenNVT,
    BussiNVT,
    LangevinNVT,
    NoseHooverChainNVT,
)
from canvas.md.plotter import MDPlotter
from canvas.md.result import MDResult
from canvas.md.schema import sanitize_md_params
from canvas.md.structural import (
    compute_bond_angle_distribution,
    compute_coordination_number,
    compute_rdf,
    compute_rdf_2d,
    compute_time_resolved_rdf,
)
from canvas.md.thermo import (
    compute_heat_capacity_cp,
    compute_heat_capacity_cv,
    compute_isothermal_compressibility,
    compute_thermal_expansion_coefficient,
    extract_thermodynamic_properties,
)
from canvas.md.transport import (
    compute_arrhenius_analysis,
    compute_ion_hopping,
    compute_ionic_conductivity,
    compute_msd,
    compute_non_gaussian_parameter,
    compute_self_van_hove,
    compute_vacf_vdos,
    fit_diffusion_coefficient,
)
from canvas.md.trajectory import (
    concat_extxyz_files,
    unwrap_trajectory_coordinates,
)

# Backwards-compatibility alias
DiffusionAnalyzer = TrajectoryAnalyzer

__all__ = [
    # Engine & Results
    "MDEngine",
    "MDResult",
    "MDPlotter",
    "sanitize_md_params",
    "concat_extxyz_files",
    "unwrap_trajectory_coordinates",
    # Integrators & Ensembles
    "VelocityVerlet",
    "BussiNVT",
    "NoseHooverChainNVT",
    "LangevinNVT",
    "BerendsenNVT",
    "AndersenNVT",
    "IsotropicMTKNPT",
    "BerendsenNPT",
    "ParrinelloRahmanNPH",
    # Velocity Initializers
    "thermalize_velocities",
    "remove_center_of_mass_drift",
    "remove_rigid_rotation",
    "scale_to_exact_temperature",
    # Post-Processing & Analytics
    "TrajectoryAnalyzer",
    "DiffusionAnalyzer",
    "compute_rdf",
    "compute_coordination_number",
    "compute_bond_angle_distribution",
    "compute_msd",
    "fit_diffusion_coefficient",
    "compute_self_van_hove",
    "compute_non_gaussian_parameter",
    "compute_vacf_vdos",
    "compute_heat_capacity_cv",
    "compute_heat_capacity_cp",
    "compute_isothermal_compressibility",
    "compute_thermal_expansion_coefficient",
    "extract_thermodynamic_properties",
]
# Additive advanced-analysis functional API (existing names remain unchanged).
from canvas.md.dynamics import compute_distinct_van_hove, compute_intermediate_scattering, compute_dynamic_structure_factor, compute_four_point_susceptibility, compute_residence_correlation, compute_dynamic_coordination, compute_hydrogen_bond_dynamics
__all__.extend(['compute_distinct_van_hove', 'compute_intermediate_scattering', 'compute_dynamic_structure_factor', 'compute_four_point_susceptibility', 'compute_residence_correlation', 'compute_dynamic_coordination', 'compute_hydrogen_bond_dynamics'])
__all__.extend(['compute_ionic_conductivity', 'compute_arrhenius_analysis', 'compute_ion_hopping'])
from canvas.md.ordering import compute_steinhardt, compute_crystallinity, compute_nonaffine_d2min, compute_warren_cowley
__all__.extend(['compute_steinhardt', 'compute_crystallinity', 'compute_nonaffine_d2min', 'compute_warren_cowley'])
__all__.extend(['compute_time_resolved_rdf', 'compute_rdf_2d'])

from canvas.md.profiles import trajectory_quality
from canvas.md.trajectory import read_pcdat, read_xdatcar

__all__.extend(["trajectory_quality", "read_pcdat", "read_xdatcar"])

from canvas.md.dynamics import current_spectrum, four_point_structure
from canvas.md.events import cascade_damage, reactive_analysis
from canvas.md.green_kubo import shear_viscosity
from canvas.md.transport import hopping_channels
from canvas.md.thermal import compute_thermal_conductivity, heat_correlations

__all__.extend([
    "current_spectrum", "four_point_structure", "reactive_analysis",
    "shear_viscosity", "cascade_damage", "hopping_channels",
])

__all__.extend(["compute_thermal_conductivity", "heat_correlations"])
