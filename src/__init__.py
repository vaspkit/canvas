"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Multi-Atomic Harmonic Lattice Dynamics, Strict Phase Phonon Engine,
Spectral Band Unfolding, Non-Linear Mechanics, MD Interoperability,
Quasi-Harmonic Thermodynamics, Neural Network Potential Training &
Multi-Dimensional Symmetry-Constrained Structure Prediction (Crystor).
"""

# -----------------------------------------------------------------------------
# 1. Package Metadata & Physical Constants
# -----------------------------------------------------------------------------
from canvas.settings import (
    DEFAULT_DEVICE,
    DEFAULT_DTYPE,
    DEFAULT_MANIFEST,
    DEFAULT_OUTPUT_LOG,
    DEFAULT_OUTPUT_TRAJ,
    DEFAULT_PBC_DIMENSION,
    DEFAULT_PREFIX,
    DEFAULT_RELAXED_STRUCTURE,
    DEFAULT_STRUCTURE,
    __affiliation__,
    __author__,
    __date__,
    __description__,
    __url__,
    __version__,
)
from canvas.constants import (
    ACCELERATION_FACTOR,
    ATOMIC_MASS_MAP,
    BOLTZMANN_CONSTANT_EV_K,
    EV_AMU_ANG2_TO_THZ,
    EV_PER_ANGSTROM_CUBED_TO_GPA,
    HBAR_PLANCK_EV_PER_THZ,
    THZ_TO_CM_MINUS_ONE,
    VELOCITY_SQUARED_TO_EV,
)

_META_AND_CONSTANTS = [
    "__version__",
    "__date__",
    "__author__",
    "__affiliation__",
    "__url__",
    "__description__",
    "DEFAULT_MANIFEST",
    "DEFAULT_STRUCTURE",
    "DEFAULT_RELAXED_STRUCTURE",
    "DEFAULT_PREFIX",
    "DEFAULT_OUTPUT_LOG",
    "DEFAULT_OUTPUT_TRAJ",
    "DEFAULT_DEVICE",
    "DEFAULT_DTYPE",
    "DEFAULT_PBC_DIMENSION",
    "EV_PER_ANGSTROM_CUBED_TO_GPA",
    "BOLTZMANN_CONSTANT_EV_K",
    "ACCELERATION_FACTOR",
    "VELOCITY_SQUARED_TO_EV",
    "EV_AMU_ANG2_TO_THZ",
    "THZ_TO_CM_MINUS_ONE",
    "HBAR_PLANCK_EV_PER_THZ",
    "ATOMIC_MASS_MAP",
]

# -----------------------------------------------------------------------------
# 2. Core Entities & Controller Architecture
# -----------------------------------------------------------------------------
from canvas.core.structure import (
    ExtXYZWriter,
    Structure,
    read_extxyz,
    read_poscar,
    write_extxyz,
    write_poscar,
)
from canvas.core.builder import StructureBuilder
from canvas.core.selector import AtomGroup, AtomSelector
from canvas.controller import CalculateController
from canvas.exceptions import CANVASException, ConvergenceReached, GeometryError

_CORE_EXPORTS = [
    "Structure",
    "StructureBuilder",
    "AtomSelector",
    "AtomGroup",
    "CalculateController",
    "CANVASException",
    "GeometryError",
    "ConvergenceReached",
    "read_poscar",
    "write_poscar",
    "read_extxyz",
    "write_extxyz",
    "ExtXYZWriter",
]

# -----------------------------------------------------------------------------
# 3. Interatomic Potentials
# -----------------------------------------------------------------------------
from canvas.potentials.base import BasePotential
from canvas.potentials.empirical.eam import EAMPotential
from canvas.potentials.empirical.sw import SWPotential
from canvas.potentials.empirical.meam import MEAMPotential
from canvas.potentials.empirical.tersoff import TersoffPotential
from canvas.potentials.empirical.lennard_jones import LennardJonesPotential
from canvas.potentials.mlip.mace import MACEPotential
from canvas.potentials.mlip.mace_field import MACEFieldPotential

_POT_EXPORTS = [
    "BasePotential",
    "EAMPotential",
    "SWPotential",
    "MEAMPotential",
    "TersoffPotential",
    "LennardJonesPotential",
    "MACEPotential",
    "MACEFieldPotential",
]

# -----------------------------------------------------------------------------
# 4. Functional Engines (Unified Subpackage Cascade Assembly)
# -----------------------------------------------------------------------------
# Structural Relaxation & Geometry Optimization
# Resolve task exports on demand so importing canvas does not load plotters.
_TASK_EXPORTS = {
    "relax": """
        TASK_NAME TASK_DESCRIPTION RELAX_SPECS SPECS DEFAULT_RELAX_PARAMS
        RELAX_ALIASES resolve_relax_params generate_template RelaxEngine
        StructureOptimizer UnitCellFilter FrechetCellFilter SymmetryProjector
        get_analytical_gradients LineSolvers FireSolver QuickMinSolver
        ExpPrecon estimate_nearest_neighbor_distance RelaxResult RelaxPlotter
        plot_relax plot_convergence
    """.split(),
    "phonon": """
        PhononEngine PhononResult StrictPhononSolver StrictForceConstants
        read_force_constants read_full_force_constants write_force_constants
        WangNAC PhononDosIntegrator DisplacementRunner PhononVerificationSuite
        TDEPEngine AnharmonicEngine IFC3Engine PhononPlotter plot_phonon
        plot_fatband plot_thermo plot_velocity plot_tdep_comparison
        PHONON_SPECS DEFAULT_PHONON_PARAMS PHONON_ALIASES determine_qmesh
        resolve_phonon_params generate_template
    """.split(),
    "anharmonic": """
        AnharmonicEngine IFC3Engine AnharmonicResult
        ThreePhononScatteringEngine AnharmonicTripletEngine AnharmonicPlotter
        LAYOUT_CONFIG plot_anharmonic DEFAULT_ANHARMONIC_PARAMS
        resolve_anharmonic_params
    """.split(),
    "sscha": """
        SupercellCorrelationMatrix StochasticFCExtractor SSCHAEngine
        SSCHAResult SSCHAPlotter DEFAULT_SSCHA_PARAMS SSCHA_ALIASES
        resolve_sscha_params
    """.split(),
    "unfolding": """
        UnfoldingMapper get_commensurate_points SupercellDynamicalMatrixSolver
        UnfoldingProjector UnfoldingResult UnfoldingPlotter
        PhononUnfoldingEngine UnfoldingVerificationSuite
        DEFAULT_UNFOLDING_PARAMS UNFOLDING_ALIASES resolve_unfolding_params
    """.split(),
    "md": """
        MDEngine MDResult MDPlotter sanitize_md_params concat_extxyz_files
        unwrap_trajectory_coordinates VelocityVerlet BussiNVT
        NoseHooverChainNVT LangevinNVT BerendsenNVT AndersenNVT
        IsotropicMTKNPT BerendsenNPT ParrinelloRahmanNPH thermalize_velocities
        remove_center_of_mass_drift remove_rigid_rotation
        scale_to_exact_temperature TrajectoryAnalyzer DiffusionAnalyzer
        compute_rdf compute_coordination_number
        compute_bond_angle_distribution compute_msd fit_diffusion_coefficient
        compute_self_van_hove compute_non_gaussian_parameter compute_vacf_vdos
        compute_heat_capacity_cv compute_heat_capacity_cp
        compute_isothermal_compressibility
        compute_thermal_expansion_coefficient extract_thermodynamic_properties
        compute_distinct_van_hove compute_intermediate_scattering
        compute_dynamic_structure_factor compute_four_point_susceptibility
        compute_residence_correlation compute_dynamic_coordination
        compute_hydrogen_bond_dynamics compute_ionic_conductivity
        compute_arrhenius_analysis compute_ion_hopping compute_steinhardt
        compute_crystallinity compute_nonaffine_d2min compute_warren_cowley
        compute_time_resolved_rdf compute_rdf_2d trajectory_quality read_pcdat
        read_xdatcar compute_thermal_conductivity heat_correlations
    """.split(),
    "akmc": "AKMCEngine AKMCResult AKMCPlotter resolve_akmc_params".split(),
    "mc": """
        run_mc_workflow EnsembleResult chain_stats diagnose monitor MCEngine
        GCMCEngine GCMCResult KMCEngine KMCEvent ParallelTempering
        GeneticAlgorithm SGCMCEngine WangLandauMC MultiShellSROAnalyzer
        compute_multishell_sro MCResult MCPlotter MC_SPECS DEFAULT_MC_PARAMS
        MC_ALIASES SCHEDULE_ALIASES SWAP_MODE_ALIASES MCParams
        resolve_mc_params sanitize_mc_params generate_template
    """.split(),
    "soec": """
        SOECEngine DirectionalElasticity ThermalSOECEngine SOECResult
        SOECPlotter plot_soec plot_soec_fits apply_affine_strain
        elastic_tensor_to_voigt voigt_to_elastic_tensor voigt_to_strain_tensor
        stress_tensor_to_voigt get_stress_strain_modes get_energy_strain_modes
        SOEC_SPECS DEFAULT_SOEC_PARAMS SOEC_ALIASES DEFAULT_ELASTIC_PARAMS
        ELASTIC_ALIASES resolve_soec_params resolve_elastic_params
        generate_template
    """.split(),
    "toec": """
        SOECEngine ThermalSOECEngine SOECResult SOECPlotter plot_soec
        plot_soec_fits apply_affine_strain voigt_to_strain_tensor
        stress_tensor_to_voigt get_stress_strain_modes get_energy_strain_modes
        SOEC_SPECS DEFAULT_SOEC_PARAMS SOEC_ALIASES DEFAULT_ELASTIC_PARAMS
        ELASTIC_ALIASES resolve_soec_params resolve_elastic_params
        generate_template TOECEngine TOECResult TOECPlotter plot_toec
        plot_toec_fits apply_finite_strain cauchy_to_second_piola_kirchhoff
        get_toec_energy_modes get_toec_stress_modes
        strain_tensor_to_deformation_gradient stress_tensor_to_voigt_2nd_pk
        DEFAULT_TOEC_PARAMS TOEC_ALIASES TOEC_SPECS resolve_toec_params
    """.split(),
    "eos": """
        TASK_NAME TASK_DESCRIPTION EOS_SPECS SPECS DEFAULT_EOS_PARAMS
        EOS_ALIASES MODEL_NAME_ALIASES resolve_eos_params generate_template
        EOSEngine EOSResult EOSPlotter plot_eos EOS_REGISTRY birch_murnaghan
        vinet fit_sjeos get_eos_initial_guess get_eos_bounds
        eos_parabolic_energy eos_parabolic_pressure eos_murnaghan_energy
        eos_murnaghan_pressure eos_bm3_energy eos_bm3_pressure eos_bm4_energy
        eos_bm4_pressure eos_vinet_energy eos_vinet_pressure
        eos_poirier_tarantola_energy eos_poirier_tarantola_pressure
        eos_sj_energy eos_sj_pressure eos_anton_schmidt_energy
        eos_anton_schmidt_pressure
    """.split(),
    "tensile": """
        TensileEngine TensileResult TensilePlotter plot_tensile
        plot_deformation DEFAULT_TENSILE_PARAMS TENSILE_ALIASES
        resolve_tensile_params
    """.split(),
    "gsfe": """
        GSFEngine GSFEResult GSFEPlotter GSFEMEPSolver LayerAnalyzer
        circular_mean_fractional compute_shear_stress_field plot_gsfe
        GSFE_SPECS DEFAULT_GSFE_PARAMS GSFE_ALIASES resolve_gsfe_params
    """.split(),
    "piezoelectricity": ["run_piezoelectricity"],
    "ferroelectricity": ["run_ferroelectricity"],
    "polarization": ["run_polarization"],
    "fracture": """
        FractureEngine FracturePlotter FractureResult
    """.split(),
    "segregation": """
        SegregationEngine SegregationPlotter SegregationResult
    """.split(),
    "interface": """
        InterfaceEngine InterfacePlotter InterfaceResult
    """.split(),
    "surface": """
        SurfaceEngine SurfaceResult SurfacePlotter
    """.split(),
    "defect": """
        DefectEngine DefectGenerator DefectResult DefectPlotter
    """.split(),
    "neb": """
        NEBEngine NEBResult NEBEndpointLoader NEBForceEngine NEBInterpolator
        NEBFIREOptimizer NEBQuickMinOptimizer NEBPlotter TSVibrationalAnalyzer
        TSVibrationalResult DEFAULT_NEB_PARAMS NEB_ALIASES resolve_neb_params
        plot_mep plot_neb
    """.split(),
    "qha": """
        QHAEngine QHAResult QHAPlotter plot_qha QHA_SPECS DEFAULT_QHA_PARAMS
        QHA_ALIASES resolve_qha_params generate_template
    """.split(),
    "train": """
        TrainEngine TrainResult resolve_train_params plot_train_loss
        plot_train_parity
    """.split(),
    "crystor": """
        CrystorEngine CrystorPlotter CrystorResult CRYSTOR_SPECS
        CRYSTOR_ALIASES DEFAULT_CRYSTOR_PARAMS resolve_crystor_params
    """.split(),
}
_PUBLIC_MODULE = {
    name: module for module, names in _TASK_EXPORTS.items() for name in names
}


def __getattr__(name):
    """Preserve historical package-level task symbols without eager imports."""
    from importlib import import_module

    if name in _TASK_EXPORTS:
        return import_module(f"canvas.{name}")
    if name not in _PUBLIC_MODULE:
        raise AttributeError(name)
    value = getattr(import_module(f"canvas.{_PUBLIC_MODULE[name]}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))


# ----
# 5. I/O Utilities & Checkpoint Persistence
# -----------------------------------------------------------------------------
from canvas.io.checkpoint import atomic_dump_json, load_checkpoint
from canvas.io.config import (
    from_config,
    parse_qpath_segments,
    parse_task_types,
    read_input,
)
from canvas.io.logger import OutputManager

_IO_EXPORTS = [
    "atomic_dump_json",
    "load_checkpoint",
    "read_input",
    "from_config",
    "parse_task_types",
    "parse_qpath_segments",
    "OutputManager",
]

# -----------------------------------------------------------------------------
# 6. Unified Dynamic Cascade Export Assembly
# -----------------------------------------------------------------------------
__all__ = [
    *_META_AND_CONSTANTS,
    *_CORE_EXPORTS,
    *_POT_EXPORTS,
    *_TASK_EXPORTS["relax"],
    *_TASK_EXPORTS["phonon"],
    *_TASK_EXPORTS["anharmonic"],
    *_TASK_EXPORTS["sscha"],
    *_TASK_EXPORTS["unfolding"],
    *_TASK_EXPORTS["md"],
    *_TASK_EXPORTS["akmc"],
    *_TASK_EXPORTS["mc"],
    *_TASK_EXPORTS["soec"],
    *_TASK_EXPORTS["toec"],
    *_TASK_EXPORTS["eos"],
    *_TASK_EXPORTS["tensile"],
    *_TASK_EXPORTS["gsfe"],
    *_TASK_EXPORTS["interface"],
    *_TASK_EXPORTS["piezoelectricity"],
    *_TASK_EXPORTS["ferroelectricity"],
    *_TASK_EXPORTS["polarization"],
    *_TASK_EXPORTS["fracture"],
    *_TASK_EXPORTS["segregation"],
    *_TASK_EXPORTS["surface"],
    *_TASK_EXPORTS["defect"],
    *_TASK_EXPORTS["neb"],
    *_TASK_EXPORTS["qha"],
    *_TASK_EXPORTS["train"],
    *_TASK_EXPORTS["crystor"],
    *_IO_EXPORTS,
]