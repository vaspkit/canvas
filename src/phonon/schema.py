"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.phonon.schema
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL SPECIFICATIONS:
================================================================================
1. Autonomous Discovery Metadata:
   - Exports TASK_NAME and TASK_DESCRIPTION for dynamic CLI introspection.

2. Canonical Two-Word Parameter Conventions & Precondition Contracts:
   - Enforces uniform 'word1_word2' naming (auto_kpath, symmetry_prec,
     temperature_k, force_tol, resume_calc, select_atoms, select_species)
     while preserving legacy aliases.
   - Categorizes parameters into 6 logical physical sub-domains with explicit
     activation conditions ('Active only when ...') directly in descriptions.

3. Harmonic & Finite-Temperature Lattice Dynamics (SSOT):
   - Finite-displacement (FD) supercell force constants and dynamical matrices.
   - Temperature-Dependent Effective Potential (TDEP) anharmonic renormalizations.
   - Vibrational density of states (DOS/PDOS) and analytical group velocities.
   - Declarative AtomSelector multi-channel partitioning for Projected Fat-Bands
     and grouped Partial Density of States (PDOS).
   - Reciprocal-space vibrational mode eigenvector animations (VESTA, AXSF, ExtXYZ).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from canvas.io.values import parse_bool as _parse_bool

from canvas.potentials.derivatives import derivative_spec, requested_method
from canvas.io.schema import (
    ParamSpec,
    specs_to_aliases,
    specs_to_defaults,
)

# Autonomous discovery metadata for dynamic CLI catalog reflection
TASK_NAME: str = "phonon"
TASK_ALIASES = ('phonons', 'vibrational')
TASK_DESCRIPTION: str = "Harmonic phonon dispersion, vibrational DOS, group velocities, and projected Fat-Bands"

# ==============================================================================
# Canonical Parameter Specifications for Harmonic Phonon Dynamics
# ==============================================================================

PHONON_SPECS: List[ParamSpec] = [
    derivative_spec(TASK_NAME),
    # --------------------------------------------------------------------------
    # Category 1: Core Engine & Supercell Construction
    # --------------------------------------------------------------------------
    ParamSpec(
        name="output_prefix",
        default="CANVAS",
        type=str,
        aliases=("prefix", "output_name"),
        section="PHONON",
        category="1. Core Engine & Supercell Construction",
        description="Prefix prepended to generated band structures, DOS reports, and plots.",
        is_path=True,
    ),
    ParamSpec(
        name="calculate_ir", default=False, type=bool, section="PHONON",
        description="Gamma IR oscillator strengths from nac_born_file.",
    ),
    ParamSpec(
        name="raman_file", default=None, type=str, section="PHONON", is_path=True,
        description="Cartesian polarizability derivatives in A^2, three rows per atom.",
    ),
    ParamSpec(
        name="raman_steps", default=None, type=list, section="PHONON",
        description="Electronic response displacement steps in angstrom, finest used.",
    ),
    ParamSpec(
        name="optical_polarizations", default=None, type=list, section="PHONON",
        description="Flat incident and analyzed unit Cartesian vector pairs.",
    ),
    ParamSpec(
        name="optical_temperatures", default=None, type=list, section="PHONON",
        description="Polarized Stokes occupation temperatures (K) at fixed geometry.",
    ),
    ParamSpec(
        name="optical_resolution_thz", default=None, type=float, section="PHONON",
        description="Optical Gaussian instrumental full width at half maximum (THz).",
    ),
    ParamSpec(
        name="laser_wavelength_nm", default=532.0, type=float, section="PHONON",
        description="Vacuum wavelength for relative Raman Stokes intensities.",
    ),
    ParamSpec(
        name="scattering_qpoints", default=None, type=list, section="PHONON",
        description="Full momentum transfers for INS and IXS as flat reduced triples.",
    ),
    ParamSpec(
        name="spectrum_file", default=None, type=str, is_path=True,
        section="PHONON",
        description="Fixed-cell MD ExtXYZ or temperature stack NPZ for phonon spectra.",
    ),
    ParamSpec(
        name="spectrum_qpoints", default=None, type=list, section="PHONON",
        description="Flattened commensurate primitive reciprocal triples for MD.",
    ),
    ParamSpec(
        name="spectrum_half_window", default=1.0, type=float, section="PHONON",
        description="Peak fit half-window in cyclic THz.",
    ),
    ParamSpec(
        name="input_fc_file", default=None, type=str, is_path=True,
        section="PHONON",
        description="Read IFC2 in eV/Angstrom^2 from Phonopy text/HDF5 or CANVAS NPZ.",
    ),
    ParamSpec(
        name="ifc_supercell_file", default=None, type=str, is_path=True,
        section="PHONON",
        description="Supercell POSCAR matching the atom order of input_fc_file.",
    ),
    ParamSpec(
        name="nac_sheet_file", default=None, type=str, is_path=True,
        section="PHONON",
        description="Sheet Born charges and long-wave dielectric environment (JSON).",
    ),
    ParamSpec(
        name="nac_born_file", default=None, type=str, is_path=True,
        section="PHONON",
        description="Full VASPKIT Born response file for 3D Wang non-analytic correction.",
    ),
    ParamSpec(
        name="nac_direction", default=None, type=list,
        section="PHONON",
        description="Optional Gamma approach direction in primitive reciprocal coordinates.",
    ),
    ParamSpec(
        name="atomic_masses", default=None, type=list,
        section="PHONON",
        description="Optional masses in amu, one entry per primitive atom in POSCAR order.",
    ),
    ParamSpec(
        name="phonon_method",
        default="fd",
        type=str,
        choices=["fd", "tdep"],
        aliases=("method", "calc_method"),
        section="PHONON",
        category="1. Core Engine & Supercell Construction",
        description="IFC extraction scheme: 'fd' (0 K finite displacement) or 'tdep' (finite-T effective potential).",
    ),
    ParamSpec(
        name="supercell_matrix",
        default=[4, 4, 4],
        type=list,
        aliases=("supercell", "phonon_supercell", "sc_matrix"),
        section="PHONON",
        category="1. Core Engine & Supercell Construction",
        description="Diagonal repetitions [Nx, Ny, Nz] or full 3x3 integer supercell expansion matrix.",
    ),
    ParamSpec(
        name="resume_calc",
        default=False,
        type=bool,
        aliases=("resume", "restart"),
        section="PHONON",
        category="1. Core Engine & Supercell Construction",
        description="Resume interrupted supercell force evaluations from local checkpoint.json.",
    ),
    ParamSpec(
        name="auto_relax",
        default=True,
        type=bool,
        aliases=("phonon_auto_relax", "pre_relax"),
        section="PHONON",
        category="1. Core Engine & Supercell Construction",
        description="Automatically relax internal coordinates prior to phonon displacement evaluations.",
    ),
    ParamSpec(
        name="force_tol",
        default=1e-4,
        type=float,
        aliases=("fmax", "ftol", "force_tolerance"),
        section="PHONON",
        category="1. Core Engine & Supercell Construction",
        description="Atomic force residual convergence tolerance (eV/Angstrom). [Active only when auto_relax=True].",
    ),
    ParamSpec(
        name="symmetry_prec",
        default=1e-5,
        type=float,
        aliases=("symprec", "sym_prec", "symmetry_tol", "sym_tol"),
        section="PHONON",
        category="1. Core Engine & Supercell Construction",
        description="Distance precision in Angstroms for space group detection and symmetry operation audits.",
    ),
    ParamSpec(
        name="asr_type",
        default="simple",
        type=str,
        choices=["none", "simple", "iterative", "reciprocal", "stress_free"],
        aliases=("asr", "phonon_asr", "asr_mode"),
        section="PHONON",
        category="1. Core Engine & Supercell Construction",
        description=(
            "IFC2 constraint scheme. 'reciprocal' projects rigid translations from "
            "the Gamma block and preserves non-Gamma commensurate blocks after "
            "pair symmetrization. 'stress_free' additionally enforces rotational "
            "and zero-stress constraints on a stress-free FD reference."
        ),
    ),
    ParamSpec(
        name="hermitian_tol",
        default=5e-3,
        type=float,
        aliases=("herm_tol",),
        section="PHONON",
        category="1. Core Engine & Supercell Construction",
        description="Numerical tolerance for verifying and enforcing Hermiticity of the dynamical matrix.",
    ),
    # --------------------------------------------------------------------------
    # Category 2: Finite Displacement Method (Active only when phonon_method='fd')
    # --------------------------------------------------------------------------
    ParamSpec(
        name="mesh_symmetry",
        default=False,
        type=bool,
        section="PHONON",
        description=(
            'Use certified spatial q-mesh orbits; unsafe points use full '
            'solutions.'
        ),
    ),
    ParamSpec(
        name="qpoint_shift",
        default=[0.0, 0.0, 0.0],
        type=list,
        section="PHONON",
        description="Regular-grid offsets in grid-index units, each in [0, 1).",
    ),
    ParamSpec(
        name="calculate_gruneisen", default=False, type=bool, section="PHONON",
        description="Match modes at V(1±step) and evaluate bulk mode Gruneisen data.",
    ),
    ParamSpec(
        name="volume_step", default=0.01, type=float, section="PHONON",
        description="Fractional volume increment for the two additional IFC2 runs.",
    ),
    ParamSpec(
        name="calculate_polarization", default=False, type=bool, section="PHONON",
        description="Export site and species polarization and angular momentum.",
    ),
    ParamSpec(
        name="polarization_axis", default="z", type=str, section="PHONON",
        choices=("x", "y", "z"), description="Cartesian axis for circular projections.",
    ),
    ParamSpec(
        name="layer_ids", default=None, type=list, section="PHONON",
        description="One-based layer per primitive atom for Gamma shear and breathing "
                    "analysis. Layers must be parallel to lattice vectors a and b.",
    ),
    ParamSpec(
        name="track_soft_modes", default=False, type=bool, section="PHONON",
        description="Track branches containing imaginary frequencies on each path.",
    ),
    ParamSpec(
        name="soft_threshold", default=0.05, type=float, section="PHONON",
        description="Flag signed frequencies below minus this magnitude in THz.",
    ),
    ParamSpec(
        name="freeze_soft_mode", default=False, type=bool, section="PHONON",
        description="Write opposite frozen distortions of a selected unstable mode.",
    ),
    ParamSpec(
        name="soft_mode", default=None, type=list, section="PHONON",
        description="One-based [path point, band]. Default selects the lowest mode.",
    ),
    ParamSpec(
        name="soft_amplitude", default=0.1, type=float, section="PHONON",
        description="Largest atomic displacement for each frozen seed in Angstrom.",
    ),
    ParamSpec(
        name="relax_soft_mode", default=False, type=bool, section="PHONON",
        description="Relax both frozen seeds at fixed cell using force_tol.",
    ),
    ParamSpec(
        name="calculate_localization", default=False, type=bool, section="PHONON",
        description="Export participation ratios and inverse ratios on the band path.",
    ),
    ParamSpec(
        name="displacement_symmetry",
        default=True,
        type=bool,
        section="PHONON",
        description="Reduce finite displacements or eligible AD rows by supercell symmetry.",
    ),
    ParamSpec(
        name="symmetry_check",
        default=False,
        type=bool,
        section="PHONON",
        description="Check force covariance before symmetry reduction.",
    ),
    ParamSpec(
        name="finite_disp",
        default=0.01,
        type=float,
        aliases=("disp", "phonon_disp", "displacement"),
        section="PHONON",
        category="2. Finite Displacement Method (Active only when phonon_method='fd')",
        description="Finite displacement amplitude in Angstroms used to evaluate interatomic forces. [Active only when phonon_method='fd'].",
    ),
    # --------------------------------------------------------------------------
    # Category 3: TDEP Anharmonic Branch (Active only when phonon_method='tdep')
    # --------------------------------------------------------------------------
    ParamSpec(
        name="temperature_k",
        default=300.0,
        type=float,
        aliases=("tdep_temperature", "tdep_temp", "temperature", "temp"),
        section="PHONON",
        category="3. TDEP Anharmonic Branch (Active only when phonon_method='tdep')",
        description="Target thermodynamic temperature in Kelvin for finite-T anharmonic sampling. [Active only when phonon_method='tdep'].",
    ),
    ParamSpec(
        name="tdep_mode",
        default="stochastic",
        type=str,
        choices=["stochastic", "md"],
        aliases=("tdep_sampling",),
        section="PHONON",
        category="3. TDEP Anharmonic Branch (Active only when phonon_method='tdep')",
        description="Sampling scheme for TDEP: 'stochastic' (harmonic normal-mode ensemble, optionally self-consistent) or 'md'. [Active only when phonon_method='tdep'].",
    ),
    ParamSpec(
        name="tdep_samples",
        default=40,
        type=int,
        aliases=("tdep_num_samples", "num_samples"),
        section="PHONON",
        category="3. TDEP Anharmonic Branch (Active only when phonon_method='tdep')",
        description="Number of configurations for stochastic TDEP sampling. [Active only when phonon_method='tdep' and tdep_mode='stochastic'].",
    ),
    ParamSpec(
        name="tdep_md_steps",
        default=2000,
        type=int,
        aliases=("tdep_steps",),
        section="PHONON",
        category="3. TDEP Anharmonic Branch (Active only when phonon_method='tdep')",
        description="Total NVT steps for MD-based TDEP sampling. [Active only when phonon_method='tdep' and tdep_mode='md'].",
    ),
    ParamSpec(
        name="tdep_stride",
        default=20,
        type=int,
        aliases=("stride",),
        section="PHONON",
        category="3. TDEP Anharmonic Branch (Active only when phonon_method='tdep')",
        description="Frame sampling interval for MD-based TDEP trajectories. [Active only when phonon_method='tdep' and tdep_mode='md'].",
    ),
    ParamSpec(
        name="tdep_ridge_alpha",
        default=1e-4,
        type=float,
        aliases=("ridge_alpha",),
        section="PHONON",
        category="3. TDEP Anharmonic Branch (Active only when phonon_method='tdep')",
        description="L2 Tikhonov regularization factor for TDEP force fitting. [Active only when phonon_method='tdep'].",
    ),
    ParamSpec(
        name="tdep_timestep_fs",
        default=1.0,
        type=float,
        aliases=("timestep_fs", "dt_fs"),
        section="PHONON",
        category="3. TDEP Anharmonic Branch (Active only when phonon_method='tdep')",
        description="NVT integration step in fs; active only for TDEP MD.",
    ),
    ParamSpec(
        name="tdep_equilibration_steps",
        default=None,
        type=int,
        aliases=(),
        section="PHONON",
        category="3. TDEP Anharmonic Branch (Active only when phonon_method='tdep')",
        description="Discard MD snapshots before this integration step; None retains the historical first-30-percent discard.",
    ),
    ParamSpec(
        name="tdep_random_seed",
        default=42,
        type=int,
        aliases=(),
        section="PHONON",
        category="3. TDEP Anharmonic Branch (Active only when phonon_method='tdep')",
        description="Random seed for TDEP configurations and MD initialization/thermostat.",
    ),
    ParamSpec(
        name="tdep_max_iterations",
        default=1,
        type=int,
        aliases=(),
        section="PHONON",
        category="3. TDEP Anharmonic Branch (Active only when phonon_method='tdep')",
        description="Stochastic fit iterations; 1 preserves single-pass cost, >1 enables self-consistency.",
    ),
    ParamSpec(
        name="tdep_convergence_tol",
        default=1e-3,
        type=float,
        aliases=(),
        section="PHONON",
        category="3. TDEP Anharmonic Branch (Active only when phonon_method='tdep')",
        description="Relative IFC change required for stochastic self-consistency.",
    ),
    ParamSpec(
        name="tdep_mixing",
        default=0.5,
        type=float,
        aliases=(),
        section="PHONON",
        category="3. TDEP Anharmonic Branch (Active only when phonon_method='tdep')",
        description="Fraction of fitted IFCs used in the next sampling model; in (0,1].",
    ),
    ParamSpec(
        name="tdep_sampling_method",
        default="canonical",
        type=str,
        aliases=(),
        choices=["canonical", "legacy"],
        section="PHONON",
        category="3. TDEP Anharmonic Branch (Active only when phonon_method='tdep')",
        description="Harmonic normal-mode canonical sampling, or explicitly selected legacy isotropic probes.",
    ),
    ParamSpec(
        name="tdep_quantum_sampling",
        default=False,
        type=bool,
        aliases=(),
        section="PHONON",
        category="3. TDEP Anharmonic Branch (Active only when phonon_method='tdep')",
        description="Use Bose harmonic fluctuations, including zero-point motion; stochastic canonical sampling only.",
    ),
    ParamSpec(
        name="tdep_symmetrize",
        default=False,
        type=bool,
        aliases=(),
        section="PHONON",
        category="3. TDEP Anharmonic Branch (Active only when phonon_method='tdep')",
        description="Optional post-fit projection onto reference space-group operations compatible with the sampling cell.",
    ),
    # --------------------------------------------------------------------------
    # Category 4: Reciprocal Space Sampling & High-Symmetry Pathways
    # --------------------------------------------------------------------------
    ParamSpec(
        name="auto_kpath",
        default=True,
        type=bool,
        aliases=("phonon_auto_kpath", "auto_qpath", "automatic_kpath"),
        section="PHONON",
        category="4. Reciprocal Space Sampling & High-Symmetry Pathways",
        description="Automatically determine the standardized high-symmetry reciprocal q-path. [Active only when qpath_segments=None].",
    ),
    ParamSpec(
        name="qpath_spacing",
        default=0.02,
        type=float,
        aliases=("kpath_spacing", "path_spacing"),
        section="PHONON",
        category="4. Reciprocal Space Sampling & High-Symmetry Pathways",
        description="Linear resolution along high-symmetry band structure path segments (2*pi*Angstrom^-1).",
    ),
    ParamSpec(
        name="sort_bands",
        default=False,
        type=bool,
        section="PHONON",
        category="4. Reciprocal Space Sampling & High-Symmetry Pathways",
        description=(
            "Connect phonon bands by eigenvector overlap along each continuous "
            "q path. Restarts at path jumps."
        ),
    ),
    ParamSpec(
        name="qpath_segments",
        default=None,
        type=list,
        aliases=("path_segments", "qpath", "kpath"),
        section="PHONON",
        category="4. Reciprocal Space Sampling & High-Symmetry Pathways",
        description="Explicit high-symmetry Brillouin zone path definition (e.g., 'G-X-W-K-G-L'). [Overrides auto_kpath when specified].",
    ),
    ParamSpec(
        name="qpoint_mesh",
        default=[20, 20, 20],
        type=list,
        aliases=("q_mesh", "mesh", "phonon_mesh", "kmesh", "kpoint_mesh", "qmesh"),
        section="PHONON",
        category="4. Reciprocal Space Sampling & High-Symmetry Pathways",
        description=(
            "Uniform q mesh [N1, N2, N3]. Open axes use one point. "
            "Tetrahedra require >= 2 samples per periodic axis."
        ),
    ),
    ParamSpec(
        name="k_spacing",
        default=0.0,
        type=float,
        aliases=("kspacing", "q_spacing", "qspacing"),
        section="PHONON",
        category="4. Reciprocal Space Sampling & High-Symmetry Pathways",
        description="Maximum linear spacing between reciprocal mesh points (2*pi*Angstrom^-1). [Overrides qpoint_mesh when > 0.0].",
    ),
    # --------------------------------------------------------------------------
    # Category 5: Optional Properties & Visualization Deliverables
    # --------------------------------------------------------------------------
    ParamSpec(
        name="calculate_dos",
        default=True,
        type=bool,
        aliases=("dos", "phonon_dos", "calc_dos"),
        section="PHONON",
        category="5. Optional Properties & Visualization Deliverables",
        description="Master switch: compute the total and atom-projected phonon vibrational density of states.",
    ),
    ParamSpec(
        name="smearing_width",
        default=0.035,
        type=float,
        aliases=("smearing", "phonon_smearing", "sigma"),
        section="PHONON",
        category="5. Optional Properties & Visualization Deliverables",
        description="Energy smearing width (sigma) in THz for Gaussian DOS convolution. [Active only when calculate_dos=True].",
    ),
    ParamSpec(
        name="smearing_method",
        default="tetrahedron",
        type=str,
        choices=["tetrahedron", "blochl", "ltm", "gaussian", "lorentzian"],
        aliases=("dos_method",),
        section="PHONON",
        category="5. Optional Properties & Visualization Deliverables",
        description=(
            "DOS integration: tetrahedron or ltm for conservative linear bins, "
            "blochl for corrected projections, gaussian or lorentzian for broadening."
        ),
    ),
    ParamSpec(
        name="calculate_velocity",
        default=False,
        type=bool,
        aliases=("phonon_velocity", "velocity", "calc_velocity"),
        section="PHONON",
        category="5. Optional Properties & Visualization Deliverables",
        description="Compute analytical Hellmann-Feynman phonon group velocities d(omega)/d(q) along the reciprocal path.",
    ),
    ParamSpec(
        name="calculate_adp",
        default=False,
        type=bool,
        aliases=("phonon_adp", "adp", "calc_adp"),
        section="PHONON",
        category="5. Optional Properties & Visualization Deliverables",
        description="Master switch: integrate Brillouin-zone anisotropic atomic displacement parameters (ADP) and U_ij tensors.",
    ),
    ParamSpec(
        name="adp_temperatures",
        default=None,
        type=list,
        aliases=("adp_temps", "adp_t"),
        section="PHONON",
        category="5. Optional Properties & Visualization Deliverables",
        description="Explicit temperature grid in Kelvin for ADP evaluation (e.g., [100, 200, 300]). [Active only when calculate_adp=True].",
    ),
    ParamSpec(
        name="animate_band",
        default=None,
        type=str,
        aliases=("animate_bands", "band_to_animate", "animate_mode"),
        section="PHONON",
        category="5. Optional Properties & Visualization Deliverables",
        description="Master trigger: band index or slice expression to animate (e.g., '4', '1:3', 'all', ':'). Leave 'none' to disable.",
    ),
    ParamSpec(
        name="animate_qpoint",
        default="G",
        type=str,
        aliases=("animate_q", "qpoint_to_animate"),
        section="PHONON",
        category="5. Optional Properties & Visualization Deliverables",
        description="Target wavevector for animation: label ('G', 'X'), index ('1'), coordinates ('0.5 0 0.5'), or 'all'. [Active only when animate_band is set].",
    ),
    ParamSpec(
        name="animate_format",
        default="vesta",
        type=str,
        choices=["vesta", "axsf", "extxyz"],
        aliases=("animation_format", "anim_fmt"),
        section="PHONON",
        category="5. Optional Properties & Visualization Deliverables",
        description="Output file format for vibrational mode visualization ('vesta', 'axsf', 'extxyz'). [Active only when animate_band is set].",
    ),
    ParamSpec(
        name="animate_scale",
        default=1.0,
        type=float,
        aliases=("anim_scale", "vector_scale"),
        section="PHONON",
        category="5. Optional Properties & Visualization Deliverables",
        description="Displacement amplitude scaling factor for animation frames and vector arrows. [Active only when animate_band is set].",
    ),
    ParamSpec(
        name="output_phonon_plot",
        default=None,
        type=str,
        aliases=("output_plot",),
        section="PHONON",
        category="5. Optional Properties & Visualization Deliverables",
        description="Destination filename for the combined phonon dispersion and DOS diagnostic figure.",
    ),
    ParamSpec(
        name="output_fatband_plot",
        default=None,
        type=str,
        aliases=("fatband_plot",),
        section="PHONON",
        category="5. Optional Properties & Visualization Deliverables",
        description="Destination filename for the projected Fat-Bands figure.",
    ),
    ParamSpec(
        name="output_phonon_file",
        default=None,
        type=str,
        aliases=("output_file",),
        section="PHONON",
        category="5. Optional Properties & Visualization Deliverables",
        description="Destination path for the formatted ASCII phonon frequency and free energy report.",
        is_path=True,
    ),
    ParamSpec(
        name="output_fc_file",
        default=None,
        type=str,
        aliases=("fc_file", "output_fc"),
        section="PHONON",
        category="5. Optional Properties & Visualization Deliverables",
        description="IFC2 path. HDF5 and FORCE_CONSTANTS use Phonopy layout; .txt keeps legacy layout.",
        is_path=True,
    ),
    # --------------------------------------------------------------------------
    # Category 6: Declarative Atom Selection (AtomSelector Multi-Channel Syntax)
    # --------------------------------------------------------------------------
    ParamSpec(
        name="select_atoms",
        default=None,
        type=str,
        aliases=("atoms", "target_atoms", "project_atoms", "selected_atoms"),
        section="PHONON",
        category="6. Declarative Atom Selection & Fat-Bands Projection",
        description="AtomSelector syntax for projected Fat-Bands & PDOS. Use ',' for union and ';' for multiple channels (e.g., '1-2 ; 3-4').",
    ),
    ParamSpec(
        name="select_species",
        default=None,
        type=str,
        aliases=("species", "elements", "project_species"),
        section="PHONON",
        category="6. Declarative Atom Selection & Fat-Bands Projection",
        description="Chemical species filter for projected Fat-Bands & PDOS (e.g., 'Mo ; S' for separate Mo and S channels).",
    ),
    ParamSpec(
        name="select_x_range",
        default=None,
        type=str,
        aliases=("x_range",),
        section="PHONON",
        category="6. Declarative Atom Selection & Fat-Bands Projection",
        description="Cartesian X spatial bounding interval(s) in Angstroms (e.g., '0.0, 5.0 ; 5.0, 10.0').",
    ),
    ParamSpec(
        name="select_y_range",
        default=None,
        type=str,
        aliases=("y_range",),
        section="PHONON",
        category="6. Declarative Atom Selection & Fat-Bands Projection",
        description="Cartesian Y spatial bounding interval(s) in Angstroms.",
    ),
    ParamSpec(
        name="select_z_range",
        default=None,
        type=str,
        aliases=("z_range",),
        section="PHONON",
        category="6. Declarative Atom Selection & Fat-Bands Projection",
        description="Cartesian Z spatial bounding interval(s) in Angstroms (e.g., '0, 7.5 ; 7.5, 15.0' for bilayer splitting).",
    ),
    ParamSpec(
        name="channel_labels",
        default=None,
        type=list,
        aliases=("labels", "group_labels"),
        section="PHONON",
        category="6. Declarative Atom Selection & Fat-Bands Projection",
        description="Optional custom legend labels overriding auto-generated AtomGroup labels (e.g., ['Top Layer', 'Bottom Layer']).",
    ),
    ParamSpec(
        name="complement_channel",
        default=True,
        type=bool,
        aliases=("auto_bulk", "complement", "add_complement"),
        section="PHONON",
        category="6. Declarative Atom Selection & Fat-Bands Projection",
        description="Automatically append a complementary 'Bulk / Host' channel when a single partial group is selected.",
    ),
]

# Additional public controls consumed by the existing engine.
PHONON_SPECS.extend([
    ParamSpec(
        name='checkpoint_file', default='checkpoint.json', type=str,
        section='PHONON', description='Displacement checkpoint file.',
        is_path=True,
    ),
])

SPECS: List[ParamSpec] = PHONON_SPECS

DEFAULT_PHONON_PARAMS: Dict[str, Any] = specs_to_defaults(PHONON_SPECS)
PHONON_ALIASES: Dict[str, str] = specs_to_aliases(PHONON_SPECS)
_SPEC_MAP: Dict[str, ParamSpec] = {spec.name: spec for spec in PHONON_SPECS}


def _parse_integer_mesh(value: Any, name: str, allow_matrix: bool) -> List[Any]:
    """Parse and validate an integer reciprocal mesh or supercell matrix.

    Integer-valued floats remain accepted for backwards compatibility, but
    truncation of fractional dimensions is forbidden.  A 3x3 matrix is only
    permitted for the real-space supercell, not the q-point mesh.
    """
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lower() in ("none", "null", ""):
            raise ValueError(f"[Phonon Schema] '{name}' cannot be empty.")
        # Accept '4,4,4', '4x4x4', '[4 4 4]', and nested bracket matrices.
        tokens = [x for x in re.split(r"[,;\s\[\]()xX]+", stripped) if x]
        try:
            value = [float(x) for x in tokens]
        except ValueError as exc:
            raise ValueError(f"[Phonon Schema] Non-numeric '{name}': {value!r}") from exc
    arr = np.asarray(value)
    if arr.shape == (9,) and allow_matrix:
        arr = arr.reshape(3, 3)
    permitted = ((3,), (3, 3)) if allow_matrix else ((3,),)
    if arr.shape not in permitted:
        raise ValueError(f"[Phonon Schema] '{name}' must have shape {permitted}, got {arr.shape}.")
    try:
        numbers = np.asarray(arr, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"[Phonon Schema] '{name}' must contain integers.") from exc
    if not np.all(np.isfinite(numbers)) or not np.all(numbers == np.rint(numbers)):
        raise ValueError(f"[Phonon Schema] '{name}' must contain finite exact integers.")
    ints = numbers.astype(np.int64)
    if allow_matrix and ints.ndim == 2:
        determinant = float(np.linalg.det(ints.astype(float)))
        if abs(determinant) < 0.5 or abs(determinant - round(determinant)) > 1e-6:
            raise ValueError("[Phonon Schema] Supercell matrix must have nonzero integer determinant.")
        if determinant < 0.0:
            raise ValueError("[Phonon Schema] Supercell matrix must preserve lattice handedness (det > 0).")
    elif np.any(ints <= 0):
        raise ValueError(f"[Phonon Schema] '{name}' entries must be strictly positive.")
    return ints.tolist()


def _finite_number(value: Any, name: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    """Enforce physical bounds without silently accepting NaN or infinity."""
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"[Phonon Schema] '{name}' must be numeric.") from exc
    if not math.isfinite(result):
        raise ValueError(f"[Phonon Schema] '{name}' must be finite.")
    if positive and result <= 0.0:
        raise ValueError(f"[Phonon Schema] '{name}' must be strictly positive.")
    if nonnegative and result < 0.0:
        raise ValueError(f"[Phonon Schema] '{name}' must be non-negative.")
    return result




def determine_qmesh(
    lattice: np.ndarray,
    qpoint_mesh: Optional[Any] = None,
    k_spacing: float = 0.0,
) -> Tuple[int, int, int]:
    """Determine a three-dimensional uniform reciprocal sampling mesh.

    Parameters
    ----------
    lattice : array_like, shape (3, 3)
        Direct lattice vectors as ROWS, in Angstrom.
    qpoint_mesh : sequence or string, optional
        Explicit grid dimensions. For backward compatibility, an explicit
        mesh takes precedence over k_spacing when BOTH are passed here.
        The configuration resolver may handle the higher-level override rule.
    k_spacing : float
        Target upper bound on reciprocal spacing in inverse Angstrom.
        Reciprocal basis vectors include the 2*pi factor.

    Returns
    -------
    tuple of int
        Strictly positive reciprocal grid dimensions.
    """
    if qpoint_mesh is not None:
        return tuple(_parse_integer_mesh(qpoint_mesh, "qpoint_mesh", False))

    spacing = _finite_number(k_spacing, "k_spacing", nonnegative=True)
    if spacing > 0.0:
        lat = np.asarray(lattice, dtype=float)
        if lat.shape != (3, 3) or not np.all(np.isfinite(lat)):
            raise ValueError("[Phonon Schema] 'lattice' must be a finite 3x3 matrix.")
        if abs(float(np.linalg.det(lat))) < 1e-12:
            raise ValueError("[Phonon Schema] Singular lattice cannot define a reciprocal mesh.")
        # For the row-vector convention, reciprocal basis vectors are the
        # ROWS of 2*pi*(A^{-1})^T.
        b_recip = 2.0 * np.pi * np.linalg.inv(lat).T
        lengths = np.linalg.norm(b_recip, axis=1)
        return tuple(max(1, int(math.ceil(float(x) / spacing))) for x in lengths)

    return (20, 20, 20)


def resolve_phonon_params(user_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Normalize CANVAS phonon configuration without changing its public API.

    The original specification catalog, aliases, defaults, and compatibility
    keys are retained. Parsing is deterministic and validates shape, units,
    finite values, and physically meaningful sign constraints.

    Unknown application-level configuration keys remain passthrough fields
    for compatibility with external controllers.
    """
    resolved = dict(DEFAULT_PHONON_PARAMS)
    # Preserve None-valued optional selectors and do not share mutable defaults.
    for key, value in tuple(resolved.items()):
        if isinstance(value, list):
            resolved[key] = list(value)
        elif isinstance(value, dict):
            resolved[key] = dict(value)

    if user_params is None:
        user_params = {}
    if not isinstance(user_params, dict):
        raise TypeError("[Phonon Schema] user_params must be a dictionary or None.")

    # Canonical keys take precedence over aliases regardless of insertion order.
    # This prevents a legacy spelling from overwriting an explicitly supplied
    # modern parameter when both are present in the same input manifest.
    normalized = {}
    canonical_entries = []
    for key, value in user_params.items():
        raw_key = str(key).strip().lower()
        canonical = PHONON_ALIASES.get(raw_key, raw_key)
        if canonical == raw_key:
            canonical_entries.append((canonical, value))
        else:
            normalized[canonical] = value
    normalized.update(canonical_entries)

    for canonical, val in normalized.items():
        if canonical in ("supercell_matrix", "qpoint_mesh"):
            if val is None or (isinstance(val, str) and val.strip().lower() in ("none", "null")):
                raise ValueError(f"[Phonon Schema] '{canonical}' cannot be None.")
            resolved[canonical] = _parse_integer_mesh(val, canonical, canonical == "supercell_matrix")
        elif canonical in ("laser_wavelength_nm", "spectrum_half_window"):
            resolved[canonical] = _finite_number(val, canonical, positive=True)
        elif canonical == "auto_plot":
            resolved[canonical] = _parse_bool(val, canonical)
        elif canonical == "asr_type" and str(val).strip().lower() in (
            "none", "false", "off"
        ):
            # The INI reader converts bare none/off into None/False.
            resolved[canonical] = "none"
        elif canonical == "adp_temperatures":
            if val is None or (isinstance(val, str) and val.strip().lower() in ("none", "null")):
                resolved[canonical] = None
            else:
                if isinstance(val, str):
                    items = [x for x in re.split(r"[,;\s\[\]()]+", val) if x]
                elif isinstance(val, (list, tuple, np.ndarray)):
                    items = list(val)
                else:
                    items = [val]
                resolved[canonical] = [_finite_number(x, "adp_temperatures", nonnegative=True) for x in items]
                if not resolved[canonical]:
                    raise ValueError("[Phonon Schema] 'adp_temperatures' cannot be empty.")
        elif canonical == "channel_labels":
            if val is None or (isinstance(val, str) and val.strip().lower() in ("none", "null")):
                resolved[canonical] = None
            elif isinstance(val, str):
                resolved[canonical] = [x.strip() for x in val.split(";") if x.strip()]
            else:
                resolved[canonical] = [str(x) for x in val] if isinstance(val, (list, tuple)) else [str(val)]
        elif canonical in ("select_x_range", "select_y_range", "select_z_range"):
            if val is None or (isinstance(val, str) and val.strip().lower() in ("none", "null")):
                resolved[canonical] = None
            elif isinstance(val, (list, tuple)) and len(val) == 2:
                resolved[canonical] = f"{val[0]}, {val[1]}"
            else:
                resolved[canonical] = str(val)
        elif canonical in _SPEC_MAP:
            spec = _SPEC_MAP[canonical]
            if val is None or (
                isinstance(val, str)
                and val.strip().lower() in ("none", "null")
                and (spec.choices is None or val.strip().lower() not in spec.choices)
            ):
                resolved[canonical] = None
            elif spec.type is bool:
                resolved[canonical] = _parse_bool(val, canonical)
            else:
                resolved[canonical] = spec.cast(val)
        else:
            resolved[canonical] = val

    for name in ("finite_disp", "force_tol", "smearing_width", "symmetry_prec", "hermitian_tol", "qpath_spacing", "tdep_timestep_fs", "tdep_convergence_tol", "tdep_mixing"):
        resolved[name] = _finite_number(resolved[name], name, positive=True)
    for name in ("temperature_k", "k_spacing", "tdep_ridge_alpha"):
        resolved[name] = _finite_number(resolved[name], name, nonnegative=True)
    for name in ("tdep_samples", "tdep_md_steps", "tdep_stride", "tdep_max_iterations"):
        value = resolved[name]
        if isinstance(value, bool) or int(value) != float(value) or int(value) <= 0:
            raise ValueError(f"[Phonon Schema] '{name}' must be a positive integer.")
        resolved[name] = int(value)

    for name in ("tdep_equilibration_steps", "tdep_random_seed"):
        value = resolved[name]
        if value is not None:
            if isinstance(value, bool) or int(value) != float(value) or int(value) < 0:
                raise ValueError(f"[Phonon Schema] '{name}' must be a nonnegative integer or None.")
            resolved[name] = int(value)
    if resolved["tdep_timestep_fs"] > 20 or resolved["tdep_mixing"] > 1:
        raise ValueError("[Phonon Schema] TDEP timestep must be <=20 fs and mixing <=1.")

    # Validate default values as well as explicit inputs. A missing user value
    # must never bypass type/shape checks.
    resolved["supercell_matrix"] = _parse_integer_mesh(resolved["supercell_matrix"], "supercell_matrix", True)
    resolved["qpoint_mesh"] = _parse_integer_mesh(resolved["qpoint_mesh"], "qpoint_mesh", False)

    for key in ("phonon_method", "asr_type", "tdep_mode", "tdep_sampling_method", "smearing_method", "animate_format"):
        value = resolved[key]
        if not isinstance(value, str):
            raise ValueError(f"[Phonon Schema] '{key}' must be a string.")
        value = value.strip().lower()
        choices = _SPEC_MAP[key].choices
        if choices is not None and value not in choices:
            raise ValueError(f"[Phonon Schema] Unsupported '{key}'={value!r}; choose from {choices}.")
        resolved[key] = value

    for name in ("volume_step", "soft_amplitude", "soft_threshold"):
        resolved[name] = _finite_number(resolved[name], name, positive=True)
    if resolved["volume_step"] >= 1:
        raise ValueError("volume_step must be a fractional change between 0 and 1.")
    steps = resolved["raman_steps"]
    if steps is not None:
        if resolved["raman_file"]:
            raise ValueError("Choose raman_steps or raman_file, not both.")
        values = np.asarray(steps, float)
        if (values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all()
                or (values <= 0).any() or len(np.unique(values)) != len(values)):
            raise ValueError("raman_steps requires distinct positive displacements.")
        resolved["raman_steps"] = values.tolist()
    optical = resolved["calculate_ir"] or resolved["raman_file"] or steps is not None
    pairs = resolved["optical_polarizations"]
    if pairs is not None:
        vectors = np.asarray(pairs, float)
        if (not optical or vectors.ndim != 1 or not vectors.size or vectors.size % 6
                or not np.isfinite(vectors).all() or not np.allclose(
                    np.linalg.norm(vectors.reshape(-1, 3), axis=1), 1.)):
            raise ValueError("Supply unit vector pairs with an IR or Raman source.")
        resolved["optical_polarizations"] = vectors.tolist()
    temps = resolved["optical_temperatures"]
    if temps is not None:
        values = np.asarray(temps, float)
        if (pairs is None or values.ndim != 1 or not len(values)
                or not np.isfinite(values).all() or (values < 0).any()
                or (np.diff(values) <= 0).any()):
            raise ValueError("Use increasing temperatures with optical_polarizations.")
        resolved["optical_temperatures"] = values.tolist()
    width = resolved["optical_resolution_thz"]
    if width is not None:
        if not optical:
            raise ValueError("An optical resolution requires an IR or Raman source.")
        resolved["optical_resolution_thz"] = _finite_number(
            width, "optical_resolution_thz", positive=True
        )
    if resolved["nac_direction"] is not None and optical:
        raise ValueError("Omit nac_direction for analytic Gamma optical spectra.")
    if resolved["nac_sheet_file"]:
        if (resolved["nac_born_file"] or resolved["nac_direction"] is not None
                or optical or resolved["scattering_qpoints"] is not None
                or resolved["spectrum_file"] or resolved["calculate_gruneisen"]
                or resolved["calculate_velocity"] or resolved["calculate_adp"]):
            raise ValueError("Use a separate long-wave sheet NAC calculation.")
        resolved["auto_kpath"] = False
        resolved["auto_relax"] = False
    if resolved["calculate_ir"] and not resolved["nac_born_file"]:
        raise ValueError("calculate_ir requires nac_born_file with full Born tensors.")
    if (resolved["raman_file"] or steps is not None
            or resolved["scattering_qpoints"] is not None):
        resolved["auto_kpath"] = False
        resolved["auto_relax"] = False
    if resolved["scattering_qpoints"] is not None:
        points = np.asarray(resolved["scattering_qpoints"], dtype=float)
        if (points.ndim != 1 or not points.size or points.size % 3
                or not np.isfinite(points).all()):
            raise ValueError("scattering_qpoints requires finite full Q triples.")
        resolved["scattering_qpoints"] = points.tolist()
    if resolved["spectrum_file"] or resolved["spectrum_qpoints"] is not None:
        if not resolved["spectrum_file"] or resolved["spectrum_qpoints"] is None:
            raise ValueError("Specify spectrum_file and spectrum_qpoints together.")
        if resolved["phonon_method"] != "fd" or resolved["nac_born_file"]:
            raise ValueError("MD spectra require harmonic IFCs without fixed NAC.")
        points = np.asarray(resolved["spectrum_qpoints"], float)
        if points.ndim != 1 or not points.size or points.size % 3:
            raise ValueError("spectrum_qpoints requires a flat list of q triples.")
        matrix = np.asarray(resolved["supercell_matrix"])
        if matrix.ndim == 1:
            matrix = np.diag(matrix)
        indices = points.reshape(-1, 3) @ matrix.T
        if not np.isfinite(points).all() or not np.allclose(
            indices, np.rint(indices), atol=1e-7, rtol=0
        ):
            raise ValueError("Each spectrum q must be commensurate with the supercell.")
        resolved["spectrum_qpoints"] = points.tolist()
    if resolved["polarization_axis"] not in ("x", "y", "z"):
        raise ValueError("polarization_axis must be x, y or z.")
    if resolved["calculate_gruneisen"] and (
        resolved["input_fc_file"] or resolved["nac_born_file"]
        or resolved["phonon_method"] != "fd"
    ):
        raise ValueError("Volume scans require FD with a potential and no fixed NAC.")
    if resolved["relax_soft_mode"] and resolved["input_fc_file"]:
        raise ValueError("Soft-mode relaxation requires a potential and native IFCs.")
    if resolved["layer_ids"] is not None:
        from canvas.phonon.mode_analysis import layer_indices

        resolved["layer_ids"] = layer_indices(resolved["layer_ids"]).tolist()
    if resolved["soft_mode"] is not None:
        pair = np.asarray(resolved["soft_mode"], float)
        if pair.shape != (2,) or not np.all(
            np.isfinite(pair) & (pair >= 1) & (pair == np.floor(pair))
        ):
            raise ValueError("soft_mode requires two positive integers [q, band].")
        resolved["soft_mode"] = [int(x) for x in pair]
    if bool(resolved["input_fc_file"]) != bool(resolved["ifc_supercell_file"]):
        raise ValueError("Specify input_fc_file and ifc_supercell_file together.")
    if resolved["nac_direction"] is not None:
        if not resolved["nac_born_file"] or len(resolved["nac_direction"]) != 3:
            raise ValueError("nac_direction requires a Born file and three reciprocal coordinates.")
        resolved["nac_direction"] = [_finite_number(x, "nac_direction") for x in resolved["nac_direction"]]
    if resolved["atomic_masses"] is not None:
        if not resolved["atomic_masses"]:
            raise ValueError("atomic_masses must contain one positive mass per primitive atom.")
        resolved["atomic_masses"] = [
            _finite_number(x, "atomic_masses", positive=True) for x in resolved["atomic_masses"]
        ]
    if resolved["nac_born_file"] and resolved["calculate_velocity"]:
        raise ValueError("Analytical group velocities with Wang NAC are not supported.")
    if resolved["calculate_adp"] and resolved["nac_born_file"]:
        raise ValueError("ADP with Wang NAC is not supported.")
    if resolved["asr_type"] == "stress_free" and resolved["phonon_method"] != "fd":
        raise ValueError("[Phonon Schema] asr_type='stress_free' requires phonon_method='fd'.")

    if resolved["tdep_sampling_method"] == "legacy" and (
            resolved["tdep_quantum_sampling"] or resolved["tdep_max_iterations"] > 1):
        raise ValueError("[Phonon Schema] Quantum/self-consistent TDEP sampling requires 'canonical'.")

    # NB: k_spacing overrides qpoint_mesh in high-level documentation, but
    # computing a reciprocal mesh requires the *actual* lattice. No lattice is
    # available in this parser. The engine must call determine_qmesh(lattice,
    # None, k_spacing) when k_spacing > 0. It must not silently use the default
    # qpoint_mesh in that case.

    # Preserve the established backward-compatibility alias keys. Their values
    # reference the fully validated canonical parameters.
    for alias, canonical in (
        ("disp_step", "finite_disp"), ("displacement", "finite_disp"),
        ("disp", "finite_disp"), ("phonon_disp", "finite_disp"),
        ("supercell", "supercell_matrix"), ("sc", "supercell_matrix"),
        ("symprec", "symmetry_prec"), ("sym_prec", "symmetry_prec"),
        ("qmesh", "qpoint_mesh"), ("kmesh", "qpoint_mesh"),
        ("smearing", "smearing_width"), ("sigma", "smearing_width"),
        ("tdep_temperature", "temperature_k"), ("temperature", "temperature_k"),
    ):
        resolved[alias] = resolved[canonical]
    shift = np.asarray(resolved["qpoint_shift"], dtype=float)
    if (
        shift.shape != (3,)
        or not np.all(np.isfinite(shift))
        or np.any((shift < 0) | (shift >= 1))
    ):
        raise ValueError("qpoint_shift must contain three finite values in [0, 1).")
    resolved["qpoint_shift"] = shift.tolist()
    resolved["derivative_method"] = requested_method(resolved)
    return resolved


def generate_template(output_filename: Union[str, Path] = "task.in") -> Path:
    """Generate the documented configuration template using the established IO API."""
    from canvas.io.template import generate_template as _generate
    return _generate(task="phonon", output_filename=output_filename, custom_specs=PHONON_SPECS)


__all__ = [
    "TASK_NAME", "TASK_ALIASES", "TASK_DESCRIPTION", "PHONON_SPECS", "SPECS",
    "PHONON_ALIASES", "DEFAULT_PHONON_PARAMS", "determine_qmesh",
    "resolve_phonon_params", "generate_template",
]
