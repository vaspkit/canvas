"""Public API for the CANVAS phonon package.

This package exposes its established harmonic, finite-temperature, anharmonic,
and visualization entry points through a single import location::

    from canvas.phonon import PhononEngine, StrictPhononSolver

Compatibility contract
----------------------
* All historically exported names and their import paths are preserved.
* Imports remain eager, matching the original package initialization behavior.
* The package initializer does not modify numerical settings, validate scientific
  results, or silently replace implementations; those responsibilities belong to
  their respective modules.
* Optional third-party dependencies are not hidden behind blanket exception
  handlers: missing dependencies should produce actionable import errors.

Numerical conventions
---------------------
Harmonic IFC2 is expressed in eV/angstrom**2; the solver reports phonon
frequencies in THz. The DOS integrator's ``tetrahedron`` and ``ltm`` selections
use linear tetrahedra. Its ``blochl`` selection retains the same total DOS and
adds the occupation-weight derivative correction to projected DOS. Corrected
individual projector channels can contain signed spectral contributions.
"""

from __future__ import annotations

# Higher-order force constants. This is the historical canvas.phonon.anharmonic
# entry point; it is intentionally distinct from canvas.anharmonic.
from canvas.phonon.anharmonic import AnharmonicEngine, IFC3Engine

# Finite-displacement construction of harmonic interatomic force constants.
from canvas.phonon.displacement import DisplacementRunner

# Brillouin-zone integration of total and projected phonon density of states.
from canvas.phonon.dos import PhononDosIntegrator

# Main harmonic phonon workflow and force-constant data contract.
from canvas.phonon.engine import PhononEngine
from canvas.phonon.force_constants import StrictForceConstants
from canvas.phonon.interchange import (
    read_force_constants,
    read_full_force_constants,
    write_force_constants,
)
from canvas.phonon.topology import boundary_projection, gap_candidates, subspace_topology
from canvas.phonon.nac import SheetNAC, WangNAC
from canvas.phonon.response import (
    optical_series, polarized_lines, raman_derivatives, richardson_raman,
)

# Plotting facade: preserve both the class and all historical function aliases.
from canvas.phonon.plotter import (
    PhononPlotter,
    plot_fatband,
    plot_phonon,
    plot_thermo,
    plot_velocity,
    plot_tdep_comparison,
)

# Results, configuration objects, and their public helpers.
from canvas.phonon.result import PhononResult
from canvas.phonon.schema import (
    DEFAULT_PHONON_PARAMS,
    PHONON_ALIASES,
    PHONON_SPECS,
    determine_qmesh,
    generate_template,
    resolve_phonon_params,
)

# Eigenproblem, finite-temperature force-constant fitting, and validation.
from canvas.phonon.solver import StrictPhononSolver
from canvas.phonon.tdep import TDEPEngine
from canvas.phonon.verification import PhononVerificationSuite

# Preserve the existing public export set and ordering for downstream clients.
__all__ = [
    "PhononEngine",
    "PhononResult",
    "StrictPhononSolver",
    "StrictForceConstants",
    "read_force_constants",
    "read_full_force_constants",
    "write_force_constants",
    "subspace_topology",
    "boundary_projection",
    "gap_candidates",
    "SheetNAC",
    "raman_derivatives",
    "richardson_raman",
    "optical_series",
    "polarized_lines",
    "WangNAC",
    "PhononDosIntegrator",
    "DisplacementRunner",
    "PhononVerificationSuite",
    "TDEPEngine",
    "AnharmonicEngine",
    "IFC3Engine",
    "PhononPlotter",
    "plot_phonon",
    "plot_fatband",
    "plot_thermo",
    "plot_velocity",
    "plot_tdep_comparison",
    "PHONON_SPECS",
    "DEFAULT_PHONON_PARAMS",
    "PHONON_ALIASES",
    "determine_qmesh",
    "resolve_phonon_params",
    "generate_template",
]
