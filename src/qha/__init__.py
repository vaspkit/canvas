"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.qha
Author: CANVAS Core Development Team

Quasi-Harmonic Approximation (QHA) Module:
Connecting harmonic lattice dynamics with finite-temperature thermodynamic
constitutive equations of state, thermal expansion, and anharmonic heat capacities.
"""

from .expansion import biaxial_expansion, modal_expansion, sheet_expansion
from canvas.qha.engine import QHAEngine
from canvas.qha.plotter import QHAPlotter, plot_qha
from canvas.qha.result import QHAResult
from canvas.qha.schema import (
    DEFAULT_QHA_PARAMS,
    QHA_ALIASES,
    QHA_SPECS,
    generate_template,
    resolve_qha_params,
)

__all__ = [
    "sheet_expansion",
    "biaxial_expansion",
    "modal_expansion",
    "QHAEngine",
    "QHAResult",
    "QHAPlotter",
    "plot_qha",
    "QHA_SPECS",
    "DEFAULT_QHA_PARAMS",
    "QHA_ALIASES",
    "resolve_qha_params",
    "generate_template",
]