"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.anharmonic
Author: CANVAS Core Development Team

Public API Gateway:
===================
Exports core anharmonic engine, result data structures, scattering solvers,
and publication-grade plotting facades.
"""

from canvas.anharmonic.engine import AnharmonicEngine, IFC3Engine
from canvas.anharmonic.plotter import AnharmonicPlotter, LAYOUT_CONFIG, plot_anharmonic
from canvas.anharmonic.modal import allen_feldman, conductivity_decomposition, wigner_conductivity
from canvas.anharmonic.quartic import fit_cell_quartic
from canvas.anharmonic.result import AnharmonicResult
from canvas.anharmonic.scattering import ThreePhononScatteringEngine
from canvas.anharmonic.schema import DEFAULT_ANHARMONIC_PARAMS, resolve_anharmonic_params
from canvas.anharmonic.triplets import AnharmonicTripletEngine

__all__ = [
    "AnharmonicEngine",
    "IFC3Engine",
    "AnharmonicResult",
    "fit_cell_quartic",
    "wigner_conductivity",
    "allen_feldman",
    "conductivity_decomposition",
    "ThreePhononScatteringEngine",
    "AnharmonicTripletEngine",
    "AnharmonicPlotter",
    "LAYOUT_CONFIG",
    "plot_anharmonic",
    "DEFAULT_ANHARMONIC_PARAMS",
    "resolve_anharmonic_params",
]