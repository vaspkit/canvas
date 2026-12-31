"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Package: canvas.sscha

Quantum Self-Consistent Harmonic Approximation (SSCHA) module for strongly
anharmonic crystals, soft-mode stabilization, and finite-temperature lattice dynamics.
"""

from __future__ import annotations

from canvas.sscha.correlation import SupercellCorrelationMatrix
from canvas.sscha.engine import SSCHAEngine
from canvas.sscha.ensemble import StochasticFCExtractor
from canvas.sscha.plotter import SSCHAPlotter
from canvas.sscha.result import SSCHAResult, seed_intervals, centroid_curvature
from canvas.sscha.schema import (
    DEFAULT_SSCHA_PARAMS,
    SSCHA_ALIASES,
    resolve_sscha_params,
)

__all__ = [
    "SupercellCorrelationMatrix",
    "StochasticFCExtractor",
    "SSCHAEngine",
    "SSCHAResult",
    "centroid_curvature",
    "seed_intervals",
    "SSCHAPlotter",
    "DEFAULT_SSCHA_PARAMS",
    "SSCHA_ALIASES",
    "resolve_sscha_params",
]