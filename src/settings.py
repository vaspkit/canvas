"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Global package metadata, release tracking, and default execution settings.

This module acts as the single source of truth for software versioning,
institutional authorship, public repository URLs, and framework-wide
runtime defaults. It is strictly free of external third-party dependencies
to enable safe inspection during package setup and build pipelines.
"""

from __future__ import annotations

from typing import Final

# ==============================================================================
# Package Metadata & Distribution Information
# ==============================================================================
__version__: Final[str] = "1.1.0"
__date__: Final[str] = "2027-02-01"
__author__: Final[str] = "VASPKIT Group"
__affiliation__: Final[str] = "VASPKIT Core Architecture Team"
__url__: Final[str] = "https://atomkit.cn/"
__description__: Final[str] = (
    "Computational Atomistic Neural-network Versatile Analysis Suite"
)

# ==============================================================================
# Global File & I/O Defaults
# ==============================================================================
DEFAULT_MANIFEST: Final[str] = "task.in"
DEFAULT_STRUCTURE: Final[str] = "POSCAR"
DEFAULT_RELAXED_STRUCTURE: Final[str] = "relaxed.vasp"
DEFAULT_PREFIX: Final[str] = "canvas"
DEFAULT_OUTPUT_LOG: Final[str] = "report.txt"
DEFAULT_OUTPUT_TRAJ: Final[str] = "trajectory.xyz"

# ==============================================================================
# Numerical Computation & Tensor Precision Defaults
# ==============================================================================
DEFAULT_DEVICE: Final[str] = "cpu"
DEFAULT_DTYPE: Final[str] = "float64"
DEFAULT_PBC_DIMENSION: Final[int] = 3
