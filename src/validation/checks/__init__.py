"""Register comparisons by domain without importing the numerical engines."""

from . import kinetics, materials, models, reports, response  # noqa: F401
from .registry import CHECKS as CHECKS
