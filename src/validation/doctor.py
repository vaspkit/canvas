"""Compatibility imports for the original potential assessment API."""

from .assessment import _hessian, run_assessment as run_doctor

__all__ = ["run_doctor"]
