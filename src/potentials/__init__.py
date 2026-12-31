"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.potentials
Author: CANVAS Core Development Team

Description:
============
Unified Potential Energy Surface (PES) Interface, Registry, and Factory Module.

Features:
---------
1. PEP 562 Lazy Loading:
   Heavy machine-learning backends (PyTorch, MACE, CUDA runtimes) are not imported
   at package import time. They are deferred until explicit class instantiation.
2. Backwards-Compatible API:
   Supports family, legacy and package-level imports:
       `from canvas.potentials.mlip import MACEPotential`
       `from canvas.potentials.mace import MACEPotential`
       `from canvas.potentials import MACEPotential`
   and factory instantiation:
       `pot = get_potential("mace", model_path="model.pt")`
3. Extensible Registry:
   Provides a clean registration point (`register_potential`) to mount additional
   backends (e.g., NEP, CHGNet, SevenNet, DeepMD) without modifying existing callers.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Type, Union

from canvas.potentials import _compat  # Register legacy import paths.
from canvas.potentials.base import BasePotential
from canvas.potentials.mlip.ml import ML_TYPES, MLCalculatorPotential
from canvas.potentials.capabilities import check_potential


# =============================================================================
# Deferred Loader Callbacks
# =============================================================================

def _load_lennard_jones() -> Type[BasePotential]:
    """Dynamically loads and returns the LennardJonesPotential class."""
    from canvas.potentials.empirical.lennard_jones import LennardJonesPotential
    return LennardJonesPotential


def _load_sw() -> Type[BasePotential]:
    from canvas.potentials.empirical.sw import SWPotential
    return SWPotential


def _load_tersoff() -> Type[BasePotential]:
    from canvas.potentials.empirical.tersoff import TersoffPotential
    return TersoffPotential


def _load_meam() -> Type[BasePotential]:
    from canvas.potentials.empirical.meam import MEAMPotential
    return MEAMPotential


def _load_gpw() -> Type[BasePotential]:
    from canvas.potentials.dft.gpw import GPWPotential
    return GPWPotential


def _load_vasp() -> Type[BasePotential]:
    from canvas.potentials.dft.vasp import VASPPotential
    return VASPPotential


def _load_eam() -> Type[BasePotential]:
    from canvas.potentials.empirical.eam import EAMPotential
    return EAMPotential


def _load_mace_field() -> Type[BasePotential]:
    from canvas.potentials.mlip.mace_field import MACEFieldPotential
    return MACEFieldPotential


def _load_mace() -> Type[BasePotential]:
    """Dynamically imports and returns the MACEPotential class."""
    try:
        from canvas.potentials.mlip.mace import MACEPotential
        return MACEPotential
    except ImportError as exc:
        raise ImportError(
            "[CANVAS Potentials] Failed to import MACE potential evaluator. "
            "Install CANVAS with the mace extra.\n"
            f"Original Error: {exc}"
        ) from exc


def _load_hyff() -> Type[BasePotential]:
    """Import the adapter without importing the optional HyFF runtime."""
    from .mlip.hyff import HyFFPotential

    return HyFFPotential


# Registry mapping canonical keys to deferred loader callables
_POTENTIAL_REGISTRY: Dict[str, Callable[[], Type[BasePotential]]] = {
    **dict.fromkeys(ML_TYPES, lambda: MLCalculatorPotential),
    "meam": _load_meam,
    "sw": _load_sw,
    "tersoff": _load_tersoff,
    "eam": _load_eam,
    "gpw": _load_gpw,
    "vasp": _load_vasp,
    "lj": _load_lennard_jones,
    "lennard_jones": _load_lennard_jones,
    "lennardjones": _load_lennard_jones,
    "hyff": _load_hyff,
    "mace_field": _load_mace_field,
    "mace": _load_mace,
    "mace_mp": _load_mace,
}
_BUILTIN_LOADERS = _POTENTIAL_REGISTRY.copy()


# =============================================================================
# Factory API & Registry Management
# =============================================================================

def register_potential(
    name: str,
    loader: Union[Type[BasePotential], Callable[[], Type[BasePotential]]],
) -> None:
    """
    Registers a new potential evaluator class or loader callable into CANVAS.

    Args:
        name (str): Unique identifier key for the potential model (case-insensitive).
        loader (Union[Type[BasePotential], Callable[[], Type[BasePotential]]]):
            Subclass of `BasePotential` or a zero-argument callable returning the subclass.

    Raises:
        TypeError: If the loader does not conform to the `BasePotential` interface.
    """
    key = str(name).strip().lower()
    if not key or key in {"none", "null", "false"}:
        raise ValueError("A potential must have a non-reserved name")
    if not callable(loader) or (
        isinstance(loader, type) and not issubclass(loader, BasePotential)
    ):
        raise TypeError(
            f"[register_potential] Expected BasePotential subclass or factory callable, "
            f"received '{type(loader).__name__}'."
        )

    if key in _POTENTIAL_REGISTRY:
        warnings.warn(
            f"Replacing registered potential {key!r} in this process",
            UserWarning,
            stacklevel=2,
        )
    _POTENTIAL_REGISTRY[key] = (lambda: loader) if isinstance(loader, type) else loader


def list_available_potentials() -> List[str]:
    """
    Returns a sorted list of registered potential identifier strings.

    Returns:
        List[str]: Canonical keys of all supported potential models.
    """
    return sorted(list(set(_POTENTIAL_REGISTRY.keys())))


def get_potential(
    potential_type: Optional[str] = None,
    **kwargs: Any,
) -> Optional[BasePotential]:
    """
    Factory constructor for interatomic potential evaluators.

    Args:
        potential_type (Optional[str]):
            Canonical name of the target potential model (e.g., 'mace', 'lj').
            Passing None, '', or 'none' returns None (enabling pure geometric modes).
        **kwargs (Any):
            Built-ins accept tensor_dtype (auto, float32 or float64).
            Other arguments are forwarded to the resolved constructor.

    Returns:
        Optional[BasePotential]: Instantiated potential object, or None.

    Raises:
        ValueError: If an unrecognized potential identifier is supplied.
        FileNotFoundError: If a required local potential file is missing.
            Backend exceptions propagate; no default potential is substituted.
    """
    if potential_type is None:
        return None

    key = str(potential_type).strip().lower()
    if key in ("", "none", "null", "false"):
        return None

    if key not in _POTENTIAL_REGISTRY:
        supported = ", ".join(f"'{k}'" for k in sorted(_POTENTIAL_REGISTRY.keys()))
        raise ValueError(
            f"[get_potential] Unsupported potential type: '{potential_type}'.\n"
            f"Available options are: [{supported}]."
        )

    loader = _POTENTIAL_REGISTRY[key]
    target_cls = loader()
    if loader is _BUILTIN_LOADERS.get(key):
        from .precision import configure_precision, resolve_dtype

        dtype = resolve_dtype(kwargs.pop("tensor_dtype", "auto"))
        alias = resolve_dtype(kwargs.pop("dtype", "auto"))
        if dtype != "auto" and alias not in ("auto", dtype):
            raise ValueError("Conflicting tensor_dtype and dtype")
        if dtype == "auto":
            dtype = alias
        if key in ("gpw", "vasp", "hyff"):
            return target_cls(tensor_dtype=dtype, **kwargs)
        if key in ("mace", "mace_mp", "mace_field"):
            return target_cls(dtype=resolve_dtype(dtype, "float64"), **kwargs)
        if target_cls is MLCalculatorPotential:
            return configure_precision(target_cls(key, **kwargs), dtype)
    else:
        if not isinstance(target_cls, type) or not issubclass(target_cls, BasePotential):
            raise TypeError(f"Loader for {key!r} must return a BasePotential subclass")
        return target_cls(**kwargs)
    if key == "meam" and target_cls is _load_meam():
        kwargs.setdefault("meam_elements", None)
        kwargs.setdefault("library_file", None)
    return configure_precision(target_cls(**kwargs), dtype)


# =============================================================================
# PEP 562 Module Attribute Interception
# =============================================================================

def __getattr__(name: str) -> Any:
    """
    Enables backwards-compatible direct class imports from the package root:
        `from canvas.potentials import MACEPotential`
    without incurring top-level dependency import penalties.
    """
    if name == "GPWPotential":
        return _load_gpw()
    if name == "VASPPotential":
        return _load_vasp()
    if name == "SWPotential":
        return _load_sw()
    if name == "MEAMPotential":
        return _load_meam()
    if name == "TersoffPotential":
        return _load_tersoff()
    if name == "EAMPotential":
        return _load_eam()
    if name == "LennardJonesPotential":
        return _load_lennard_jones()
    if name == "HyFFPotential":
        return _load_hyff()
    if name == "MACEFieldPotential":
        return _load_mace_field()
    if name == "MACEPotential":
        return _load_mace()

    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


__all__ = [
    "BasePotential",
    "check_potential",
    "GPWPotential",
    "VASPPotential",
    "EAMPotential",
    "SWPotential",
    "MEAMPotential",
    "TersoffPotential",
    "get_potential",
    "register_potential",
    "list_available_potentials",
    "LennardJonesPotential",
    "MACEPotential",
    "MACEFieldPotential",
    "HyFFPotential",
]
