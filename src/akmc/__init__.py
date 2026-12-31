"""Off-lattice adaptive kinetic Monte Carlo."""

from .schema import resolve_akmc_params

__all__ = ["AKMCEngine", "AKMCPlotter", "AKMCResult", "resolve_akmc_params"]


def __getattr__(name):
    """Keep task and template discovery independent of numerical backends."""
    if name == "AKMCEngine":
        from .engine import AKMCEngine

        return AKMCEngine
    if name == "AKMCResult":
        from .result import AKMCResult

        return AKMCResult
    if name == "AKMCPlotter":
        from .plotter import AKMCPlotter

        return AKMCPlotter
    raise AttributeError(name)
