"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Master Structural Relaxation Execution Engine conforming to the CANVAS Facade.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, Optional

from canvas.core.structure import Structure
from canvas.potentials.base import BasePotential
from canvas.potentials.capabilities import check_applicability
from canvas.relax.optimizer import StructureOptimizer
from canvas.relax.result import RelaxResult
from canvas.relax.schema import resolve_relax_params


class RelaxEngine:
    """
    High-level orchestration engine for ground-state crystal relaxation
    and thermodynamic enthalpy minimization.
    """

    def __init__(
        self,
        struct: Structure,
        potential: BasePotential,
        params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        merged_params = (params or {}).copy()
        merged_params.update(kwargs)
        self.params: Dict[str, Any] = resolve_relax_params(merged_params)
        from canvas.io.plot_runtime import automatic_plot

        self._auto_plot = automatic_plot(merged_params)

        self.struct: Structure = Structure.coerce(struct).copy()
        self.potential: BasePotential = potential
        check_applicability(potential, "relax")
        self.output_prefix: str = str(self.params.get("output_prefix", "relax"))

        self.optimizer = StructureOptimizer(
            init_struct=self.struct,
            potential=self.potential,
            params=self.params,
        )

    @classmethod
    def run_many(cls, structures, potential, directory, params=None):
        """Relax independent initial geometries in separate case directories.

        Return one RelaxResult per input, including non-converged structures.
        Use num_workers for CPU parallelism. Each line search stays serial.
        """
        from canvas.relax.sampling import run_independent

        options = resolve_relax_params(params)
        cases = ((structure, options) for structure in structures)
        return run_independent(cls, cases, potential, directory, options)

    def run(self) -> RelaxResult:
        """
        Executes structural minimization, produces the RelaxResult container,
        and triggers standard automated persistence.
        """
        from canvas.io.config_paths import check_results

        check_results(dict(self.params, task_type="relax", auto_plot=self._auto_plot))
        self.optimizer.run()
        result: Optional[RelaxResult] = self.optimizer.result
        if result is None:
            raise RuntimeError(
                "[RelaxEngine] Optimization finished but self.optimizer.result is None. "
                "Check for exceptions during the initial potential compute step."
            )

        # Automated standard serialization
        prefix = self.output_prefix
        rep_file = Path(self.params.get("output_report") or f"{prefix}_relax_report.txt")
        dat_file = Path(f"{prefix}_relax_convergence.dat")
        plot_file = Path(self.params.get("output_plot") or f"{prefix}_relax.pdf")

        result.save_report(rep_file)
        result.save_dat(dat_file)
        if self._auto_plot:
            result.plot(plot_file)

        return result