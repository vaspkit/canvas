"""Orchestrate a single mode-I opening with conserved atom inventory."""

from itertools import islice
from pathlib import Path

import numpy as np

from canvas.core.structure import Structure, write_extxyz
from canvas.defect.generator import edit
from canvas.fracture.analysis import characterize
from canvas.fracture.relaxation import relax_scan
from canvas.fracture.result import FractureResult
from canvas.fracture.schema import resolve_fracture_params
from canvas.io.config_paths import check_results
from canvas.io.plot_config import load_plot_config
from canvas.surface.builder import slabs
from canvas.surface.cleavage import separate
from canvas.surface.stress import J_M2


class FractureEngine:
    """Open a bulk cut or prepared interface at fixed in-plane cell vectors."""

    def __init__(self, struct, potential, params=None, **kwargs):
        self.host = Structure.coerce(struct).copy()
        self.potential = potential
        self.params = resolve_fracture_params({**(params or {}), **kwargs})

    def _prepare(self):
        p, host = self.params, self.host.copy()
        if p["fracture_type"] == "cleavage":
            cuts = slabs(host, p["miller_index"], p["layers"], p["vacuum"])
            cut = next(islice(cuts, p["termination"] - 1, None), None)
            if cut is None:
                raise ValueError("Unavailable bulk termination")
            return cut[0]
        if not all(host.pbc[:2]) or np.max(abs(host.lattice[:2, 2])) > 1e-8:
            raise ValueError("Use a prepared xy interface periodic in a,b")
        if host.pbc[2]:
            if np.linalg.norm(host.lattice[2, :2]) > 1e-8:
                raise ValueError("Use a normal c axis for periodic input")
            frac = host.frac_coords.copy()
            frac[:, 2] %= 1
            frac[frac[:, 2] > 1 - 1e-10, 2] = 0
            host.frac_coords = frac
            host.pbc = (True, True, False)
        return host

    def run(self) -> FractureResult:
        """Scan the same initial geometry with and without the specified solutes."""
        p = self.params
        # Direct engine calls do not pass through the Controller's output guard.
        check_results(dict(p, task_type="fracture", quiet=True))
        slab = self._prepare()
        inputs = {"clean": slab}
        sites = p["solute_sites"]
        if sites:
            atom = p["dopant"]
            if (
                atom not in Structure.ELEMENT_TO_Z
                or atom == "Vac"
                or max(sites) > slab.num_atoms
            ):
                raise ValueError("Invalid substitution element or slab site")
            if any(slab.elements[i - 1] == atom for i in sites):
                raise ValueError("Substituting the same species is undefined")
            inputs["solute"] = edit(slab, replace={i - 1: atom for i in sites})[0]
        prefix = p["output_prefix"]
        Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        curves = {}
        for label, struct in inputs.items():
            if p["relax_atoms"]:
                curves[label] = relax_scan(
                    struct, self.potential, p, f"{prefix}_{label}"
                )
                continue
            stack, row = separate(
                struct, self.potential, dict(p, surface_type="cleavage")
            )
            write_extxyz(f"{prefix}_{label}.extxyz", [stack], [row["initial_ev"]])
            characterize(stack, self.potential, row)
            curves[label] = row
        rice = None
        if sites:
            clean, solute = curves.values()
            loss = clean["work_j_m2"] - solute["work_j_m2"]
            rice = dict(
                loss_j_m2=loss,
                potency_ev=loss * clean["area_a2"] / (J_M2 * len(sites)),
                coverage_per_a2=len(sites) / clean["area_a2"],
            )
            if all(r["equilibrium_work_j_m2"] is not None for r in curves.values()):
                diff = clean["equilibrium_work_j_m2"] - solute["equilibrium_work_j_m2"]
                rice.update(
                    equilibrium_loss_j_m2=diff,
                    equilibrium_potency_ev=diff
                    * clean["area_a2"]
                    / (J_M2 * len(sites)),
                )
        result = FractureResult(p["fracture_type"], p["dopant"], sites, curves, rice)
        result.save(prefix)
        config = load_plot_config(p, launch_dir=p.get("__config_directory__"))
        if config["auto_plot"]:
            from canvas.fracture.plotter import FracturePlotter

            FracturePlotter(result, plot_config=config).plot(prefix)
        return result
