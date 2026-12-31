"""Compare neutral defects in a single fixed slab, bicrystal or bulk cell."""

from pathlib import Path

import numpy as np

from canvas.core.geometry import minimum_image
from canvas.core.structure import Structure, write_extxyz
from canvas.defect.binding import binding_energy
from canvas.defect.engine import _fixed_cell_optimizer, evaluate_fixed_cell
from canvas.defect.generator import edit
from canvas.interface.cutoff import _minimize_cartesian, refine_cutoff
from canvas.io.plot_config import load_plot_config
from canvas.potentials.empirical.eam import EAMPotential
from canvas.segregation.result import SegregationResult
from canvas.segregation.schema import resolve_segregation_params
from canvas.surface.energy import evaluate


def _relax_substitution(struct, potential, p):
    """Reserve part of the same step budget for soft grain sliding and cusps."""
    budget = p["max_iters"]
    tol = p["force_tol"]
    optimizer = _fixed_cell_optimizer(
        struct, potential, dict(p, max_iters=budget - budget // 3)
    )
    final = optimizer.run()
    if not optimizer.result:
        raise RuntimeError("No fixed-cell relaxation result")
    if optimizer.result.converged:
        return final, float(optimizer.result.final_energy), None

    # A long normal repeat can make scaled fractional L-BFGS ill-conditioned.
    # Restart from the last accepted positions in Cartesian Å.
    left = budget - optimizer.result.total_steps
    if left <= 0:
        raise RuntimeError(
            "Fixed-cell defect relaxation did not converge. "
            f"Fmax={optimizer.result.final_fmax:.6g} eV/A, force_tol={tol:g}, "
            f"steps={optimizer.result.total_steps}"
        )

    def objective(coords):
        final.cartesian_coords = coords.reshape(-1, 3)
        optimizer._validate_geometry(final)
        energy, force, _ = evaluate(potential, final)
        return energy, -force.ravel()

    result = _minimize_cartesian(
        objective, final.cartesian_coords.ravel(), left - left // 4, min(1e-6, tol / 3)
    )
    energy, gradient = objective(result.x)
    residual = np.linalg.norm(gradient.reshape(-1, 3), axis=1).max()
    if residual < tol:
        return final, energy, None
    recovered = refine_cutoff(
        final, potential, tol, left - result.nit, validate=optimizer._validate_geometry
    )
    if recovered is None:
        raise RuntimeError(
            "Fixed-cell defect relaxation did not converge. "
            f"Fmax={residual:.6g} eV/A, force_tol={tol:g}, "
            f"steps={budget - left + result.nit}"
        )
    final, status = recovered
    status["total_steps"] = budget - left + int(result.nit) + status["refinement_steps"]
    return final, evaluate(potential, final)[0], status


def _layers(host, tolerance):
    """Group input heights along a cross b, including periodic seam images."""
    a, b, c = host.lattice
    normal = np.cross(a, b)
    normal /= np.linalg.norm(normal)
    if c @ normal < 0:
        normal *= -1
    heights = host.cartesian_coords @ normal
    if host.pbc[2]:
        period = c @ normal
        heights %= period
        if tolerance >= period:
            raise ValueError("layer_tol must be smaller than the normal repeat")
        heights[heights >= period - 1e-9] = 0
        order = np.argsort(heights)
        seam = period + heights[order[0]] - tolerance
        if heights[order[-1]] >= seam:
            heights[heights >= seam] -= period
    layers = np.zeros(host.num_atoms, dtype=int)
    start = -np.inf
    number = 0
    for i in np.argsort(heights):
        if heights[i] - start > tolerance:
            number += 1
            start = heights[i]
        layers[i] = number
    return heights, layers


class SegregationEngine:
    """Scan one host species with one-based indices in the supplied cell."""

    def __init__(self, struct, potential, params=None, **kwargs):
        self.params = resolve_segregation_params({**(params or {}), **kwargs})
        self.host = Structure.coerce(struct).copy()
        self.potential = potential

    def run(self) -> SegregationResult:
        """Evaluate unique single defects and optional fixed-vacancy complexes."""
        host, p = self.host, self.params
        ref, vac = p["reference_site"], p["vacancy_site"]
        dopant = p["dopant"]
        if not all(host.pbc[:2]) or "Vac" in host.elements:
            raise ValueError("Supply a fully occupied cell periodic in a and b")
        if max(ref, vac, *p["defect_sites"]) > host.num_atoms:
            raise ValueError("Site index exceeds the host atom count")
        species = host.elements[ref - 1]
        if dopant and (
            dopant not in Structure.ELEMENT_TO_Z or dopant == species or dopant == "Vac"
        ):
            raise ValueError("Choose a valid dopant different from the host")
        sites = p["defect_sites"] or [
            i for i, e in enumerate(host.elements, 1) if e == species and i != vac
        ]
        if not sites or any(host.elements[i - 1] != species for i in sites):
            raise ValueError("Select sites of the same element as reference_site")
        prefix = p["output_prefix"]
        folder = Path(f"{prefix}_segregation")
        folder.mkdir(parents=True, exist_ok=True)
        heights, layers = _layers(host, p["layer_tol"])

        free_substitution = (
            p["relax_atoms"]
            and dopant
            and not vac
            and all(host.pbc)
            and host.selective_mask.all()
            and isinstance(self.potential, EAMPotential)
        )
        diagnostics = {}

        def energy(label, remove=(), replace=None):
            structure, _ = edit(host, remove=remove, replace=replace)
            try:
                if free_substitution:
                    final, total, status = _relax_substitution(
                        structure, self.potential, p
                    )
                    if status:
                        diagnostics[label] = status
                else:
                    final, total, _ = evaluate_fixed_cell(structure, self.potential, p)
            except RuntimeError as exc:
                raise RuntimeError(f"{label}: {exc}") from exc
            write_extxyz(folder / f"{label}.extxyz", [final], [total])
            return total

        controls = {}
        if vac:
            controls["host_ev"] = energy("host")
            controls["vacancy_ev"] = energy("vacancy", (vac - 1,))
        single = {}
        for site in dict.fromkeys([ref, *sites]):
            i = site - 1
            single[site] = energy(
                f"single_{site}",
                () if dopant else (i,),
                {i: dopant} if dopant else None,
            )
        controls["reference_ev"] = single[ref]
        if f"single_{ref}" in diagnostics:
            controls["reference_relaxation"] = diagnostics[f"single_{ref}"]
        rows = []
        for site in sites:
            i = site - 1
            row = dict(
                site=site,
                layer=int(layers[i]),
                height_a=float(heights[i]),
                single_ev=single[site],
                segregation_ev=single[site] - single[ref],
            )
            if f"single_{site}" in diagnostics:
                row["relaxation"] = diagnostics[f"single_{site}"]
            if vac:
                pair = energy(f"pair_{site}", (vac - 1,), {i: dopant})
                delta = host.cartesian_coords[i] - host.cartesian_coords[vac - 1]
                distance = minimum_image(delta, host.lattice, host.pbc)
                row.update(
                    distance_a=float(np.linalg.norm(distance)),
                    pair_ev=pair,
                    binding_ev=binding_energy(
                        controls["host_ev"],
                        pair,
                        [single[site], controls["vacancy_ev"]],
                    ),
                )
            rows.append(row)
        result = SegregationResult(
            species, dopant, ref, vac, p["relax_atoms"], controls, rows
        )
        result.save(prefix)
        config = load_plot_config(p, launch_dir=p.get("__config_directory__"))
        if config["auto_plot"]:
            from canvas.segregation.plotter import SegregationPlotter

            SegregationPlotter(result, plot_config=config).plot(prefix)
        return result
