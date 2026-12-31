"""In-memory crystal and force inputs for the shared analysis operation."""

import numpy as np

from canvas.core.structure import Structure
from canvas.fracture.mixed import traction_work
from canvas.geometry.alloy import map_parent, sublattice_sqs
from canvas.geometry.porosity import probe_network
from canvas.interface.matching import reconstruction, stacking_texture
from canvas.potentials.empirical.ionic import IonicPotential
from canvas.potentials.empirical.lennard_jones import LennardJonesPotential
from canvas.relax.epitaxy import relax_epitaxial


def _cell(lattice_a, fractional, elements, pbc, selective_mask=None):
    """Rebuild a fractional structure without accepting paths or backend options."""
    lattice = np.asarray(lattice_a, float)
    coords = np.asarray(fractional, float)
    flags = np.asarray(pbc)
    if (lattice.shape != (3, 3) or not np.isfinite(lattice).all()
            or abs(np.linalg.det(lattice)) < 1.e-12 or not len(elements)
            or coords.shape != (len(elements), 3) or not np.isfinite(coords).all()
            or flags.shape != (3,) or flags.dtype.kind != "b"):
        raise ValueError("Expected a nonsingular cell, atomic fractions and 3 PBC flags")
    if selective_mask is not None:
        active = np.asarray(selective_mask)
        if active.shape != coords.shape or active.dtype.kind != "b":
            raise ValueError("Supply an N x 3 boolean mask of mobile fractional axes")
    return Structure._from_native(lattice=lattice, elements=elements, frac_coords=coords,
                                  pbc=pbc, selective_mask=selective_mask)


def _lj(epsilon_ev, sigma_a, cutoff_a):
    return LennardJonesPotential(epsilon_ev, sigma_a, cutoff_a)


def _output(cell):
    return dict(lattice_a=cell.lattice, fractional=cell.frac_coords,
                elements=cell.elements, pbc=cell.pbc, selective_mask=cell.selective_mask)


def ionic_terms(structure, charges, *, source, alpha_inv_a, real_a,
                reciprocal_inv_a, lj=None):
    """Resolve conducting Ewald and optional shifted LJ terms in Cartesian units."""
    model = IonicPotential(charges, source=source, alpha_inv_a=alpha_inv_a,
                           real_a=real_a, reciprocal_inv_a=reciprocal_inv_a,
                           short_range=_lj(**lj) if lj is not None else None)
    parts = model.components(_cell(**structure))
    named = {term: dict(energy_ev=e, forces_ev_a=f, stress_ev_a3=t)
             for term, (e, f, t) in parts.items()}
    return dict(components=named, total={key: sum(row[key] for row in named.values())
                                        for key in next(iter(named.values()))})


def epitaxial_lj(structure, lj, hkl, *, allow_shear=False, gradient_tolerance=1.e-7,
                 max_steps=300):
    """Relax an LJ cell at fixed plane metric with constraint reactions."""
    result = relax_epitaxial(_cell(**structure), _lj(**lj), hkl, allow_shear=allow_shear,
                             gradient_tolerance=gradient_tolerance, max_steps=max_steps)
    result["structure"] = _output(result["structure"])
    return result


def decorate_sqs(structure, species, count, orbits, active, *, seed, steps,
                 tolerance_a):
    """Decorate a specified active sublattice and verify its parent site map."""
    parent = _cell(**structure)
    cell, statistics = sublattice_sqs(parent, species, count, orbits, active,
                                     seed=seed, steps=steps)
    return dict(structure=_output(cell), statistics=statistics,
                parent_to_atom=map_parent(parent, cell, tolerance_a))


def layer_registry(initial, relaxed, lower, *, substrate, isolated_ev, bilayer_ev):
    """Pair ordered snapshots at fixed cell, using matched isolated layer energies."""
    return reconstruction(_cell(**initial), _cell(**relaxed), lower, substrate=substrate,
                          isolated_ev=isolated_ev, bilayer_ev=bilayer_ev)


def pore_grid(structure, radii_a, *, probe_a, shape, reservoirs=()):
    """Compute accessible and winding volumes on a periodic probe grid."""
    return probe_network(_cell(**structure), radii_a, probe_a=probe_a, shape=shape,
                         reservoirs=reservoirs)


TOOLS = {
    "ionic_terms": ionic_terms,
    "epitaxial_lj": epitaxial_lj,
    "decorate_sqs": decorate_sqs,
    "layer_registry": layer_registry,
    "stacking_texture": stacking_texture,
    "traction_work": traction_work,
    "pore_grid": pore_grid,
}
