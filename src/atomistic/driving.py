"""Fixed-cell pulling records and scalar umbrella coverage."""
import numpy as np

from canvas.md.base import copy_md_structure
from canvas.md.collective import collective_variable
from canvas.md.nvt import LangevinNVT


def window_coverage(centers, forward, reverse, edges, minimum_overlap):
    """Histogram intersection on a common grid, separately for both sweep directions."""
    c, bins = np.asarray(centers, float), np.asarray(edges, float)
    if (c.ndim != 1 or len(c) < 2 or min(np.diff(c)) <= 0 or not np.isfinite(c).all()
            or bins.ndim != 1 or len(bins) < 3 or not np.isfinite(bins).all()
            or min(np.diff(bins)) <= 0 or not 0 < minimum_overlap <= 1):
        raise ValueError("Use sorted centers, common edges and a positive overlap fraction.")
    hist = []
    for samples in (forward,reverse):
        if len(samples) != len(c):
            raise ValueError("Match both directions by ascending window center.")
        series = []
        for values in samples:
            h = np.histogram(values, bins)[0]
            if np.ndim(values) != 1 or not h.sum() or h.sum() != len(values):
                raise ValueError("Every window needs in-range scalar observations.")
            series.append(h/h.sum())
        hist.append(series)
    h = np.asarray(hist)
    adjacent = np.minimum(h[:,1:],h[:,:-1]).sum(2)
    same = np.minimum(h[0],h[1]).sum(1)
    missing = adjacent.min(0) < minimum_overlap
    return dict(adjacent_overlap=adjacent, directional_overlap=same,
                suggested_centers=((c[1:]+c[:-1])/2)[missing],
                connected=bool(not missing.any() and min(same) >= minimum_overlap))


def pull(structure, potential, cv, centers, stiffness, dt_fs, temperature_k,
         friction_per_fs, seed, *, direction, equilibrated, protocol):
    """Switch then propagate forward, propagate then switch in reverse.

    Work is the exact change in bias at fixed coordinates. Start each trial
    from an independent equilibrium snapshot with velocities.
    """
    c = np.asarray(centers, float)
    if (c.ndim != 1 or len(c) < 2 or not np.isfinite(c).all()
            or direction not in ("forward","reverse") or type(equilibrated) is not bool
            or not protocol or not np.isfinite([stiffness,dt_fs,temperature_k,friction_per_fs]).all()
            or min(stiffness,dt_fs,temperature_k,friction_per_fs) <= 0
            or cv["kind"] == "dihedral"):
        raise ValueError("Supply a linear-domain CV and a labelled, finite positive pulling protocol.")

    class MovingSpring:
        center = c[0]

        def compute(self, image):
            result = potential.compute(image)
            energy, forces = ((result.energy,result.forces) if hasattr(result,"forces") else result[:2])
            self.value, gradient = collective_variable(image,cv)
            offset = self.value-self.center
            self.bias = .5*stiffness*offset**2
            return energy+self.bias, forces-stiffness*offset*gradient, None

    adapter = MovingSpring()
    md = LangevinNVT(copy_md_structure(structure),adapter,dt_fs,temperature_k,
                     friction_per_fs,fix_com=False,seed=seed)
    md.run(0)
    values, bias, work = [adapter.value], [adapter.bias], [0.]
    for center in c[1:]:
        if direction == "reverse":
            md.run(1)
        work.append(work[-1]+.5*stiffness*(adapter.value-center)**2-adapter.bias)
        adapter.center = center
        md.compute_forces()
        if direction == "forward":
            md.run(1)
        values.append(adapter.value)
        bias.append(adapter.bias)
    return dict(protocol=protocol, direction=direction, equilibrated=equilibrated, seed=seed,
                cv=cv, centers=c.tolist(), stiffness=stiffness, dt_fs=dt_fs, temperature_k=temperature_k,
                speed_per_fs=(np.diff(c)/dt_fs).tolist(), values=values, bias_ev=bias,
                cumulative_work_ev=work, pbc=list(map(bool,structure.pbc)),
                lattice_a=structure.lattice.tolist(), elements=list(structure.elements),
                friction_per_fs=friction_per_fs)


def pulling_work(values, centers, stiffness, direction):
    """Rebuild signed work from an archived, linear-domain CV protocol.

    A forward kick uses the CV immediately before propagation. The reverse
    kick uses its value immediately after propagation. Bias energies are eV
    for stiffness in eV per squared CV unit.
    """
    x, c = np.asarray(values, float), np.asarray(centers, float)
    if (x.ndim != 1 or c.shape != x.shape or len(x) < 2
            or not np.isfinite([x, c]).all() or not 0 < stiffness < np.inf
            or direction not in ("forward", "reverse")):
        raise ValueError("Match finite CV samples to a signed moving harmonic protocol.")
    q = x[:-1] if direction == "forward" else x[1:]
    increments = .5*stiffness*((q-c[1:])**2-(q-c[:-1])**2)
    return dict(increments_ev=increments,
                cumulative_work_ev=np.r_[0., np.cumsum(increments)])
