"""Small-cell three-dimensional fixed-charge Ewald evaluation."""
import numpy as np
from scipy.special import erfc

from canvas.core.geometry import image_translations
from canvas.core.neighborlist import half_neighbors
from canvas.potentials.base import BasePotential


class IonicPotential(BasePotential):
    """Add neutral bulk electrostatics to an optional short-range model."""

    def __init__(self, charges, *, source, alpha_inv_a, real_a, reciprocal_inv_a,
                 short_range=None):
        if (not charges or not isinstance(source, str) or not source.strip()
                or not all(np.isfinite(v) for v in charges.values())
                or not all(0 < z < np.inf for z in (alpha_inv_a, real_a, reciprocal_inv_a))):
            raise ValueError("Specify fixed charges and source, alpha and two positive cutoffs")
        super().__init__(charges=dict(charges), source=source, alpha_inv_a=alpha_inv_a,
                         real_a=real_a, reciprocal_inv_a=reciprocal_inv_a)
        self.short_range = short_range

    def components(self, s):
        """Return real, reciprocal, self and optional short-range terms."""
        if not all(s.pbc) or s.volume <= 1.e-12:
            raise ValueError("Ewald summation requires three periodic axes")
        p = self.config
        q = np.array([p["charges"].get(e, np.nan) for e in s.elements], float)
        if not np.isfinite(q).all() or abs(q.sum()) > 1.e-10:
            raise ValueError("Require a charge for each species and a neutral cell")
        k = 14.3996454784255
        a = p["alpha_inv_a"]
        rxyz = s.cartesian_coords
        i, j, _, d, r = half_neighbors(rxyz, s.lattice, s.pbc, p["real_a"])
        if np.any(r <= 0):
            raise ValueError("Distinct ion positions required")
        weight = k*q[i]*q[j]
        u = weight*erfc(a*r)/r
        du = -(u+weight*2*a/np.sqrt(np.pi)*np.exp(-(a*r)**2))/r
        pair = d*(du/r)[:, None]
        f = np.zeros_like(rxyz)
        np.add.at(f,i,pair)
        np.add.at(f,j,-pair)
        parts = dict(real=(float(u.sum()), f, d.T@pair/s.volume))

        b = 2*np.pi*np.linalg.inv(s.lattice).T
        cut = p["reciprocal_inv_a"]
        g = image_translations(b, s.pbc, cut, extent=0.) @ b
        g2 = np.sum(g*g, axis=1)
        keep = (g2 > 0.) & (g2 < cut**2)
        g, g2 = g[keep], g2[keep]
        phase = q[:,None]*np.exp(1j*rxyz@g.T)
        rho = phase.sum(axis=0)
        coeff = (2*np.pi*k/s.volume)*np.exp(-g2/(4*a*a))/g2
        modes = coeff*abs(rho)**2
        force = (2*coeff*np.imag(phase*rho.conj()))@g
        virial = g.T@(g*(modes*(2/g2+.5/a**2))[:,None])-modes.sum()*np.eye(3)
        parts["reciprocal"] = (float(modes.sum()), force, virial/s.volume)
        parts["self"] = (float(-k*a/np.sqrt(np.pi)*(q@q)), np.zeros_like(f), np.zeros((3,3)))
        if self.short_range is not None:
            parts["short_range"] = self.short_range.compute(s)
        return parts

    def compute(self, struct, compute_forces=True, compute_stress=True):
        """Use conducting outer boundary conditions with no neutralizing background."""
        e, f, t = zip(*self.components(struct).values())
        return (float(sum(e)),
                sum(f) if compute_forces and all(x is not None for x in f) else None,
                sum(t) if compute_stress and all(x is not None for x in t) else None)
