"""Crystor potential adapter for periodic and partially periodic LJ evaluation."""
from __future__ import annotations
import numpy as np
from canvas.potentials.empirical.lennard_jones import LennardJonesPotential


class _CrystorLennardJones(LennardJonesPotential):
    def compute(self, struct, compute_forces=True, compute_stress=True):
        energy = 0.
        forces = np.zeros((struct.num_atoms,3)) if compute_forces else None
        virial = np.zeros((3,3)) if compute_stress else None
        # The neighbor iterator includes directed images; energy/virial take half.
        # Recover each displacement with the same reciprocal-bounded enumeration.
        from canvas.crystor.geometry import image_shifts
        frac = np.array(struct.frac_coords,dtype=float,copy=True)
        for k,periodic in enumerate(struct.pbc):
            if periodic: frac[:,k] %= 1
        for i in range(struct.num_atoms):
            for j in range(struct.num_atoms):
                delta = frac[j]-frac[i]
                for shift in image_shifts(struct.lattice,struct.pbc,self.cutoff,delta):
                    if i == j and not any(shift): continue
                    d = (delta+shift) @ struct.lattice
                    r2 = float(d @ d)
                    if r2 >= self.cutoff_sq: continue
                    if r2 < 1e-16: raise ValueError('Overlapping atoms in LJ evaluation.')
                    sixth = (self.sigma**2/r2)**3
                    energy += .5*(4*self.epsilon*(sixth**2-sixth)-self.v_shift)
                    force = -24*self.epsilon*(2*sixth**2-sixth)/r2*d
                    if forces is not None: forces[i] += force
                    if virial is not None: virial += .5*np.outer(-d,force)
        stress = -virial/struct.volume if virial is not None and any(struct.pbc) else None
        return float(energy),forces,stress
