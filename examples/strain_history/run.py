"""Exercise strain stepping and hold sampling with a small Ar cell."""
import numpy as np
from canvas import Structure
from canvas.potentials.empirical.lennard_jones import LennardJonesPotential
from canvas.tensile.cyclic import strain_md

s = Structure(np.eye(3)*12., [[.35,.5,.5],[.65,.5,.5]], ["Ar","Ar"])
r = strain_md(s, LennardJonesPotential(cutoff=5.), [0., .002, .002, 0.],
              axis=0, steps_per_hold=4, temperature_k=30., timestep_fs=.2,
              friction_per_fs=.01, seed=27)
print(r["records"])
