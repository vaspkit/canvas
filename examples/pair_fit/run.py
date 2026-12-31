"""Recover an LJ model from ordered teacher data and test an unseen dimer."""
import numpy as np
from canvas import Structure
from canvas.potentials.factory import build_potential
from canvas.train.pair_fit import evaluate, fit_lj, teacher_frames

cells = [Structure(np.eye(3)*16, [[0,0,0],[r/16,0,0]], ["Si","Si"])
         for r in (1.16, 1.25, 1.35, 1.5, 1.7)]
teacher = build_potential(dict(potential_type="lj", lj_epsilon=.12, lj_sigma=1.1, lj_cutoff=3.))
labels = teacher_frames(teacher, cells)
fit = fit_lj(labels[:-1], cutoff_a=3., scale_a=1.)
print(fit)
print(evaluate(build_potential(fit["params"]), labels[-1:]))
