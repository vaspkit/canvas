"""Fit six explicit cubic invariants to the archived PK2 stress curvatures."""

from itertools import combinations, product
import json
from pathlib import Path

import numpy as np


def invariant(indices):
    """Map a permutation of Voigt indices to a cubic coefficient."""
    normal = [i for i in indices if i < 3]
    shear = [i - 3 for i in indices if i >= 3]
    if len(normal) == 3:
        return {1: 0, 2: 1, 3: 2}[len(set(normal))]
    if len(normal) == 1 and shear[0] == shear[1]:
        return 3 if normal[0] == shear[0] else 4
    if len(set(shear)) == 3:
        return 5
    return None


data = json.loads(Path("checkpoint.json").read_text())
evaluations = data["engine_state"]["completed_evaluations"]
strain = np.linspace(-0.02, 0.02, 7)
quadratic = strain**2 - np.mean(strain**2)
paths = [(i,) for i in range(6)] + list(combinations(range(6), 2))
paths += [(0, 1, 2), (3, 4, 5)]
design, values = [], []
for mode, selected in enumerate(paths):
    stress = np.array([evaluations[f"mode_{mode}_pt_{j}"]["stress"] for j in range(7)])
    curvature = 2 * (quadratic @ stress) / (quadratic @ quadratic)
    for axis in range(6):
        row = np.zeros(6)
        for beta, gamma in product(selected, repeat=2):
            column = invariant((axis, beta, gamma))
            if column is not None:
                row[column] += 1
        design.append(row)
        values.append(curvature[axis])

fit, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
assert rank == 6
indices = ("111", "112", "123", "144", "166", "456")
archive = {f"{int(i)}{int(j)}{int(k)}": v
           for i, j, k, v in np.loadtxt("calculation_toec_tensors.dat")}
target = np.array([archive[k] for k in indices])
np.testing.assert_allclose(fit, target, atol=1e-5, rtol=0)
rows = {f"C{k}": {"refit_gpa": float(x), "archived_gpa": float(y)}
        for k, x, y in zip(indices, fit, target)}
Path("comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
