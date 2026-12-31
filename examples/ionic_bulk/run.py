"""Independent ionic-crystal Madelung normalization checks."""
import json
import numpy as np
from canvas import Structure
from canvas.potentials.empirical.ionic import IonicPotential

out = []
for label, lattice, pair, reference in [
        ("NaCl", (np.ones((3,3))-np.eye(3))*2.8, 2.8, 1.747564594633),
        ("CsCl", np.eye(3)*4.1, 4.1*np.sqrt(3)/2, 1.76267477307)]:
    cation = label[:-2]
    s = Structure(lattice, [[0,0,0],[.5,.5,.5]], [cation,"Cl"])
    for alpha, real, reciprocal in ((.4,16.,6.),(.5,12.,7.)):
        evaluator = IonicPotential({cation:1., "Cl":-1.}, source="formal valence",
                                   alpha_inv_a=alpha, real_a=real, reciprocal_inv_a=reciprocal)
        parts = evaluator.components(s)
        e, f, stress = evaluator.compute(s)
        value = -pair*e/14.3996454784255
        out.append(dict(crystal=label, settings=evaluator.config,
                        contributions_ev={k:p[0] for k,p in parts.items()},
                        computed=value, reference=reference, absolute_error=abs(value-reference),
                        maximum_force_ev_a=float(np.max(abs(f)))))
print(json.dumps(out,indent=2))
assert max(r["absolute_error"] for r in out) < 1.e-8
