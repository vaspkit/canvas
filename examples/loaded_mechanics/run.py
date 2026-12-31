"""Compare pressure stability and a finite-strain longitudinal velocity."""
import numpy as np
from canvas.soec.response import pressure_stability
from canvas.toec.waves import acoustoelastic

c = np.diag([200.]*3+[60.]*3)
print(pressure_stability(c, 10.)["incremental_gpa"])
t = np.zeros((6,)*3)
t[0, 0, 0] = -500.
print(acoustoelastic(c, t, [.01, 0., 0., 0., 0., 0.], [1., 0., 0.], 3000.))
