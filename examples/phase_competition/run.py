"""Illustrative binary equilibrium and chemical potential bounds."""
from canvas.phase.competition import composition_equilibrium

phases = [dict(name=x, composition={x:1}, energy_ev=0.) for x in ("Li", "A")]
phases.append(dict(name="LiA", composition={"Li":1, "A":1}, energy_ev=-2.))
print(composition_equilibrium(phases, dict(Li=1, A=1), missing_phases=[], reservoir="Li"))
