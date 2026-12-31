# Equilibrium hydrogen trapping

See the [Python example](../../src/hydrogen/README.md) and use this task file.
Supply independent site capacities and binding energies relative to one
bulk H reference. Put bulk first and use positive binding for attractive
traps. Set one of `h_total` or `h_mu_ev`. The example conserves two H
atoms across bulk and trap classes. This equilibrium calculation excludes
H–H interactions. Trapping alone cannot diagnose embrittlement.

Run `python run.py` or use the equivalent INI input in `task.in`.
Reports are written in the current working directory.

For the two property figures use `python run.py` with automatic plots
enabled. Class zero is bulk. The first panel represents the fraction of each site class that is occupied. The second counts H atoms. To change the format,
place `figure_format = png` in `plot.in` in the working directory.
