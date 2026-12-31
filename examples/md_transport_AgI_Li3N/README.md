# Replay ionic transport from six MACE trajectories

Run `python run.py` to write transport.csv in the working directory.
Run `python plot.py` for AgI and Li3N PDF and PNG plots. No model is needed.
Each NPZ retains the unwrapped Cartesian positions in Å, fixed cell, species,
target temperature, random seed and frame interval from the corresponding
R3 production archive (local archive `benchmark/reaction-dynamics/r3/review/REPORT.md`).
AgI seeds 39541–39543 target 650 K. Li3N indices 0, 1 and 2 target 550, 750
and 650 K respectively. Only the Li ions contribute in the N framework
frame. The CSV reports apparent slopes even when the joint conductivity
diagnostic fails. See the [tutorial](../../manual/tutorials/ionic_transport.md).
