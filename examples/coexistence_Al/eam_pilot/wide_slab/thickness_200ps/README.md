# Thin and thick EAM–Al slabs continued from 100 to 200 ps

This example restarts the archived 2,880-atom and 4,320-atom 930 K release
trajectories from their verified 100 ps endpoints. It uses the original
`Al_mm.eam.fs` potential and the same LAMMPS executable, 2 fs step, fixed
basal area, zero normal target pressure, 800 fs barostat damping and 930 K
barostat mass reference. The binary state supplies the cell, coordinates,
velocities and extended NPH variables.

Set `LM` and `POT` to the executable and potential used in the source
benchmarks. Export the matching MPI and LAMMPS library paths on macOS.
Use the same scientific Python environment with CANVAS from this checkout.
Run these commands from the repository root with a fresh output directory.

```sh
example=examples/coexistence_Al/eam_pilot/wide_slab/thickness_200ps
archive="$PWD/benchmark/coexistence"
out="$archive/eam-al-thickness-200ps-replay"
scratch="$HOME/LocalBuilds/canvas/eam-al-thickness-200ps-replay"
mkdir -p "$scratch/imports"
ln -s "$PWD/src" "$scratch/imports/canvas"
export PYTHONPATH="$scratch/imports${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$scratch/mpl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$example/run_pair.py" "$archive" "$out"
python "$example/assess_pair.py" "$archive" "$out"
python "$example/plot_pair.py" "$out"
```

The original interface analysis uses 48 normal bins and removes the nearby
solid displacement separately on each face. The two consecutive 50 ps
thermodynamic windows are left open and right closed. Interface fitting
includes both endpoints and retains the original 1 m/s and 25% equivalence
margins with 95% simultaneous intervals. A separate full-window fit compares
the two consecutive blocks. The temperature-platform benchmark is 2 K.
The evidence represents one trajectory at each thickness.
Results, timings and restart checks (local archive `benchmark/coexistence/eam-al-thickness-200ps-20261220/report.md`).
