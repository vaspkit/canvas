# Enthalpy-matched Al thin slab continued to 200 ps

Restart the previously matched 2,880-atom Al slab from its 50 ps binary
checkpoint. The original `Al_mm.eam.fs` potential, 2 fs step, fixed
in-plane lengths, zero pressure target along the normal, 800 fs damping
and 930 K barostat reference are preserved. The saved velocities and
pressure-coupling state supply the initial conditions of the continuation.

Set `LM` and `POT` to the archived solver and potential. On macOS export
their matching LAMMPS and MPI library paths. Use a scientific Python
environment with CANVAS available from this checkout.

```sh
example=examples/coexistence_Al/eam_pilot/wide_slab/matched_enthalpy_200ps
archive="$PWD/benchmark/coexistence"
out="$archive/eam-al-matched-enthalpy-200ps-replay"
scratch="$HOME/LocalBuilds/canvas/eam-al-matched-enthalpy-200ps-replay"
mkdir -p "$scratch/imports"
ln -s "$PWD/src" "$scratch/imports/canvas"
export PYTHONPATH="$scratch/imports${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$scratch/mpl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$example/run_continuation.py" "$out" "$archive"
python "$example/assess_continuation.py" "$archive" "$out"
python "$example/plot_continuation.py" "$out" "$archive/eam-al-thickness-200ps-20261220"
```

The comparison considers the 100–150 and 150–200 ps windows with the
same endpoint convention for each trajectory. Physical enthalpy is
`TotEng` at zero target normal external pressure, and the extended
conserved quantity is `Econserve`. The archived 48-bin interface
tracking and separate drift correction determine the two velocities and
their simultaneous intervals. Between-size comparisons use the existing
reference trajectories. Results and timings (local archive `benchmark/coexistence/eam-al-matched-enthalpy-200ps-20261221/report.md`).
