# Matched-enthalpy NPH replay of the 2,880-atom Al slab

The first command copies the archived thin release geometry and multiplies
each velocity component by 1.0014867. A LAMMPS zero-step readback checks the
higher thin-slab release temperature and its per-atom enthalpy match to
the archived thick slab. The normal pressure target is zero. The
`Al_mm.eam.fs` potential, 2 fs step, fixed lateral area, 800 fs pressure
damping and 930 K barostat mass reference follow the two reference runs.

Set `LM` and `POT` to the archived LAMMPS executable and model. On macOS
set the corresponding MPI and LAMMPS library paths. Use the scientific
Python environment with CANVAS importable from this checkout.

```sh
example=examples/coexistence_Al/eam_pilot/wide_slab/matched_enthalpy_50ps
archive="$PWD/benchmark/coexistence"
out="$archive/eam-al-matched-enthalpy-50ps-replay"
scratch="$HOME/LocalBuilds/canvas/eam-al-matched-enthalpy-50ps-replay"
mkdir -p "$scratch/imports"
ln -s "$PWD/src" "$scratch/imports/canvas"
export PYTHONPATH="$scratch/imports${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$scratch/mpl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$example/run_matched.py" "$out" "$archive" first
python "$example/assess_matched.py" "$out" "$archive" gate
python "$example/run_matched.py" "$out" "$archive" resume
python "$example/assess_matched.py" "$out" "$archive" compare
python "$example/plot_matched.py" "$out"
```

The resume command checks the 25 ps gate before any further integration.
The comparison uses left-open, right-closed 0–25 and 25–50 ps windows for
temperature, phase fraction and per-atom enthalpy. Both endpoints are
included in the existing 48-bin separate-interface velocity fits.
Results and archived timings (local archive `benchmark/coexistence/eam-al-matched-enthalpy-50ps-20261221/report.md`).
