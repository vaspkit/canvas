# EAM aluminum coexistence at two normal thicknesses

This example compares a 6 × 6 × 30 FCC slab with the previously archived
6 × 6 × 20 slab. The two basal lattice vectors, potential, preparation
schedule, stochastic seeds and NPH settings are shared. The first trial
pinned 24 of 60 nominal planes in the thicker slab. The released solid
layer was shorter than the target. The accepted deck adjusts only the
pinned boundary during preparation. It checks that each released phase
layer separately scales by 1.5, within one FCC (001) plane spacing. The
same crystallinity profile measures the geometry of the two releases.

The thicker slab contains 4,320 atoms. NPH starts at 930 K and uses 2 fs
steps, zero target normal pressure, fixed in-plane cell lengths, an 800 fs
normal-barostat damping time and a 930 K barostat mass reference. The
50 ps check uses the same two-interface, mean-pressure, conserved-energy
and restart-readback checks as the reference. With a passing check, the
run ends at 100 ps.

## Reproduce

Use Python 3.11+ with CANVAS scientific dependencies. Set `LM` to the same
LAMMPS 22 Jul 2025 Update 2 executable used for the thin slab, and `POT`
to its `Al_mm.eam.fs` file. For the macOS wheel set `DYLD_LIBRARY_PATH`
to its LAMMPS and MPI dependency directories. Run from the repository root.

```sh
case_dir=examples/coexistence_Al/eam_pilot/wide_slab/thick_930k
thin="$PWD/benchmark/coexistence/eam-al-independent-930k-20261220"
out="$PWD/benchmark/coexistence/eam-al-thick-930k-replay"
scratch="$HOME/LocalBuilds/canvas/coexistence-al-thick-replay"
mkdir -p "$scratch/imports"
ln -s "$PWD/src" "$scratch/imports/canvas"
export PYTHONPATH="$scratch/imports${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$scratch/mpl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$case_dir/run_stage.py" "$out" prepare
python "$case_dir/assess_thickness.py" "$out" "$thin" release
python "$case_dir/run_stage.py" "$out" first
python "$case_dir/assess_thickness.py" "$out" "$thin" gate
python "$case_dir/run_stage.py" "$out" resume
python "$case_dir/assess_thickness.py" "$out" "$thin" compare
python "$case_dir/plot_thickness.py" "$out" "$thin"
```

Refer to the result and checkpoints (local archive `benchmark/coexistence/eam-al-thick-930k-20261220/report.md`).
The official analysis uses the original 48-layer profile, separate interface
drift removal and velocity-equivalence criteria. The optional offline
72-layer diagnostic for the thicker slab approximates the original physical
bin width. The reported extent applies to this pair of trajectories. A
converged result across slab sizes requires more preparations and steady
comparison windows.
