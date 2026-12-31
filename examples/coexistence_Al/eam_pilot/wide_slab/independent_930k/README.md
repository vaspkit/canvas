# Independent preparation of an EAM aluminum coexistence slab

This test checks sensitivity to preparation at the same cell size and release
temperature as the archived 930 K run. The FCC box has 6 × 6 × 20 conventional
cells and 2,880 Al atoms. The original preparation schedule heats the mobile
part of the crystal to form a liquid layer, cools it, then lets the whole slab
relax at 930 K and zero normal pressure. This run starts from a separately
generated slab, with new stochastic seeds in every stage that accepts a seed.
The original and fresh trajectories share the potential and protocol.

Production uses the Mendelev `Al_mm.eam.fs` potential, a 2 fs step, a fixed
basal area, zero normal pressure, 800 fs pressure damping and a 930 K barostat
mass reference. The 930 K velocity rescale is applied only at release. The
first segment ends at 50 ps. The runner accepts the second segment after
checking the two solid–liquid interfaces, pressure, extended-energy span and
the 50 ps restart. The same NPH state is resumed until 100 ps.

## Reproduce

From the checkout root, set `LM` to the same LAMMPS 22 Jul 2025 Update 2
executable as the historical run and `POT` to its `Al_mm.eam.fs` file. On
macOS, load the matching MPI and LAMMPS dylib directories. Use Python 3.11+
with CANVAS imported from this checkout and Matplotlib for the figures. Bind
`PYTHONPATH` to the checkout package if an installed release is also present.

```sh
case_dir=examples/coexistence_Al/eam_pilot/wide_slab/independent_930k
output="$PWD/benchmark/coexistence/eam-al-independent-930k-replay"
scratch="$HOME/LocalBuilds/canvas/coexistence-al-independent-replay"
mkdir -p "$scratch/imports"
ln -s "$PWD/src" "$scratch/imports/canvas"
export PYTHONPATH="$scratch/imports${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$scratch/mpl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$case_dir/run_stage.py" "$output" first
python "$case_dir/assess_930k.py" "$output" gate
python "$case_dir/run_stage.py" "$output" resume
python "$case_dir/assess_930k.py" "$output" compare
python "$case_dir/plot_930k.py" "$output"
```

The raw logs and snapshots are in `0-50ps/` and `50-100ps/`. The checkpoint
decision is in `checkpoint-50ps.json`. The output also contains matched
0–50 ps and 50–100 ps statistics, whole-window and subwindow interface fits,
and vector PDFs. See the measured results and acceptance (local archive `benchmark/coexistence/eam-al-independent-930k-20261220/report.md`).

The workflow exercises the LAMMPS deck and the Python CANVAS analysis path.
CANVAS uses the same 3.6 Å local-neighbor cutoff, q₆ overlap threshold of 0.7,
minimum seven solid bonds and 48-bin, 0.5-level periodic profile as the
historical case. It checks the saved bond counts against LAMMPS and applies
the unchanged separate lattice-motion corrections and stationarity test.
This is one additional independent preparation at one normal thickness. The
convergence of the melting point requires independent replicas and
a normal-thickness check.
