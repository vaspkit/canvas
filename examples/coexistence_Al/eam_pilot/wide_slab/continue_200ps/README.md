# EAM aluminum solid–liquid coexistence continued to 200 ps

Three 2,880-atom FCC Al solid–liquid slabs were continued from their
archived 100 ps restarts (local archive `benchmark/coexistence/eam-al-wide-100ps-20261212/report.md`).
The release labels are 900, 930, and 960 K. The releases share a mother
configuration and scaled velocity directions. This example measures the
sensitivity of an NPH plateau to those releases and to the observation window.

The deck advances the archived step 50,000 to step 100,000. It preserves the
Mendelev `Al_mm.eam.fs` potential, 2 fs timestep, fixed in-plane lengths,
zero target normal pressure, 800 fs pressure damping, and 930 K barostat mass
reference. No thermostat is active. Read the raw trajectory as an orthogonal,
periodic cell with positions in Å and velocities in Å/ps.

## Reproduce

Run from the checkout root with Python 3.11+ and CANVAS scientific dependencies
installed. Set `LM` to the archived LAMMPS 22 Jul 2025 – Update 2 executable and
`POT` to its `Al_mm.eam.fs` file. For the macOS wheel, expose its MPI and LAMMPS
dylib directories through `DYLD_LIBRARY_PATH`. One thread per branch reproduces
the archived runner. Point the variables below at a fresh output directory and
a local scratch directory.

```sh
case_dir=examples/coexistence_Al/eam_pilot/wide_slab/continue_200ps
parent=benchmark/coexistence/eam-al-wide-100ps-20261212
output="$PWD/benchmark/coexistence/eam-al-wide-200ps-replay"
scratch="$HOME/LocalBuilds/canvas/coexistence-al-replay"
mkdir -p "$scratch"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$scratch/mpl"
python "$case_dir/run_200ps.py" "$parent" "$output"
python "$case_dir/analyze_200ps.py" "$parent" "$output"
python "$case_dir/replay_100ps.py" "$parent" "$output"
python "$case_dir/plot.py" "$output"
```

The runner compares the restart hashes and checks the 100 ps seam and 200 ps
endpoint with zero-step LAMMPS readbacks. The analysis checks the time axis,
kinetic temperature and all new atom-wise counts of solid bonds. The CANVAS
fit tracks the two interfaces, subtracts separate local lattice motion, and
applies the unchanged stationarity test. Thermodynamic averages omit the left
endpoint of each window. Interface fits use the two window endpoints.
See the protocol and archived results (local archive `benchmark/coexistence/eam-al-wide-200ps-20261220/report.md`).

## Scope

The test compares these three correlated branches at one size. A model melting
point with uncertainty requires usable interface estimates, independent slab
preparations, and confirmation of the normal-size sensitivity. Only the
archived three-branch continuation is covered here.
