# Matched LJ interface pilot at 70 and 79 K

The [longer hot trajectory and thicker cold liquid](liquid_long_inputs/README.md)
follow-up uses the same classifier, two archived production inputs, and a separate output directory.

This single-pair diagnostic tests whether an outward solid–liquid interface velocity is resolved in a fixed observation window. Use it to distinguish a short-lived two-phase slab from a noisy, measurable interface. A melting-point estimate requires independently prepared replicas at both temperatures.

| Temperature | Change from the 640-atom reference | Primary window |
| --- | --- | --- |
| 70 K | Reuse the original r00 initial state. Extend production to 42 ps. | 10–42 ps |
| 79 K | Prepare a 960-atom 4×4×15 FCC cell. Keep ten nominal crystal repeats solid while melting the remaining five, then release all atoms. Increase the normal bin count to 48. | 10–26 ps |

At each temperature, the two engines receive the same cell, coordinates and velocities after removal of center-of-mass motion. They use 39.95 u atoms, the energy-shifted LJ potential with ε = 0.01032 eV, σ = 3.405 Å and cutoff 8.5125 Å, with the tail correction off. Only the normal box dimension varies. The target pressure is zero, both coupling times are 1.8 ps, the integration step is 8 fs and frames are saved every 0.2 ps. The historical prepared state and LAMMPS preparation deck are referenced by path and seed in the [fixed protocol](protocol.json).

## Run

Use the maintained CANVAS Python environment and a LAMMPS executable containing `orientorder/atom` and `coord/atom`. Set `LAMMPS_BIN` to its absolute path and provide its matching MPI library. Start from the repository root. Choose a new output directory. Existing pilot data and the earlier LJ archives are needed for the same-seed comparison.

```sh
case_dir="$PWD/examples/coexistence_Ar/window_thickness"
out="$PWD/benchmark/coexistence/lj-window-thickness-repeat"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1

python "$case_dir/run.py" --out "$out" --lammps "$LAMMPS_BIN" &
md_job=$!
while test ! -s "$out/clock.json" && kill -0 "$md_job" 2>/dev/null; do sleep 1; done
python "$case_dir/analyze.py" --out "$out" &
analysis_job=$!
wait "$md_job" && wait "$analysis_job"
```

The clock starts once for both temperatures. CANVAS commits trajectory blocks during production. The deadline leaves time for analysis. The cold diagnostic windows are 10–26 and 10–32 ps. The hot diagnostic window is 10–18 ps. Both interfaces are tracked continuously from 8 ps, stopping at their first loss of spatial resolution. A missing section is recorded in the per-engine JSON.

For comparison to the archived cold trajectory, the following command uses the exact Python entry point of the historical benchmark. It verifies all saved coordinates, velocities, cells and thermodynamic columns through 32 ps before its result is selected for the cold comparison. This is a reproducibility check of the **same** preparation. Separate checkpointed results are retained. Run the remaining checks within the original time budget.

```sh
python "$case_dir/replay_cold.py" --out "$out" &&
python "$case_dir/verify.py" --out "$out" --lammps "$LAMMPS_BIN" &&
python "$case_dir/summarize.py" --out "$out"
```

## Read the results

The two Q6 interface positions are determined from a smoothed normal profile at the 0.5 crossing, using a 4.8 Å neighbor cutoff, a bond correlation threshold of 0.7 and at least seven ordered bonds. Each face moves relative to its local solid lattice. Positive displacement corresponds to growth of the solid. The production classifier estimates simultaneous intervals for full- and half-window slope differences. The allowed difference on each face is the larger of 1 m/s and 25% of the magnitude of its full-window velocity.

Check `accepted` and `reasons` in each primary fit. `raw_velocity_m_s` describes motion observed in that window when the geometry can be fitted. Also inspect both temperature and normal-pressure checks. `last_tracked_ps` and `first_failed_ps` locate a lost interface. The shaded region of each displacement PDF is its primary window. Crosses mark the last valid displacements before tracking loss. The external Q6 checks include old and thickened hot slabs, both hot endpoints and the cold tracking loss. Recorded results, PDFs and interpretation (local archive `benchmark/coexistence/lj-window-thickness-20261212/report.md`)
