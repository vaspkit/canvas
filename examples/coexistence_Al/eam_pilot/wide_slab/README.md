# EAM Al coexistence with matched release states

## Question and scope

Can an Al slab retain two distinct interfaces after a change in kinetic
energy? Does the resulting NPH temperature become insensitive to the
initial kinetic temperature? This small benchmark pairs three releases
from a **single** two-phase parent. All positions, masses, box lengths and
velocity directions agree at release. This controls one source of bias
seen in the [earlier three-temperature test](../three_temperatures/README.md).
The new geometry, temperature range and preparation all changed, so the
difference between the two studies cannot isolate a size effect.

## Protocol

1. Start with a periodic 6 × 6 × 20 FCC (001) slab of 2880 Al atoms. The
   in-plane lattice parameter is the previous pilot's relaxed box length
   divided by four. Warm the crystal for 1.5 ps. Freeze atoms selected by
   their current height below 7.75 lattice periods. Heat the mobile atoms
   to 2300 K for 3 ps and cool at 930 K for 1.5 ps. Global temperatures
   during pinning include the stationary particles.
2. Assign fresh velocities to all atoms and run normal-pressure NPT for
   3 ps at 930 K and zero external normal pressure. Save the common parent.
3. Rescale velocities once to 900, 930 and 960 K. Integrate with LAMMPS
   at 2 fs per step with fixed lateral lengths and zero normal load. The
   pressure damping time is 0.8 ps. The 930 K reference sets the barostat
   inertia only. Solidification can warm the sample and melting can cool it.
   Distinct initial enthalpies can give different solid fractions even at
   a common coexistence temperature.
4. Cross-check the common geometry with CANVAS and standard LAMMPS eam/fs.
   Production uses the optimized LAMMPS eam/fs/opt implementation. Replay
   100 steps for each exact release using CANVAS normal-cell NPH. Compare
   temperatures at steps 0, 50 and 100 and fractional-coordinate residuals
   converted to Å in the LAMMPS box at step 100.

## Running from the repository root

Use the [pilot environment](../README.md), with LAMMPS OPT support in
addition to the requirements there. Set LM and POT to absolute paths.
Use the same Mendelev Al_mm.eam.fs table (hash checked by run.py).
A new output directory is required. Run the replay concurrently once all
three dumps contain a second frame to share the integration time budget.

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
scripts="$PWD/examples/coexistence_Al/eam_pilot/wide_slab"
out="$PWD/benchmark/coexistence/eam-al-wide-repeat"
test ! -e "$out"
python -c 'import canvas; print(canvas.__file__)'
"$LM" -h | grep eam/fs/opt
python "$scripts/run.py" "$out" &
job=$!
for t in 900 930 960; do
    file="$out/${t}K/nph.dump"
    until test -s "$file" && grep -q '^100$' "$file"; do
        kill -0 "$job" || exit 1
        sleep 3
    done
done
python "$scripts/replay.py" "$out" > "$out/replay.log"
wait "$job"
python "$scripts/assess.py" "$out" > "$out/analysis.log"
python "$scripts/plot.py" "$out"
```

The LAMMPS timer targets 750 seconds including preparation, with a cap of
50000 production steps per release. The total time on other machines also
depends on the replay and analysis cost. Use only the last two commands on
a copy of the archive for offline analysis. Keep the raw dumps, restart
files and logs. Do not use a second velocity rescaling when extending NPH.

## Reading the evidence

- Compare equal times ending on a 0.4 ps boundary. In each PDF the shaded
  half is the averaging window and the dashed line divides it into two
  blocks. The temperature plot averages four 0.1 ps observations per point
  after the initial value. The phase plot uses every 0.2 ps snapshot.
- The solid-like label requires seven neighbors with normalized q6 overlap
  above 0.7 within 3.6 Å. CANVAS checks two crossings of the smoothed
  48-bin profile at 0.5 and recomputes local order over the fit interval.
  See each interfaces.json for the two-sided velocity stationarity test.
- Check temperatures, solid fractions, normal and lateral pressures, and
  extended energy drift together. A small inter-branch range in summary.json
  cannot establish convergence with one parent and a short observation.
  These branches cannot supply an independent-replica confidence interval.
  See the archived report (local archive `benchmark/coexistence/eam-al-wide-20261212/report.md`).
