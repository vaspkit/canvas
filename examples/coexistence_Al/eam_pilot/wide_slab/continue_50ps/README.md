# Continue three Al NPH branches to 50 ps

Use the [original 2880-atom slab](../README.md) to check whether temperature
and phase fractions settle when the observation time increases. The 900,
930 and 960 K labels are the original release temperatures. No additional
temperature control or velocity assignment is performed. The saved NPH
state is restored with the same fix ID and style. The total time interval
starts at the original release. At 2 fs per step, 50 ps ends at step 25000.

## Reproduction

Use the original LAMMPS build and platform for the binary restarts and the
same checkout-backed CANVAS Python environment. Set LM to the absolute LAMMPS
executable and POT to the original Al_mm.eam.fs file. The runner verifies
the model and parent restart hashes. Use a new output directory.

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
scripts="$PWD/examples/coexistence_Al/eam_pilot/wide_slab/continue_50ps"
parent="$PWD/benchmark/coexistence/eam-al-wide-20261212"
out="$PWD/benchmark/coexistence/eam-al-wide-50ps-repeat"
"$LM" -h | head
python -c 'import canvas; print(canvas.__file__)'
python "$scripts/run.py" "$parent" "$out"
python "$scripts/analyze_50ps.py" "$parent" "$out" > "$out/analysis.log"
python "$scripts/../plot.py" "$out"
```

The final two commands repeat only the analysis and figures. Use a copy of
the output archive for that purpose. Keep the original archive available.
Running three single-process continuations concurrently takes substantially
longer than the short pilot. Intermediate restarts are saved every 5000 steps.

## Checks and interpretation

- Verify all 11 thermodynamic fields at the restart and reattachment of
  the saved barostat variables. For 900 and 930 K, compare duplicate frames
  at step 6200 up to periodic translations. The 960 K restart at step 6250
  has thermodynamics but no corresponding old atom dump. Check its reconstructed
  kinetic temperature, then exclude that off-grid frame from phase averages.
- The merged series have 501 temperature records at 0.1 ps and 251 phase
  snapshots at 0.2 ps. Means use right-closed intervals excluding the left
  endpoint. The primary interval is (25, 50] ps. Also examine its two
  12.5 ps halves and successive 5 ps blocks. Each temperature marker after
  the initial value in the PDF represents a 0.4 ps mean.
- The original CANVAS fit uses both endpoints in [25, 50] ps for tracking.
  It recomputes the q6 order parameter and subtracts local lattice motion on
  each side. See interfaces.json for confidence bounds and rejection reasons.
  A stable velocity could still be nonzero. The velocity test alone cannot
  certify a common temperature or thermodynamic equilibrium.
- The parent and continuation directories together contain the full raw
  trajectory. The new thermal.dat and phase.dat already include the parent
  prefix. Avoid appending it a second time.
- These releases share one parent. Their spread measures sensitivity to the
  initial kinetic energy over this interval. It cannot give the sampling
  uncertainty across independent preparations.

## Read back a saved state

For an independent check of printed thermodynamics without advancing time,
run the following for each branch, substituting checkpoint.25000.restart
for final.restart to check the regularly saved checkpoint as well.

```bash
for t in 900 930 960; do
    "$LM" -log none -var pot "$POT" -var restart_file "$out/${t}K/final.restart" \
        -in "$scripts/verify.in" > "$out/${t}K/final.verify.log"
    grep -E '^ +25000 ' "$out/${t}K/"{nph,final.verify}.log
done
```

50 ps validation report (local archive `benchmark/coexistence/eam-al-wide-50ps-20261212/report.md`)
