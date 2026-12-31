# EAM Al coexistence from 50 to 100 ps

Continue the three branches of the [50 ps comparison](../continue_50ps/README.md)
from the final LAMMPS restart files. The three labels describe temperatures
at the initial release, before 50 ps of normal-pressure adiabatic dynamics.
They share a single prepared configuration and velocity directions.

## Reproduction

Use the same LAMMPS binary and platform as the 50 ps archive. Provide absolute
paths LM and POT for LAMMPS and Al_mm.eam.fs. Use the original checkout-backed
CANVAS environment. Run from the repository root and select a new output path.
Each branch adds 25000 steps at 2 fs. The original NPH state is restored
using the same fix ID and pressure settings. All velocities are retained.

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
scripts="$PWD/examples/coexistence_Al/eam_pilot/wide_slab/continue_100ps"
parent="$PWD/benchmark/coexistence/eam-al-wide-50ps-20261212"
out="$PWD/benchmark/coexistence/eam-al-wide-100ps-repeat"
"$LM" -h | head
python -c 'import canvas; print(canvas.__file__)'
python "$scripts/run.py" "$parent" "$out"
for t in 900K 930K 960K; do
    "$LM" -log none -var pot "$POT" -var restart_file "$out/$t/final.restart" \
        -in "$scripts/../continue_50ps/verify.in" > "$out/$t/final.verify.log"
    grep -E '^ +50000 ' "$out/$t/"{nph,final.verify}.log
done
python "$scripts/analyze_100ps.py" "$parent" "$out" > "$out/analysis.log"
python "$scripts/../plot.py" "$out"
python "$scripts/plot_blocks.py" "$out"
```

The last three commands can be run separately on a copy of the existing results
without adding MD. Keep the parent archive available. It contains the prior
thermal and phase series and the raw 50 ps endpoint. Every new nph.dump
covers 50 to 100 ps inclusive, with one overlap frame. The merged thermal.dat
and phase.dat cover the entire 100 ps without duplication.

## Interpretation

Compare the mean temperatures in (50,100] ps and in the two consecutive
25 ps subintervals. Check 5 ps means for short-lived crossings. Assess phase
survival on every frame, and inspect pressure components and the span of
the extended conserved energy. The temperature figure uses the release
point and 0.4 ps block averages. The solid-like fraction uses 0.2 ps samples.

CANVAS recomputes q6 ordering over [50,100] ps and applies the original
two-interface velocity estimator with local lattice-motion corrections.
The main stationarity classification is saved in interfaces.json. Separate
fits to the two halves in halves.json show time-window dependence. The
subintervals share the midpoint and do not provide independent replicas.
A wide interval containing zero cannot establish velocity equivalence.
Retain all branches, including inconclusive or failed fits. Compare the
thermal histories without pooling them into a melting-point estimate.

Archived results (local archive `benchmark/coexistence/eam-al-wide-100ps-20261212/report.md`)
