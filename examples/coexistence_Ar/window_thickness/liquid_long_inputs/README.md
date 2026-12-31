# Paired LJ interface velocities with a thicker liquid and a longer hot trajectory

Use this small argon-parameter Lennard–Jones benchmark to test whether two solid–liquid interfaces survive a fixed observation window and whether their velocities are statistically steady. One preparation at each temperature is shared by CANVAS and LAMMPS. The hot preparation is the original 79 K r00 state. The cold preparation retains the original seed and five nominal solid repeats, doubling the number of nominal liquid repeats.

| Temperature | Nominal solid + liquid FCC repeats along the normal | Atoms | Primary window | Prespecified diagnostic windows |
| --- | --- | ---: | --- | --- |
| 70 K | 5 + 10 | 960 | 10–42 ps | 10–26 and 10–32 ps |
| 79 K | 10 + 5 | 960 | 10–58 ps | 10–26, 10–42 and 26–58 ps |

The two production inputs contain the lattice vectors and positions in Å and velocities in Å/fs. Atom order is shared. At launch the readers remove the center-of-mass velocity. [70 K state](70K.json) · [79 K state](79K.json) · [Case settings](../liquid_long.json)

## Reproduce the paired calculation

Start in the CANVAS repository root with the maintained Python environment active. Set `LAMMPS_BIN` to a working LAMMPS executable with `orientorder/atom` and `coord/atom`. Use a new output directory. The historical preparation deck and previous hot trajectory under `benchmark/coexistence/` are used for preparation and verification.

```sh
case_dir="$PWD/examples/coexistence_Ar/window_thickness"
out="$PWD/benchmark/coexistence/lj-liquid-long-repeat"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1

python "$case_dir/run.py" --out "$out" --lammps "$LAMMPS_BIN" \
    --case-plan "$case_dir/liquid_long.json" &
md_pid=$!
while test ! -s "$out/clock.json" && kill -0 "$md_pid" 2>/dev/null
do
    sleep 1
done
python "$case_dir/analyze.py" --out "$out" &
analysis_pid=$!
wait "$md_pid" && wait "$analysis_pid" &&
    python "$case_dir/check_liquid_long.py" --out "$out" --lammps "$LAMMPS_BIN"
```

The time step is 8 fs. Frames are saved every 0.2 ps. Normal NPT production targets zero normal pressure with a fixed lateral cell and 1.8 ps temperature and pressure coupling times. The energy-shifted 12–6 LJ potential uses ε = 0.01032 eV, σ = 3.405 Å, and a cutoff of 8.5125 Å without a tail correction. The total wall-clock limit for this pilot is 900 s.

## Interpret the outputs

Tracking begins at 8 ps with 48 normal bins. Each outward displacement is corrected for the motion of persistent solid atoms adjacent to that face. Positive velocity corresponds to growth of the solid. Study `windows[0]` in each engine's analysis JSON for the primary decision. A missing pair of interfaces or loss of its local lattice reference ends continuous tracking. Tracking never bridges a gap. A measurable slope can still be classified as insufficient when its uncertainty leaves the steady and transient interpretations unresolved. Shorter diagnostic windows show sensitivity to the observation period.

The verification script checks the shared starting state, independently recalculates all measurable slopes by least squares, and compares per-atom ordered-bond counts against LAMMPS on the initial, terminal and first-failure frames. Both 79 K trajectories are checked against their respective archived 0–26 ps segments. Each temperature has one PDF showing both faces in both engines, one independently prepared pair, and one primary decision. Recorded results and vector PDFs (local archive `benchmark/coexistence/lj-liquid-long-20261212/report.md`)

## Reproduce the offline interval audit

The audit reads the four saved, lattice-corrected displacement series from
`benchmark/coexistence/lj-liquid-long-20261212`. It checks the estimator hash
and replays the recorded fit windows before sampling paired displacement
increments. Run these two commands from the repository root with the same
CANVAS environment. The second command also regenerates the two vector PDFs
from an existing complete `audit.json` and the original archived paths.

```sh
case_dir="$PWD/examples/coexistence_Ar/window_thickness"
out="$PWD/benchmark/coexistence/lj-uncertainty-repeat"
python "$case_dir/audit_uncertainty.py" --out "$out"
python "$case_dir/summarize_uncertainty.py" --out "$out"
```

Each test draw has a known constant or accelerating signal. The reference
intervals use separate calibration draws with the same assumed noise law.
Coverage refers to all eight quantities jointly. Unresolved outcomes count
separately from incorrect decisions. Results and interpretation (local archive `benchmark/coexistence/lj-uncertainty-20261212/report.md`)

## Validate the revised stationarity intervals offline

Use the same Python environment as CANVAS. The historical audit above now
loads the SHA-256-checked original estimator (local archive `benchmark/coexistence/lj-stationarity-refit-20261212/analysis_before.py`).
The paired validation below compares that snapshot with the currently imported
CANVAS source. It only reads saved displacements and generates statistical
controls. Neither executable starts a molecular dynamics run.

```sh
case_dir="$PWD/examples/coexistence_Ar/window_thickness"
out="$PWD/benchmark/coexistence/lj-stationarity-repeat"
python "$case_dir/validate_stationarity.py" --out "$out"
python "$case_dir/summarize_stationarity.py" --out "$out"
```

The validation checks both OLS slopes, the three contrasts per face, result
keys and the acceptance gate. Read `validation.json` for each window, noise
model, amplitude and signal. In `summary.csv`, counts for each noise model and
the grouped LJ rows overlap. A wrong decision and an unresolved decision are
distinct outcomes. In `coverage.pdf`, the error bars span one Monte Carlo
standard error conditional on the four recorded noise sources.

On a regular grid with at least 16 increments in each half, the new estimator
uses overlapping, paired, sine-weighted blocks. It estimates persistent
lag-one correlations before blocking. A joint Gaussian approximation with
Student margins includes both faces and the dependence of the slope contrasts.
Shorter and irregular series use the historical elapsed-time calculation.
Treat coverage as approximate and check the block-length sensitivity before
using single-window intervals to interpret results. The two faces and the
overlapping windows belong to the same simulation replica.

See the validation protocol (local archive `benchmark/coexistence/lj-stationarity-refit-20261212/protocol.md`)
and results (local archive `benchmark/coexistence/lj-stationarity-refit-20261212/report.md`).

## Diagnose interface position noise without MD

The archived `70K` and `79K` folders in
`benchmark/coexistence/lj-liquid-long-20261212` contain both the CANVAS blocks
and the LAMMPS NPZ files. Use the same checkout as the revised stationarity
validation above. The replay verifies the recorded estimator digest, the
corrected displacements, and the primary and diagnostic fit results before
comparing spatial estimators. Use a new output directory for each repetition.

```sh
case_dir="$PWD/examples/coexistence_Ar/window_thickness"
out="$PWD/benchmark/coexistence/lj-interface-noise-repeat"
export MPLBACKEND=Agg
python "$case_dir/extract_lj_order.py" --out "$out" &&
python "$case_dir/audit_lj_positions.py" --out "$out" &&
python "$case_dir/summarize_lj_positions.py" --out "$out"
```

The first command computes each atom's ordered Q6 bond count once from the
saved coordinates. Reuse its compressed files to rerun the last two steps.
The second command varies only the spatial measurement. It preserves the
original labels used to select the local lattice atoms, the 48-bin reference
depth, both physical tolerances and the original windows. The supplemental
fixed-drift calculation isolates changes due to the position estimator alone.

- **Soft** uses a continuous score clipped to [0, 1] between 2 and 11 ordered
  bonds. The midpoint lies at 6.5 bonds. **6 bonds** and **8 bonds** use hard
  cutoffs. The neighbor radius and Q6 bond overlap threshold stay fixed.
- **Fine** assigns atoms linearly to adjacent centers on a 192-bin periodic
  mesh. All Gaussian widths refer to the original 48-bin mesh. The standard
  deviation is 1 bin by default, 1.5 for **Wide**, and 2 for **Wider**.
- **Tanh** uses a weighted linear fit of the logit of the smoothed profile
  within 2.5 original bins of each crossing. Weights are p(1−p), where p
  is the local score. Reject reversed fits or shifts beyond one original bin.
- **Grid sensitivity** measures within-frame variation after translating and
  restoring the coordinate origin. **Half-sample disagreement** uses four
  random complementary partitions per sampled frame every 1 ps. It is a
  sensitivity diagnostic because atoms share neighbors. **Roughness** uses
  second differences and includes real motion. No temporal filter is applied.

Inspect `positions.json` for every fit, failure reason and moving-profile
control. The NPZ files with the `-tracks` suffix contain the positions and
corrected displacements. In `comparison.csv`, the four trajectories carry
equal weight. The velocity shifts compare each method with the original in
m/s. Review missing tracks and split failures before comparing mean values.
See the archived analysis (local archive `benchmark/coexistence/lj-interface-noise-20261212/report.md`).

## Compare local solid motion estimators without MD

This replay uses the two position histories saved in
`benchmark/coexistence/lj-interface-noise-20261212` and the original four LJ
archives. Run it from the repository root in the same CANVAS environment.
The scripts only analyze stored data and analytic two-frame controls.

```sh
case_dir="$PWD/examples/coexistence_Ar/window_thickness"
out="$PWD/benchmark/coexistence/lj-lattice-drift-repeat"
export MPLBACKEND=Agg
python "$case_dir/audit_lj_drift.py" --out "$out" &&
python "$case_dir/summarize_lj_drift.py" --out "$out"
```

Use `original` for the primary position comparison. The alternative spatial
profile is `soft_fine_tanh`. For each position history, four methods estimate
the *signed* normal displacement of the local lattice at each face. All use
the same solid atoms selected at both frame endpoints, the two-bin exclusion
layer and the original CANVAS reference extent. Positive interface velocity
means growth of the solid after removing that motion.

| Method | Estimator |
|---|---|
| original | CANVAS unweighted extrapolation of a linear normal strain field |
| taper | Linear regression with a one-bin raised cosine taper at either support boundary, using the smaller margin across both frames |
| huber | Huber regression with a fixed threshold of 1.345 times the initial residual MAD divided by 0.67449 |
| phase | Track the complex density mode in two depth bands and extrapolate the shifts to zero depth |

The phase estimator assumes four FCC cells across the lateral box and (001)
atomic planes. Its reference period is the lateral box length divided by
eight. A common reciprocal wave number in each frame pair removes box
dilation from the phase increment. The median atomic displacement fixes the
integer phase branch. Insufficient support or a weak mode stops that track.

The scripts verify the frozen implementation hash and original trajectory
digests. Read `drift.json` for controls, classification, interval bounds,
profiles and windows. The NPZ files retain lattice steps and integrated
interface displacements in angstrom. The CSV files separate main-window
face estimates, equal-weight averages and the sensitivity of the subtracted
motion to changing the spatial locator. All reported velocity interval
widths are half-widths in m/s. The two PDF plots show paired changes per face.
A negative value indicates a narrower interval. These tests provide no
independent thermal replicas.

Four-method results and limitations (local archive `benchmark/coexistence/lj-lattice-drift-20261212/report.md`)

## Estimate fluctuation scales and conditional sampling requirements

Use the existing spatial and lattice-motion archives above. Run from the
repository root in the original CANVAS environment. These commands read
saved data, analyze time series and generate statistical controls only.

```sh
case_dir="$PWD/examples/coexistence_Ar/window_thickness"
out="$PWD/benchmark/coexistence/lj-fluctuations-repeat"
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
python "$case_dir/audit_lj_fluctuations.py" --out "$out" &&
python "$case_dir/check_lj_fluctuations.py" --out "$out" &&
python "$case_dir/plan_lj_sampling.py" --out "$out" &&
python "$case_dir/plot_lj_fluctuations.py" --out "$out"
```

The primary series uses the original location and drift estimators. Each
face has a positive outward displacement. After removing independent linear
trends, the half-sum gives the growth mode and the right-minus-left
half-difference gives the center mode. Both are relative to the local
lattice. The geometric width and center in the box are checked separately.

- `channels.csv` contains both faces and modes for all eight processing
  choices. The `primary` flag identifies the four primary paths. First ACF
  crossings use a 0.2 ps grid. A missing crossing stays blank. Integrated
  ACF values use dt times one half plus the signed sum through the indicated
  cutoff. The time units are ps, displacement units Å and diffusivity units
  Å²/ps. Slope estimates allow a free intercept.
- `lags.csv` contains overlapping time-origin averages up to one quarter of
  each window. Compare OLS and endpoint detrending. Check `finite_window.csv`
  for the downward bias on independent increments. This control does not
  calibrate the actual LJ noise. Correlations in `coupling.csv` and `cross.csv`
  describe single trajectories. Positive lag shifts the right face later.
- `power.csv` contains paired circular-block scenarios at 10, 25 and 40 m/s
  in magnitude. Each row uses 300 walks. The same noise draws are used across
  speeds and amplitude factors. The `steady_xN` columns count accepted
  constant-speed controls when step noise is divided by sqrt(N). These are
  hypothetical variance factors. The simulated durations and cell sizes
  stay fixed. `replicas.csv` assumes independent trials at each temperature
  with the same eligibility probability. It counts eligible replicas only.
  A resolved sign and melting bracket require additional checks.

Results and limitations (local archive `benchmark/coexistence/lj-fluctuations-20261212/report.md`)

## Validate joint screening of independent replicas offline

This diagnostic uses the four stored drift-corrected paths above and
the original initial-state receipts. The same preparation was shared by
both engines at a given temperature. Each engine and temperature therefore
has a single real preparation. Never count the two faces, different time
windows or the two engines as additional independent preparations.

Use a new output directory and run the following commands from the
repository root in the same CANVAS environment. None starts an MD job.

```sh
case_dir="$PWD/examples/coexistence_Ar/window_thickness"
out="$PWD/benchmark/coexistence/lj-joint-repeat"
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
python "$case_dir/sample_lj_joint.py" --out "$out" &&
python "$case_dir/audit_lj_joint.py" --out "$out" &&
python "$case_dir/check_lj_joint.py" --out "$out" &&
python "$case_dir/plot_lj_joint.py" --out "$out"
```

The sampler preserves each pair of increments in circular blocks of 4,
16 and 32 steps, with independent starting points per synthetic replica.
Additional AR(1) controls use independent face increments with a stationary
standard deviation of 0.5 Å and lag-one correlation of 0.85. The NPZ files
cache the eight CANVAS estimates and half-widths for each path. Reuse them
for the last three commands. The regular-grid estimator removes linear
trends from increments before computing widths. Adding a quadratic signal
to positions leaves this residual covariance unchanged. Scaling the noise
scales the half-widths. Direct full-path fits verify the shortcut.

Each noise model uses 64 independent groups of 24 paths. Smaller groups are
nested prefixes. Amplitude scales, scenarios and screening rules reuse those
same draws. The first 70 K CANVAS four-step stratum was examined in a pilot.
All its rows remain in `groups.csv` but are excluded from `summary.csv`.
The latter has 704 LJ groups or 128 AR groups per setting. These sample
counts describe statistics conditional on four stored noise records.

- `individual` requires at least three individually steady fits. The other
  rules first exclude individually nonstationary paths. Only complete,
  physically eligible paths may enter the joint analysis.
- `joint` bounds the full speed and each of three contrasts on each face
  with Student intervals across preparations. A ninth interval bounds the
  mean signed speed. All nine share a 5% Bonferroni family error budget.
  Two faces contribute one mean per replica for direction.
- `guarded` also checks the RMS contrast magnitudes and RMS full-speed
  deviations. `maximum` instead checks individual point estimates and
  maximum full-speed deviations. Failure of these checks is inconclusive.
  Neither veto proves the absence of hidden heterogeneity.
- `false_accept` counts certified groups retaining any known transient or
  certifying a common speed for the opposite-speed challenge. For mixtures,
  rejecting all actual transients before certifying the clean remainder is
  allowed. `wrong_sign` is evaluated only on positive, negative and zero
  constant-speed tests. `unsafe_direction` counts signs attached to invalid
  groups. `rejected` means conclusive group-level nonstationarity. Baseline
  exclusions are reported as individual counts in `transient_removed` and
  `steady_removed` instead. All thresholds refer to m/s.

The numerical exercise tests a candidate procedure, with no changes to
production classification or melting inference. The detailed
protocol (local archive `benchmark/coexistence/lj-joint-screen-20261212/protocol.md`)
and results (local archive `benchmark/coexistence/lj-joint-screen-20261212/report.md`)
record controls, exclusions and limitations.

## Offline hierarchical screening of hidden transients

Use the previous joint-screen archive and the four drift-corrected LJ records
to test whether partial pooling conceals a transient. Run from the repository
root with the same CANVAS environment. Choose an empty output directory.
These scripts fit stored displacements and synthetic controls only.

```sh
case_dir="$PWD/examples/coexistence_Ar/window_thickness"
out="$PWD/benchmark/coexistence/lj-hierarchical-repeat"
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
python "$case_dir/sample_lj_hierarchy.py" --out "$out" &&
python "$case_dir/replay_lj_outliers.py" --out "$out" &&
python "$case_dir/check_lj_hierarchy.py" --out "$out" &&
python "$case_dir/audit_lj_hierarchy.py" --out "$out" &&
python "$case_dir/trace_lj_hierarchy.py" --out "$out" &&
python "$case_dir/plot_lj_hierarchy.py" --out "$out"
```

- The sampler checks the archived false admissions before generating a
  separate set of 64 groups per source and block length. The third array
  slice per path contains marginal standard errors before simultaneous
  scaling. The old 97 cases are selected failures and have their own CSV.
- The offline candidates use marginal Gaussian random effects with estimated
  between-replica variance. Each group must pass the joint t check and all
  included replicas must pass the pooled interval and speed-spread checks.
  `eb_external` vetoes unresolved disagreement with other preparations.
  `eb_confirmed` refits only the individually steady subset.
- In `summary.csv`, divide `false_accept` by `groups` for unconditional risk
  and by `accepted` for risk given admission when the denominator is positive.
  `incompatible` also counts the opposite-speed challenge. Use
  `shrinkage.csv` to identify cases whose injected path crossed the boundary
  during pooling. Prefix sizes, noise amplitudes and signals reuse draws.
- Read the protocol (local archive `benchmark/coexistence/lj-hierarchical-20261212/protocol.md`)
  and validation report (local archive `benchmark/coexistence/lj-hierarchical-20261212/report.md`)
  before interpreting the results. Only the original preparations count
  toward physical inference. The study leaves production screening unchanged.
