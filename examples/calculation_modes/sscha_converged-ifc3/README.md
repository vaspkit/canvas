# A small SSCHA fixed-point and inversion check

The FCC argon control uses LJ at 20 K, an eight-site periodic sampling
supercell, 48 configurations per update, seed 42 and at most 12 updates.
The frequency tolerance in [task.json](task.json) is 0.15 THz. No centroid or
cell relaxation is requested. The final ensemble also tests the stochastic
third-order estimator and scattering interface.

~~~sh
run="$(mktemp -d benchmark/sscha.XXXXXXXX)"
python -IB examples/entry_points/prepare.py calculation_modes/sscha_converged-ifc3 \
  --out "$run/argon"
cd "$run/argon"
canvas --run task.json
~~~

Run from the Python checkout root. The generated INI and Python launcher
use the same physical controls. To resume an interrupted calculation on
the same engine, keep the trial IFC checkpoint and its `.sscha.npz` companion
together. Use `canvas --run task.json --resume`. A committed update includes
the ensemble state. Changing the sample count invalidates the restart.

## Checks and limits

The paired verifier (external reference `../canvas++/examples/README.md`) compares API,
direct CLI, INI, JSON and MCP on both engines. Each ensemble must reproduce
its own spectrum from the mass-weighted tensor. Random streams can differ
between libraries. Use the common-seed stream check within a given build
and physical invariants across independent streams.

In this two-repeat centrosymmetric model the opposite neighbours coincide
in the periodic representation. The cubic contribution is an inversion-null
control. A zero signal here does not demonstrate finite scattering rates.
Use the [three-repeat calculation](../anharmonic_rta/README.md) for those.

The retained results (external reference `../canvas++/runs/global-parity/r6/checks/framework/replay02/comparison.json`)
record the actual errors and masks. All five routes per engine passed the
predefined tests. This small fixed-point tolerance is for demonstration.
Check the reported convergence flag before using any final tensor. The
interruption evidence (external reference `../canvas++/runs/global-parity/r6/checks/sscha-resume/h15/check.json`)
uses a distinct 13-sample, three-update case to test restart semantics.
