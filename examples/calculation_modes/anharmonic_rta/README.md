# Three-phonon scattering in an FCC argon control

Use this small system to test image ordering, the third-order force constants,
linewidths, lifetimes and the relaxation-time sum. LJ parameters in
[task.json](task.json) specify ε = 0.01032 eV, σ = 3.405 Å and a 5.5 Å cutoff.
The structure is periodic. Both harmonic and cubic responses use a
3 × 3 × 3 supercell. Pair and triplet selection both use 4.1 Å.

## Run

From the Python repository root, choose a new directory for each route.

~~~sh
run="$(mktemp -d benchmark/third-order.XXXXXXXX)"
python -IB examples/entry_points/prepare.py calculation_modes/anharmonic_rta \
  --out "$run/argon"
cd "$run/argon"
canvas --run task.json
~~~

This job uses many small force evaluations. Use a CPU allocation for repeated
runs. The generated `task.in` and API launcher use the same 0.03 Å central
displacements. The paired verifier (external reference `../canvas++/examples/README.md`)
also checks direct CLI flags and MCP. Historical 2 × 2 × 2 examples have a
different image convention. Opposite nearest-neighbour cells can coincide
modulo two and cancel an odd derivative. Do not reuse those checkpoints.

Keep `disp_step = 0.03` in the cubic section when editing this input.
Both parameter registries declare 0.03 Å. Without an explicit value, the
legacy C++ task reader uses 0.01 Å, while the Python solver uses 0.03 Å.
The paired preparer carries the Python setting into both staged files
and records it in `source.json` when the original setting is absent.
This setting is independent of `ifc2_disp` for the harmonic calculation.

## Interpretation

Compare both trailing site indices relative to the anchor, including the
lattice offsets. Frequencies are in THz, cubic constants in eV/Å³, lifetimes
in ps and conductivity in W/(m K). For a mode with zero linewidth the
lifetime can be infinite. Compare the mask before computing finite errors.
Never replace infinity by an arbitrary finite lifetime.

At 20 K and 35 K the paired records (external reference `../canvas++/runs/global-parity/r6/checks/framework/replay02/comparison.json`)
passed the API, direct CLI, INI, JSON and MCP checks on each engine.
The largest finite lifetime difference was 1.430e-10 ps or less.
The scenario table (external reference `../canvas++/runs/global-parity/r6/TEST_MATRIX.tsv`)
records separate momentum and null-space controls. A 3 × 3 × 3 integration
mesh is a diagnostic setting. This does not measure the thermal conductivity
of real argon.
