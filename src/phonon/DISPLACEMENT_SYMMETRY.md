# Symmetry-reduced central finite displacements

The `[PHONON]` and `[ANHARMONIC]` tasks enable `displacement_symmetry`
by default for eligible calculators. Set it to `.FALSE.` for the full
Cartesian reference, or use a JSON boolean. `[QHA]`, `[UNFOLDING]` and
direct `DisplacementRunner` calls retain their previous opt-in behavior.
Use `symmetry_prec` in Å (default `1e-5` for phonon and anharmonic tasks).
Optional `symmetry_check` probes rotations of one perturbed geometry.
A disagreement restores the full schedule. A calculator that declares
`ifc3_space_group=False` opts out. Explicitly enabling harmonic reduction
for a custom calculator assumes covariance unless the check is requested.
See the [transport guide](../anharmonic/README.md#automatic-displacement-reduction).
Python engine parameters use the same keys. The `DisplacementRunner`
constructor remains unchanged; direct callers may set its
`displacement_symmetry` and `symmetry_prec` attributes before `run()`.

The implementation selects normalized Cartesian/diagonal seeds whose symmetry orbits
span all three displacement dimensions for every reference atom. Both signs
are evaluated for each seed. The actual sampling supercell determines the
available operations. Atom permutations preserve elements. Cartesian rotations
transform both displacement directions and force responses. Full-rank linear
least squares reconstructs compact IFC2 before the existing ASR step.

For open boundaries, operations cannot mix periodic and nonperiodic lattice
directions. A common integer translation may place the symmetry centre inside
the actual slab, wire or molecule; individual open coordinates are never
wrapped. This is conservative and may omit valid operations of tilted cells.
The calculator, constraints and any additional state must respect the selected
structural symmetry. Turn reduction off for external fields or other states
that break that symmetry but are not represented by species and geometry.

The finite candidate pool contains Cartesian axes and face/body diagonals.
Seed count is minimized within this pool, with a condition-number limit of 10
and a Cartesian fallback. This is not continuous optimization over arbitrary
directions. Both signs remain explicit; Phonopy's automatic minus-displacement
omission can still require fewer force calls. This harmonic plan also covers the
TDEP baseline. It leaves the number of thermal samples unchanged. The
anharmonic task uses the same switch for a separate cubic stencil plan.

Checkpoints retain raw measured directional central derivatives. Plan version 2
records the actual vectors; the stored raw slots are not Cartesian IFC rows
until reconstruction. Symmetry settings and the
selected task list enter their fingerprint; complete IFC2 is reconstructed
only when building the result. Incomplete pairs are recomputed on restart.
Changing reduction mode or tolerance invalidates reuse. Existing ordered CPU
workers and force batching operate on the reduced task stream.

## Independent validation

Run in the `mace` environment:

```sh
python -B src/tests/test_displacement_symmetry.py
```

Phonopy is an optional test dependency, not a runtime requirement. Tests cover
seven crystal systems, diamond, primitive fcc, graphene, a binary slab, a wire,
a molecule, a mixed-species defect, a rigidly rotated cell, and a nondiagonal
supercell. They test full versus reduced FD, independent Phonopy displacement
sets, identical-data reconstruction, frequencies at three q points (open
components zero), interruption/restart, cache invalidation and spawned workers.

Identical finite-displacement data isolate reconstruction equivalence. Different
seed directions at finite displacement have different anharmonic truncation
errors, even for a symmetry-invariant potential. Therefore independent seed
comparisons use a small step, and identical-data comparisons also use 0.01 A.
Frequency comparisons use identical masses and unit conversion constants,
and also compare signed squared frequencies. They allow extra absolute tolerance
near zero, where taking
signed square roots amplifies roundoff. These are algorithm tests with an
analytic pair potential, not accuracy benchmarks for the named materials.

Results and actual-MACE checks are recorded separately under
`benchmark/validation/displacement_symmetry/`. The supplied Phonopy reference
source is the user-provided `phonopy-main` checkout; the executable numerical
reference in this environment is Phonopy 4.11.0. Bitwise equality is not claimed.

## Current validation

The original axis-only reports remain historical artifacts. Current diagonal,
mesh, derivative and QHA validation is in
`benchmark/validation/phonon_four_optimizations/README.md`, including explicit
P1 and tilted open-boundary motifs.
