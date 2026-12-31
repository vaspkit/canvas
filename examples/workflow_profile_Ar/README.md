# Structure provenance through a small graph

Run from a fresh copy of this folder using one of these commands.

    python run.py
    canvas --run task.in --result-file receipt.json
    canvas --run task.json --result-file receipt.json

Use `canvas --run task.json --resume --result-file reuse.json` to
inspect reuse. Keep the same file location and the output directory.

The oblique Ar cell is doubled with an off-diagonal matrix. Removal
of the fourth atom leaves three. Fix z of atom one, apply a 2% cell
strain at fixed Cartesian positions and translate by a specified vector
in angstroms. The single-point branch feeds a typed energy/forces port
into the final profile. The remaining properties are explicitly skipped.
The energy-shifted LJ pair sum gives -0.007646155549655825 eV.
The seven-node calculation gives -0.007646155549655828 eV. Inspect
all seven reused flags in the second receipt. This fixture
illustrates provenance, not an equilibrium crystal.
