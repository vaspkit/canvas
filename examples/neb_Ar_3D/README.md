# 3D solid-state climbing-image NEB

Run one of these commands in a fresh copy of this directory.

```sh
canvas --run task.in
canvas --run task.json
```

Both decks use the same two Ar sites, LJ parameters (epsilon 0.2 eV,
sigma 1 Å, cutoff 1.51 Å) and three intermediate images. Exchanging
the two in-plane lengths connects symmetry-related variants at fixed
atom correspondence. This educational model tests a homogeneous cell
distortion. Its barrier depends on the path and LJ cutoff.

Check for convergence in the report. The zero-pressure barrier is about
0.07372110 eV per two-site cell, with the climbing image at index 2.
Read the projected strain residual in GPa from the cell table and
the lattice of each image from the ExtXYZ trajectory. The energy and
cell tables from both input formats should match. The POSCAR files
rely on the deck for periodicity.

See the [method, units and limitations](../../src/neb/README.md#solid-state-neb).
