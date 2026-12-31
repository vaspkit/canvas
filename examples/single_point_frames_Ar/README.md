# Independent Ar frames

Run one of the following in a fresh copy of this folder.

```bash
canvas task.in
canvas task.json
python run.py
canvas --task single_point --input-structure frames.extxyz --potential-type lj --lj-epsilon 0.01032 --lj-sigma 3.405 --lj-cutoff 5.5 --all-frames true --output-prefix ar
```

The periodic dimer and isolated trimer deliberately use different cells,
atom counts and IDs. Check energies in eV, forces in eV/angstrom, stress
in eV/angstrom³ and the frame-specific atom IDs in `ar_frames.json`.
The frame directory includes independent restart records. Reuse it with
`canvas task.json --resume` after interruption. A changed input file or
model invalidates recovery. A failed force calculation preserves its
original zero-based frame index and can be retried on resume. An invalid
stream stops parsing. This is an algorithm check, not a real Ar fit.
