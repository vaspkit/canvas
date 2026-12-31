# PbTiO3 neutral twins and domain-wall motion

Start in `examples/domain_wall_PbTiO3/`. Supply the trusted checkpoint
`../../models/MACEField-MH-1.model` with the `pt_head` head. The polar
POSCAR was relaxed at fixed lattice from the corresponding
[thermal example](../phase_transition_PbTiO3/) with a force threshold
of 1e-5 eV/Å. The parent is `reference.vasp`. Both have five atoms.

Run the following commands in a clean copy of this directory. Each uses
its own output prefix. The JSON input `task.json` and `python run.py`
are alternatives to `canvas task.in`. Run them in separate copies.

```bash
canvas --run build.json
canvas task.in
canvas --run twin.json
canvas --run migration.json
```

1. Check that `build_3_initial.vasp` has 30 atoms and the layer profile
   has two crossings. Construction only does not provide an excess.
2. Inspect `wall_ferroelectricity.json`. Check the reference charges,
   force residual and signed mean energy of the two unpinned 180° walls.
   To test separations, set `wall_periods = [3, 4, 6]` in a fresh copy.
   For a 120-atom test set `wall_periods = [12]` and `switch_steps = 400`.
   This extends only the normal direction. In the archived test, several
   long-cell relaxations exhausted this budget. Always inspect the final
   mobile force and the reference stability before interpreting an energy.
3. For the pinned 90° case inspect `twin_ferroelectricity.json`. Compare
   the matched plane vectors and the measured angle. The core-plane
   constraints differ from the unpinned reversal calculation.
4. The 180° band uses 3 interior image(s) and a fixed plane per domain.
   Compare `migration_walls.dat` with `migration_images.extxyz`. The
   trajectory must translate one wall by a layer while retaining the
   other. The elementary path remains a diagnostic. The small cell has
   unstable transverse modes, so the path rise is not a certified
   activation barrier.

The one-image PbTiO3 single-wall trial did not converge. Use the supplied
three-interior-image input. The paired 180° trial remains unverified.

Run `canvas --run workflow.json` to evaluate all four jobs from the
same primitive input. Single-size results expose a wall structure with
unique atom IDs. Use `python run.py migration.json` for the Python route.
Each JSON deck except the workflow has a matching INI deck.

The optional `twin_hop.json` is a **negative control**. The three-layer
90° endpoints with identical anchors do not make the requested full
hop. Expect a nonzero exit with the wall displacement diagnostic.
Do not report a zero barrier.

[Method](../../src/ferroelectricity/README.md) ·
Results and limits (local archive `benchmark/validation_runs/domain_wall_b4xQJubP/REPORT.md`)
