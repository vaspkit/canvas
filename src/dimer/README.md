# Minimum-mode saddle search

Copy [the three-atom example](../../examples/dimer_Ar/) into a writable
directory. Keep the POSCAR, its selective constraints and the input deck
together. Use a fresh copy for each run.

```sh
canvas --run task.json --validate-only
canvas --run task.json
```

The equivalent example commands are `canvas task.in` and `python run.py`.
Use `canvas --template dimer` for a fresh JSON template. In Python,
`DimerEngine(struct, potential, params).run()` returns a `DimerResult`.
The potential must provide forces. The cell stays fixed.

## What to inspect

Open `canvas_report.json` and inspect each entry in `searches`. In the example,
two fixed atoms bracket a mobile atom. Its saddle should lie within 0.001 Å
of x = 5 Å with maximum active force below 1e-5 eV/Å. The restricted Hessian
must have one negative eigenvalue and no unresolved soft internal modes.
The toy pair potential tests the search, not a bulk Ar activation energy.

A successful run can contain failed starts. The receipt gives the number of
verified searches and the first verified energy, maximum force and axial
curvature. `converged` means at least one verified first-order saddle.
`canvas_saddles.extxyz` contains unique verified geometries when present.
Read the report for this run before using a geometry left by an older run.
`auto_plot` enables the force plot. Replace `canvas` with your `output_prefix`.

## Algorithm and controls

The rotating dimer estimates the Hessian action on a unit direction n from
[F(x − δn) − F(x + δn)]/(2δ). Rotation reduces the Rayleigh quotient.
In a convex region the search climbs axially. In negative curvature it
reverses the force along n while relaxing transverse coordinates. A final
projected Hessian check distinguishes a saddle from a minimum, a higher
index stationary point or an unresolved result.

- `select_atoms` and `radius` (Å) define the mobile region. Check that the
  resulting active subspace includes the proposed rearrangement.
- Supply a flattened 3N Cartesian `direction` or use `starts` and
  `random_seed` to sample initial directions. Multiple starts may find the
  same transition state.
- `dimer_separation` is the half-distance in Å. Compare separations if
  force noise or numerical differentiation changes the sign of a soft mode.
  `rotation_tol` has units of eV/Å². `force_tol` uses eV/Å. `max_step`
  limits the translation in Å and `max_iters` bounds the search.
- Enable `downhill_check` and choose `downhill_step` in Å to relax both
  sides of the unstable direction. Identify both minima and evaluate their
  energies on the same potential before reporting a barrier.
- Resume a matching `checkpoint_file` with `resume_calc`. Use a new directory
  when changing the potential, constraints or initial geometry.

For a known pair of endpoints, see [NEB](../neb/README.md). A constrained
saddle need not be stationary when additional degrees of freedom are freed.

## Reviewing saved evidence

Import `diagnostic` from `canvas.io.result_diagnostics`. Additional
evidence belongs in the offline field mapping. It adds no input keywords.

For a stored search, `diagnostic("dimer", {"searches": rows})` checks
the recorded first-order classifications against the mobile-space spectra.
It requires one negative eigenvalue separated from zero. The original search
also tests the Hessian asymmetry. A missing spectrum leaves the order
unverified. Separate downhill branches are needed to identify the connected
minima.

## Directed initial searches

Use `canvas.dimer.engine.seed_direction(engine)` for the lowest projected
curvature of the selected mobile region. Alternatively supply a Cartesian
`vacancy_a` and `radius_a` to direct the nearest eligible atom into a
vacancy. Pass the returned flattened list as `direction` to a new engine.
Use a separate prefix and checkpoint for each direction type. Monitor
the force calls including initialization and both downhill relaxations.
`search_catalogue(result, direction_type, force_calls)` retains two-sided
first-order hits and the failure count. Unique saddle geometries alone do
not establish distinct channels. Compare endpoints and enforce the same
total evaluation budget for directed and random runs.

**canvas.dimer.engine.compare_searches(runs, cell_a, pbc, position_tol_a)**
accepts raw search tables with **direction_type**, **force_calls** and
**searches**. Use identical budgets and labelled atoms. Both downhill
branches and a resolved first-order spectrum are required. Channel
matching permits path reversal while preserving relative winding
between each saddle and its endpoints. Inspect both **hits** and
**excluded** counts. A search initialized near a saddle tests recovery
and the initial direction, whereas blind discovery requires independent
starts throughout the basin.
