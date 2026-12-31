# A one-dimensional Ar jump between two fixed atoms

This example starts near the right minimum. It supplies neither an endpoint
nor a prescribed saddle. Two fixed Ar atoms at x = 3.4 and 6.6 Å interact with
a third atom constrained to the x axis. For 3.4 < x < 6.6 Å, define
`v(r) = 4ε[(σ/r)^12 − (σ/r)^6]`. The x-dependent energy is the sum
`v(x − 3.4) + v(6.6 − x)` up to a constant cutoff shift. With ε = 0.2 eV,
σ = 1 Å and a 3 Å cutoff the two minima have equal energies. The saddle is at
x = 5 Å. The forward and reverse barriers should both be about 0.120178 eV.

Run **one** command in a fresh copy.

```sh
python run.py
canvas task.in
canvas --run task.json
```

The fully specified direct CLI form uses the same settings.

```sh
canvas --task akmc --input-structure POSCAR --system.lattice-dim 3D \
  --system.output-prefix akmc --potential-type lj --lj-epsilon 0.2 \
  --lj-sigma 1 --lj-cutoff 3 --cpu-threads 1 --num-workers 1 \
  --akmc.output-dir results --temperature-k 600 --kmc-steps 3 \
  --random-seed 4 --select-atoms all --initial-displacement 0.2 \
  --force-tol 1e-5 --max-iters 100 --min-searches 2 --repeat-window 1 \
  --max-searches 24 --prefactor-mode constant --attempt-frequency 1e13 \
  --single-vacancy false --akmc.auto-plot false
```

For MCP, start `canvas --mcp --root . --allow-execute --allow-operation akmc`
in a fresh copy. Pass the contents of `task.json` as the `request` object
to `execute_request` with `workdir` set to `.`. See the
installed-wheel check (local archive `benchmark/akmc-validation/routes/verify.py`)
for a complete stdio exchange and the equivalent typed workflow.

Inspect `results/akmc_report.json` for the actual termination status and
the search histories in `results/akmc_catalog.json`. The first five columns
of `results/akmc_events.dat` identify the jump, states, channel and catalog
version. The following columns give rates, physical times in seconds,
barriers and prefactors. `results/akmc_trajectory.extxyz` starts at the
relaxed minimum. Three committed jumps give four frames.

Seed 4 and a short repeat window make this a reproducible adapter check.
Rediscovering a channel does not establish catalog completeness. Three
jumps cannot establish diffusion. Check for `insufficient_sampling`.
For a separate harmonic-prefactor trial change `prefactor_mode` to
`vineyard` in a clean directory. The constant trial frequency is then unused.

Preserve `results/checkpoint.json` **and** the adjacent
`checkpoint.json.akmc/` journal. To extend a run, increase `kmc_steps` in
the original manifest and run `canvas --run task.json --resume`. After
`search_incomplete` or `no_verified_event` increase `max_searches` instead.
Changing a scientific input such as temperature requires a fresh run.
