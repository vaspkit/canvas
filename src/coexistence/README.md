
# Adaptive solid–liquid coexistence

```ini
[coexistence]
temperature_grid_k = [70,85,100]
melting_prepare_temperature_k = 160
replicas = 3
refinement_rounds = 4
target_width_k = 2
random_seed = 617
```

Use a periodic single-component slab with the interface normal along the
third cell axis. Adjust `site_cutoff`, times and temperatures for the
material. Call `canvas.coexistence.engine.run_coexistence(structure,
potential, params)` or the matching calculation task. See
`coexistence.json` and the per-replica interface and checkpoint files.

![Solid–liquid coexistence — Bracket the melting temperature and refine with new replicas while the budget allows.](figures/coexistence.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Independent slab preparations] --> B[Normal pressure production]
    B --> C[Track both interfaces and test stationarity]
    C --> D[Replica intervals and signs]
    D --> E[Bracket or unresolved]
    E --> F[Optional new temperature]
    F --> A
```

</details>

Only accepted steady, thermodynamically valid velocities enter each mean.
Three or more independent preparations are needed for a two-sided 95%
Student interval. Positive growth at $T_c$ and negative growth at $T_h$
give $T_m=T_c+(T_h-T_c)v_c/(v_c-v_h)$. The kinetic slope magnitude is
$(v_c-v_h)/(T_h-T_c)$. Bootstrap uncertainty is conditional on the selected
endpoints. Adaptive intervals do not provide simultaneous 95% coverage.

Zero rounds retains the supplied grid. Otherwise bisect the largest
unsampled gap inside the bracket or extend a unanimously signed grid
within the preparation range. Stop at the requested width, exhausted
budget or insufficient evidence. Report `target_reached` separately.

Optional `nph_branches` supplies independent NPH summaries, with
`preparation_id`, two `blocks_K` and `blocks_solid` values, three
`tail_P_GPa` components, `span_meV_atom`, `frames`, `resolved` and
`first_loss_ps` (null for no loss). `screen_plateaus` requires three
independent preparations, persistent interfaces, acceptable pressure and
enthalpy span (`nph_span_mev_atom`), and both within-branch drift and
between-branch spread within `target_width_k`. A rejected plateau remains
null. Compare the accepted mean against the velocity bracket only at the
same pressure and potential. This check consumes existing NPH summaries.
`examples/research/checks.py OUTPUT` exercises synthetic velocities and an
archived Al rejection.

### Shared-frame validation

The Al and Cu replay (local archive `benchmark/p1_20261213/README.md`) checks
local order, energies, interface loss and rejection of correlated NPH
branches. Positive outward motion denotes solid growth. A change in
solid fraction alone cannot certify steady motion. The adaptive example
uses an analytical zero crossing, separate from the material runs.

## Reproducible preparation retries

Set `preparation_retries = 1` to allow one extra attempt per failed slab.
The default zero preserves the initial random stream. Only a phase
preparation failure triggers another child seed. An unsuccessful production
trajectory remains rejected. Inspect `preparation_failures`,
`accepted_replicas` and `rejected_replicas` in `coexistence.json`.
Several failed attempts can belong to one rejected replica.

For a sign-resolved bracket, `bracket_width_k` is $T_h-T_c$ and the linear
root is $T_c+(T_h-T_c)v_c/(v_c-v_h)$ for solid growth $v_c>0$ and melting
$v_h<0$. Compare the bootstrap interval with the bracket and check the
independent NPH preparations. Unresolved data cannot supply a melting
temperature to a convergence scan.
