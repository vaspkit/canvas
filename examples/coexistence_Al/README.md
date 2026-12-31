# MACE–Al solid–liquid coexistence at one atmosphere

Use this example to check whether two planar FCC Al (100) interfaces remain measurable long enough to estimate a melting temperature for the supplied MACE model. The initial structure is a 2 × 2 × 16 conventional FCC crystal containing 256 Al atoms with lattice parameter 4.10 Å. The task prepares its own two-phase slab independently for each temperature and random stream.

## Running the example

From this directory, use the Python entry point, the INI deck, or the JSON deck. All three resolve the same model, structure and physical parameters. The Python entry point reads `task.json`. The default is a scouting run with one independent preparation at each endpoint.

```sh
python run.py --validate-only
canvas task.in --validate-only
canvas --run task.json --validate-only
```

Choose one of the following commands to run the physical scout. The calculation can take hours on a CPU. The three commands write to the same output directory.

```sh
python run.py
canvas task.in
canvas --run task.json
```

All calculation outputs are written under the benchmark tree (local archive `benchmark/coexistence`). After an INI or JSON run, `python run.py --report-only` reads the summary from the output directory configured in `task.json`. For an independent confirmation campaign, give both `output_directory` and `output_prefix` new paths and choose a new master seed.

## Sampling protocol

| Setting | Value | Physical interpretation |
| --- | --- | --- |
| Temperatures | 850 and 1050 K | Initial search endpoints. The sign of the measured velocity determines where to look next. |
| Temperature and pressure control | 200 and 800 fs coupling times, 0.000101325 GPa target | Fix the in-plane cell during production and control the normal pressure. The pure-solid equilibration is isotropic. |
| Preparation | 1.0 ps pure solid, 1.4 ps half-box heating at 2800 K, 0.6 ps cooling | CANVAS checks that a solid core and a liquid core exist before release. |
| Production | 2 ps settling, then 5 ps sampled, 4 fs step | Record a trajectory frame every 20 fs. The fixed 1–5 ps production fit spans 201 scheduled frames. |
| Tracking | 3.6 Å neighbour cutoff, 48 normal bins, 0.5 crossing level | Doubling the long axis and the number of bins approximately preserves the spatial smoothing length used in the 128-atom pilot. |
| Admission | Relative temperature tolerance 5%, absolute normal-pressure tolerance 0.1 GPa | Both faces must also pass the full- and half-window velocity check using the larger of 1 m/s and 25% of the magnitude of the full-window slope on that face. |

CANVAS locates the interfaces from a smoothed profile of local crystalline order and subtracts the adjacent solid-lattice displacement separately for each face. The slope-difference intervals include uncertainty from correlated displacement increments. Both faces must establish steady motion within the velocity margin. A resolved change at either face gives `nonstationary`. An incomplete window or an interval overlapping the margin gives `insufficient_data` if neither face establishes a change. The replica summary contains the measured raw slope, `stationarity_reason`, thermodynamic status and `used_for_melting`. The individual `t*.interfaces.json` files contain the intervals.

## From a scout to a melting point

1. Check the lifetime of **both** interfaces across the chosen window, the core order, and the window-averaged normal pressure. If pressure still drifts, increase the settling time. If the remaining solid becomes too thin to track, increase the normal length. If interface-position noise dominates while both cores persist, test a larger lateral cross section at the same normal length.
2. If both scout velocities are measurable, use their signs to place the next endpoints. Two melting responses point towards lower temperatures and two growth responses towards higher temperatures. A rejected or unresolved velocity has no directional vote. Freeze the confirmation temperatures, analysis window, tolerances, number of preparations and seeds before running the confirmation batch.
3. For example, plan four fresh independent preparations per endpoint in a separate run. CANVAS needs at least three accepted at **each** endpoint and opposite, zero-excluding 95% velocity intervals. Repeated analysis of one trajectory, the two faces of a slab and restarts from one prepared state share sampling history. Count each independent preparation once. Report all attempted and rejected replicas.
4. Check the interpolation with an intermediate temperature if the interval is broad. Test an increased cross section and normal length separately, an extended fit window, time-step halving and sensitivity to thermostat settings before interpreting the estimate as a bulk property. A narrow bootstrap interval alone measures sampling uncertainty conditional on this model and cell.

The reference is the **933.473 K** ITS-90 aluminium freezing fixed point at **101 325 Pa**. The Python report prints the model zero-velocity temperature, its bootstrap interval, the signed difference in kelvin and the relative difference only for a resolved bracket at the reference pressure. The fixed point is independent of endpoint selection. [NIST ITS-90](https://www.nist.gov/si-redefinition/kelvin/kelvin-its-90) · [NIST SRM 1744](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication260-124.pdf)

The separately archived short feasibility runs start from a deliberately joined solid and liquid block to measure local cost and tracking. Their sampling history differs from the independent preparation used by this deck. Budget pilot and archived-data replay (local archive `benchmark/coexistence/al-budget-20261212/report.md`)
