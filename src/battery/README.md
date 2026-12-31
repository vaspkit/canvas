# Battery insertion and transport

Run `canvas --run task.in` from [examples/battery](../../examples/battery/).
The example needs only the installed package. Inspect `sample_battery.json`
and `sample_voltage.pdf`. Expect 2 V mean voltage on constructed inputs.

```python
import json
from pathlib import Path

from canvas.battery import run_battery

params = json.loads(Path("task.json").read_text())["battery"]
result = run_battery(params)
print(result["average_voltage_v"], result["capacity_mah_g"])
```

![Insertion voltages and capacity — Insertion states, Lower envelope, Energy slopes, Voltage plateaus, Mass basis, Capacity](figures/battery.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: Insertion energies on one host basis define stable loadings, plateau voltages and capacity.
    A["Supply the empty host, loaded states and metal reference"] --> B["Keep the lowest energy at each loading"]
    B --> C["Construct the lower convex envelope"]
    C --> D["Reference each segment slope to the metal"]
    D --> E["Calculate plateau voltages and the endpoint average"]
    C --> F["Fix the empty or fully loaded mass basis"]
    F --> G["Compute capacity at each stable loading"]
    E --> H["Return the insertion profile and optional voltage plot"]
    G --> H
```

</details>

## Insertion

Use `working_ion` Li or Na. Supply `insertion_states` with the number x of
ions, total `energy_ev` and optionally `volume_a3` per **same host unit**.
Include x = 0. Use a consistent energy convention and a separately
calculated bulk metal `metal_energy_ev` per atom. Do not mix cell sizes
without normalizing all extensive inputs. Provide all volumes or none.

For successive vertices a,b of the lower envelope, set
Δx = x_b − x_a, ΔE = E_b − E_a, and u = ΔE/Δx − μ_metal (eV per ion).
The voltage vs the metal is −u/z V with z = `electrons_per_ion` (1 by
default). The endpoint secant gives the overall average. Collinear
intermediates share a plateau. Negative voltage is retained and warns of
competition with metal deposition. The model includes no temperature,
electrolyte, kinetics or competing non-insertion phases.

Cumulative capacity is x z F/(3.6 M) mAh/g. F is the Faraday constant.
Set `host_mass_g_mol` for the empty host. With `mass_basis = loaded`, M adds
the mass of all ions at maximum supplied loading. With `host`, M is the
empty host mass. This denominator stays fixed throughout the curve.
Expansion is 100(V_b/V_empty − 1) percent.

## Transport

![Tracer conductivity — Fit log diffusivity and log conductivity times temperature against inverse temperature for complete series.](figures/battery_2.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: Tracer diffusion and number density give a conductivity for each temperature before any temperature fit.
    A["Sort transport points by temperature"] --> B["Convert diffusivity and carrier density to SI units"]
    B --> C["Evaluate Nernst–Einstein conductivity in S/m"]
    C --> D{"Collective conductivity supplied at this point?"}
    D -->|Yes| E["Calculate the tracer to collective conductivity ratio"]
    D -->|No| F["Retain the tracer estimate"]
    E --> G{"At least three distinct temperatures?"}
    F --> G
    G -->|No| H["Return individual temperature points"]
    G -->|Yes| I["Fit log D and log of conductivity times T against inverse T"]
    I --> J["Report activation energies for complete series"]
```

</details>

Supply `transport_points` alone or together with insertion states.
Use a single mobile species and stationary background, with the same
charge number z as above. Under a different effective charge convention
use a separate MD analysis. Each row requires `temperature_k`,
`diffusion_cm2_s` and carrier number density `density_a3_inv`. Optional
`sigma_charge_s_m` is the independently measured collective conductivity.
Use the same composition, volume convention and diffusive regime.
Convert D to m²/s and n to m⁻³ before computing σ_NE = n(ze)²D/(k_B T)
in S/m. The reported Haven ratio is σ_NE/σ_charge. Three or more distinct
temperatures enable ordinary least-squares fits of ln D and ln(σT)
against 1/T, with E_a = −k_B times the slope. Supply collective data
at every temperature to obtain its activation energy. Fit errors exclude
trajectory sampling uncertainty. Inspect residuals and phase changes.

The public functions `insertion_profile(params)` and `transport_series(params)`
return the separate calculations without writing files. Use
`run_battery(params)` for combined outputs. The default output stem is
`canvas`. Disable plotting with `auto_plot = false` under `[plot]`.

### Competitor comparison

`canvas.battery.competition.insertion_orbits` enumerates occupied subsets
under supplied site permutations. `competing_profile(params, host, phases,
missing_phases=[])` uses a common host composition, metallic reference,
and explicit phase table including the insertion states. It separates
the insertion-only curve from equilibrium averages between the supplied
stable insertion vertices. Extra intermediate transitions require a finer
grid. A list of missing competitors suppresses equilibrium voltages.
`chemical_expansion(params, stress_boundary="relaxed")` gives relative
volume changes and secant coefficients per inserted atom per common host.


## Coupled analyses

Use the registered analysis tools or import these functions from
`canvas.battery.coupled`. Both operate on one fixed parent formula and a
consistent set of energies in eV.

* `insertion_campaign` takes the parent composition, metal reference, site
  permutations and competing phases including pure elements. Supply a
  `relaxed` record for each representative, including the empty tuple.
  Each record requires `indices`, `energy_ev` and `converged=true`.
  Python callers can instead supply `relax(indices)` to perform the
  optimization. Omit `insertion_states` from `params`. Provide tracer
  points as `transport=[{"x": 1, "points": [...]}]` with a distinct
  loading per group. The equilibrium voltages are interval averages
  between stable insertion vertices. Missing phases suppress them.
* `degradation_series` takes ordered loadings `x`, each with its measured
  6 by 6 stiffness in GPa and 2 by 2 in-plane lattice in angstroms.
  Use a single hydrostatic pressure and one electrolyte formula per
  electrode parent. Include the pressure contribution in the energy
  references when appropriate. The reaction energy compares the combined
  equilibrium with the separated, lever-rule electrode and electrolyte.
  Missing competitors suppress the reaction energy. The aligned sheet
  model assumes equal uncoupled in-plane moduli and converts the
  incremental stiffness to N/m using the supplied thickness in nm.
  Mechanically unstable states have no coherent interface estimate.
  The mismatch cost excludes adhesion and does not predict lifetime.
