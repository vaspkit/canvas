# Reversible microkinetics

The [single-site adsorption example](../../examples/microkinetics/) solves
surface coverages with explicit vacancies. Call `canvas.microkinetics.integrate`
for in-memory data or `run_microkinetics(params)` for the offline schema.
Each reaction row consumes sites at negative integer entries and produces
sites at positive entries. Rows must sum to zero. Include all species,
even the empty site. Rates in inverse seconds incorporate fixed reservoir
activities and correspond to the stated temperature and standard state.

For mass action each direction multiplies its coefficient by the product
of reactant fractions raised to their stoichiometric powers. The BDF
integrator checks nonnegativity and total site coverage. Inspect both
directions and the signed fluxes at supplied observation times. Row i
of `final_flux_log_sensitivities_s` measures the derivative of each final
net flux when both rates of step i are multiplied by the same factor.
The derivative uses the natural logarithm of that factor. It describes
the chosen finite time. Establish stationarity before interpreting
steady-state control. This model excludes multiple site families,
lateral interactions and reservoir depletion.

Use `auto_plot = false` to save only the numerical report. With plotting
enabled, `export_plot_data = true` in the shared plot settings also saves
the plot manifests and numerical sidecars for later replay. To render a
saved result from Python call `canvas.microkinetics.plotter.plot_microkinetics` with
the decoded JSON data and a fresh output prefix.

## Interpreting the archived energy and rate table

The JSON archive retains **stoich**, paired **rates_s**, **valid_k** and
reservoir identity. For each row **effective_delta_g_ev** equals
$-k_B T[\ln(k_+)-\ln(k_-)]$ in eV at the stated activities. This quantity
includes reservoir bias. Changing the standard state requires corresponding
rate corrections. Compare the analytical report (external reference `src/tests/test_kinetic_outputs.py`)
against the exact reversible two-state relaxation before fitting rates.
