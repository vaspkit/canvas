# Periodic hopping networks and diffusion

Copy [the 2D Li network](../../examples/diffusion_Li_2D/) to a writable
directory. Keep POSCAR next to the input deck and run

```sh
canvas --run task.json --validate-only
canvas --run task.json
```

Use `canvas task.in` or `python run.py` in separate copies for the equivalent
requests. `canvas --template diffusion` prints a JSON template.
`run_diffusion(host, params)` returns the data written to
`<output_prefix>_network.json`. Inspect `events`, `transport` and the
receipt's sampling status before interpreting the numbers.

## Choose a model

1. Without `hops`, generate paths from lattice, interstitial, tetrahedral,
   octahedral or explicit fractional sites. Check periodic axes, the atom
   selection and `search_radius` in Å. Use `reduce_paths` and `symmetry_prec`
   for geometric orbits. Geometric proximity does not supply a rate.
2. For directional migration barriers, use `run_orbits` or the endpoint and
   NEB helpers in [migration.py](migration.py). Inspect path convergence,
   the interior maximum, both endpoint energies and image continuity.
3. For a kinetic model give each reversible hop once as
   `[i, j, a, b, c, forward_eV, reverse_eV, prefactor_Hz]`. Site IDs are
   one-based. The integer shift applies to the destination cell. A reverse
   edge is generated automatically. The difference between forward and
   reverse barriers must sum to zero around every cycle. Correct disconnected
   sites, duplicate edges and shifts across nonperiodic axes before running.
4. Set distinct initial sites in `occupied`, positive `temperature_k`,
   `random_seed` and `kmc_steps`. The continuous-time walk selects among
   allowed events at rates ν exp(−E/kBT) and respects exclusion. A zero
   step count leaves the catalogue. Resume with the matching checkpoint and
   random state. Each event records time in s, particle, site and Cartesian
   displacement in Å.

## Check the estimate

Specify at least three increasing positive `lags_s` inside the sampled
duration. The time-averaged displacement tensor slope divided by two gives
each diffusion tensor, with 1 Å² = 1e-20 m². The tracer estimate averages
single-particle moments. The collective estimate uses the summed displacement
and normalizes by particle count. Inspect off-diagonal terms and project onto
the physical axes for anisotropic systems.

For the one-site example, independent jumps in both directions at rate
1e12 s⁻¹ give Dxx = 4e-8 and Dyy = 9e-8 m²/s from D = k a². A single 500-event
walk fluctuates. `window_fit_only` reports the fitted tensor and lag window,
without establishing a long-time diffusive regime. Compare several windows
and use `run_replicas` with independent seeds. Prefixes from one trajectory
are correlated. Check phase stability before using `arrhenius` to fit
ln(y T^power) against 1/(kBT) over at least three distinct temperatures.

With `charge_e`, the bulk conductivity is Nq²D/(V kBT) in S/m. A periodic
plane uses the projected tensor and physical area for sheet conductance
in S. Only supply `effective_thickness_angstrom` when a physical layer
thickness is justified. Vacuum spacing is not a material thickness.

Enable `auto_plot` for the MSD plot. [plotter.py](plotter.py) also provides
network, tensor and Arrhenius figures. For molecular dynamics trajectories
see [MD](../md/README.md).

## Distinguishing local cycles from transport

Each geometric component in `components` contains its one-based sites,
degrees, winding rank, orthonormal Cartesian basis and transport projector.
A spanning tree assigns integer offsets $u_i$. Closing edge $i \to j$
with image $n$ contributes $(u_i+n-u_j)H$ in Å, with lattice rows $H$.
The rank of the integer translations gives the number of independent
long-range directions. Rank zero permits local reversible motion. Compare
projectors across basis changes because signs and basis order are arbitrary.
A connected activated network also keeps its legacy `component` key.
Geometric winding alone gives no diffusion rate.

## Independent dilute-limit check and channel decomposition

Set `master_equation=true` for a connected, reversible single-tracer network.
For rates $k_{ij}$, displacement $d_{ij}$ in Å and generator $Q$, the
periodic corrector solves $Q u_i=-\sum_j k_{ij}d_{ij}$ with stationary
mean zero. The output `master_equation.tensor_m2_s` is half the equilibrium
rate-weighted second moment of $d_{ij}+u_j-u_i$ converted to SI. Self hops
with a nonzero image shift still transport particles. This calculation
excludes finite-concentration blocking.

For KMC event rows call `decompose_channels(events, count, lags_s, channels)`
from `canvas.diffusion`. Supply one label per event, e.g. a hop class or
an independently identified return. The two leading tensor indices are
ordered channel pairs. Sum both axes to recover the original tracer or
collective tensor. Their difference contains the inter-ion terms. A
negative cross contribution is physical and must stay in the sum.

## Region-specific directional comparison

`canvas.diffusion.transport.directional_transport` projects the Cartesian
tracer and collective tensors returned by `transport` onto each supplied
direction. Give each independently analyzed region its own mobile count
and physical volume in Å³. The Einstein conductivity uses the collective
projection with this density and charge in elementary units. The
Nernst–Einstein comparison uses the tracer projection. The anisotropy
is the largest divided by the smallest sampled projection when all are
positive. Use identical directions across runs. Record strain, pressure,
isotope mass, prefactor and event source for each table. Recompute rates
for changed conditions. A mass label alone leaves the supplied rates intact.

## Resolving periodic channel images

Use **canvas.diffusion.transport.kmc_channels** to match each accepted
jump to a reversible edge by its one-based endpoints and signed Cartesian
increment in Å. Keep the full event history including occupied particles
and use lag times in seconds. Parallel paths with identical increments
require an unambiguous label. The function rejects ambiguous matches.
Sum all channel pairs, including cross terms, to recover the original
tracer and collective tensors. See [the signed-image and exclusion
example](../tests/test_kinetic_integrations.py).

## Migration path resources

Use `run_paths(..., workers=2)` or `run_orbits(..., workers=2)` for two
independent CPU paths. Each worker owns its potential and a path writes
only in its numbered directory. The coordinator writes `paths.json` in
input order and returns barrier-ranked rows. For a single path, leave
`workers=1` and choose `num_workers=2` in the NEB parameter dictionary
to evaluate images and finite-difference probes. Do not combine path
workers with image or Hessian workers. Use a guarded Python script for
multiprocessing.
