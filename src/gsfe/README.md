# GSFE numerical and physical contracts

Public constructors, method signatures, result fields, and existing INPUT keys
are retained. The fixes change incorrect numerical behavior, not the public
interface. GSFE line markers and rendering sizes remain native to its plotter.

## Sliding polarization

From [bilayer h-BN](../../examples/gsfe_BN_polar/README.md) or
[bilayer MoS₂](../../examples/gsfe_MoS2_polar/README.md), run `canvas task.in`.
For JSON set `system.lattice_dim` to `2D`, `potential.potential_type` to
`mace_field` and `gsfe.calc_polarization` to `true`. The option defaults to
`false`. Use a two-dimensional grid with an open normal. The grid origin
is the first sampled stacking after optional AA alignment. For a known
input registry set `calibrate_aa = false`.

For each grid node use the very same rigid or constrained final geometry
for energy and electric response. On resume the original sampled positions
and energies are recovered and the field derivatives are reevaluated. The
two enthalpy evaluations must agree to 1e-9 eV. With area $A$ in Å²,
electric enthalpy in eV and field in V/Å, the surface is

$$
\gamma(\mathbf u)=16021.76634\,
\frac{\mathcal F(\mathbf u)-\min_{\rm grid}\mathcal F}{A},
\qquad
\mathbf P_{2D}(\mathbf u)=-\frac{1602.176634}{A}
\frac{\partial\mathcal F}{\partial\boldsymbol{\mathcal E}}(\mathbf u).
$$

The units are mJ/m² and pC/m. The normal is positive along the selected
Cartesian axis. Each vector uses global x, y, z order. The denominator
is one full periodic area, regardless of the number of layers. Field
derivatives are taken at fixed atomic positions. At nonzero field the
energy surface describes electric enthalpy.

The Python result exposes `polarization_pc_m` with shape (Nx Ny, 3).
`<prefix>_gsfe_polarization.json` stores raw sampled `energy_ev`,
`gamma_mj_m2`, `polarization_pc_m`, and `delta_p_pc_m` relative to the
first node for the polarization difference. Fractional and Cartesian
shifts follow the two slip axes. The second grid index varies fastest.
The energy minima and the polarization reference can differ.

The energy and each signed Cartesian component use separate figures.
In `<prefix>_gsfe_p_vector.pdf`, arrows are measured in-plane samples
on one common scale. Color shows the signed normal component. Periodic
Fourier interpolation is for display. Arrows are never inferred from
the energy gradient. Use `PLOT.in` to control automatic plots, resolution
and color map. Verify convergence with respect to the sampling mesh,
spacing, permitted relaxation and the field model before interpreting a
specific material. See the five-route benchmark (local archive `benchmark/ferroelectricity/README.md`).

## Geometry and constraints

![Stacking fault energies — Use the first sample for progress and the minimum sampled energy for the final fault surface.](figures/gsfe.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: A slip sample enters the cache only after the relevant static or constrained checks pass.
    A["Check normal, in-plane periodicity and layer assignments"] --> B["Generate a path or a slip grid"]
    B --> C["Shift the mobile layer to the next registry"]
    C --> D{"Relaxation mode"}
    D -->|rigid| E["Evaluate the translated structure"]
    D -->|relax_z| F["Relax allowed normal coordinates"]
    D -->|full_internal| G["Relax internal coordinates at fixed lateral centroids"]
    F --> H{"Converged within projected force tolerance?"}
    G --> H
    H -->|No| X["Stop before caching this sample"]
    H -->|Yes| I{"Finite response and constraints satisfied?"}
    E --> I
    I -->|No| X
    I -->|Yes| J["Store the sample and report energy relative to the first"]
    J --> K{"More registries?"}
    K -->|Yes| C
    K -->|No| L["Reference stored fault energies to the sampled minimum"]
```

</details>

The interface normal and the normal cell vector must align with `normal_axis`.
The two in-plane lattice vectors may be oblique. Both slip directions must be
periodic. Rotate unsupported geometries explicitly before calling the engine;
the engine does not rotate or reshape the user's cell silently.

Layer selection must produce nonempty, disjoint, valid atom groups. Unassigned
atoms stay frozen. Periodic normal coordinates are unwrapped at the largest
empty interval for layer detection and separation measurements. This assumes a
slab with an identifiable vacuum gap. In bulk or ambiguous periodic geometries,
verify the partition and the physical interface being measured.

`relax_z` honors the input selective mask, holds in-plane coordinates fixed, and
anchors the lowest substrate atom along the normal. `full_internal` additionally
permits mobile-layer internal motion at **fixed in-plane layer centroids**.
Collective centroid constraints are eliminated analytically from the optimizer
coordinates; fixing one arbitrary mobile atom is not used as a registry proxy.
Selectors are resolved on the input reference structure rather than changing
atom identity as the slab slides. Empty explicit selections are rejected.

Every relaxed sample must pass the maximum **projected atomic force norm**
criterion. Failed optimization, nonfinite energy/forces, missing forces, or a
changed fixed coordinate/cell raise before the sample is cached. A stalled
optimizer is not accepted merely because its energy-change criterion stopped.
`max_iters` and `force_tol` retain their existing meanings; increase the former
when a genuine relaxation requires more iterations.

Automatic AA-like alignment uses species-preserving atom matching under a
translation. It is not inferred from circular means of a uniform supercell.
When motifs are inequivalent or cannot be aligned unambiguously by that model,
calibration is skipped with a warning and the structure is preserved. A
registry match alone does not certify a crystallographic polytype label.

## References, interpolation, and units

The running table uses `(E - E_first) / area`, allowing negative gamma values.
Stored result gamma values use `(E - E_lowest_sampled) / area`. Reports state
both reference conventions. Original total energies are never clipped.

Fourier interpolation, display, and differentiation keep a consistent energy
reference and do not clip negative interpolation values. Overshoot below a
sampled minimum is possible; it is not evidence of a newly evaluated ground
state. The exported minimum structure is the lowest **sampled** configuration.
Interpolation spacing controls resolution of an existing representation, not
Nyquist convergence or information in the original samples.

Lattice vectors are rows: `r = u @ lattice`. Thus row gradients transform as
`gradient_cartesian = gradient_fractional @ inverse(lattice).T`.
`1 mJ/(m^2 Angstrom) = 0.01 GPa`. The grid stress fallback uses the same periodic
FFT derivative and metric transformation as the engine. A one-dimensional path
uses cumulative Cartesian arc length and provides only the measured tangential
component, not an unmeasured full two-dimensional gradient. Its exported last
column is the **signed** tangential restoring stress.

Normalization uses one slip-plane area. A periodic cell can contain multiple
interacting faults; users must account for interface count and interactions.
No unverified factor of two is inserted automatically.

## Minimum-energy paths and terminology

![Slip paths — Slip surface, Initial path, Relaxed string, Slip barrier](figures/gsfe_2.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: On a two-dimensional fault surface the string solver refines a graph path between distinct endpoints.
    A["Interpolate the sampled two-dimensional surface"] --> B{"Endpoint choice"}
    B -->|Explicit| C["Use the supplied endpoints"]
    B -->|Fundamental path| D["Find minima and allowed periodic images"]
    D --> E{"Distinct destination found?"}
    E -->|No| X["Report the path as unavailable"]
    E -->|Yes| F["Choose the closest distinct minimum"]
    C --> G["Initialize the path by Dijkstra search in the lattice metric"]
    F --> G
    G --> H["Relax the string and check perpendicular gradients"]
    H --> I{"Nondegenerate and converged?"}
    I -->|No| X
    I -->|Yes| J["Return fractional coordinates, Cartesian path and energies"]
```

</details>

Periodic interpolation wraps throughout the torus and has analytic derivatives.
Nonperiodic interpolation stays inside its declared domain. Dijkstra initialization
uses Cartesian edge lengths, exact endpoints, and effective `fine_factor` and
`barrier_penalty` controls. A local string solve checks perpendicular gradients;
it does not infer convergence from a fixed iteration count. Degenerate or
unconverged paths are rejected. In plots, a failed MEP is explicitly labelled
unavailable and its data file contains status text without a fake numeric path.
Previously written MEP data are not silently left in place as if current.

Fundamental paths connect resolved minima, including periodic minimum images.
An arbitrary `(1/3, 2/3)` endpoint is not substituted when a basin is missing.
A local, converged string is not a certificate of the globally lowest saddle;
compare endpoints, alternative paths, node counts, and sampling convergence.

For backward compatibility, `gamma_usf` remains the property name for the maximum
represented gamma and `max_static_friction` remains a stored field. Reports
identify these quantities as an energy-surface maximum and a sampled local
stress-norm maximum. They are not universally a USF saddle or a direction-free
static-friction/depinning threshold.

## Checkpoints and verification

A checkpoint binds the calibrated geometry, species, PBC, selective mask, groups,
calculation parameters, and potential identity. File-based model contents are
hashed. Opaque custom potentials must expose JSON-compatible `checkpoint_identity`
metadata (or a callable returning it) before their caches can be resumed.
Fresh calculations remain available when external state cannot be verified.
Cached arrays also have an integrity digest and must contain complete entries.

Old checkpoints without these identity fields are intentionally rejected. Start
a fresh calculation with `resume_calc=False`; changing only the sampled point
count is not enough to establish that a cache belongs to the current task.

Run the lightweight analytic regressions from the source directory:

```sh
python -m unittest discover -s tests -p 'test_gsfe_reliability.py'
```

The benchmark in `gsfe/test.py` now calls the production solver; it no longer
validates a separate copied implementation. Analytic and plotting regressions
are not a substitute for potential validation, force/displacement convergence,
slab/vacuum convergence, or physical stability checks in a research calculation.

### Automatic figures

Passing `auto_plot=False` to the engine suppresses its automatic figures
and keeps numerical exports. The convergence driver uses this setting
for individual trials. The default still generates figures. Explicit
plotting remains available.

The grid, trajectory and report belong to the engine. The 2D string-path
search and its `*_mep.dat` file belong to the plotter. To request that
additional calculation, keep automatic plotting enabled or call
`result.plot(filename="surface.pdf")` explicitly. Use a fresh output
prefix. A file from an earlier plot cannot certify a later unplotted run.

## Reviewing saved evidence

Import `diagnostic` from `canvas.io.result_diagnostics`. Additional
evidence belongs in the offline field mapping. It adds no input keywords.

Use `diagnostic("gsfe", vars(result))`. The review retains signed
$\gamma=(E-E_0)/A$ in mJ/m², checks the area against the Cartesian slip
basis and reconstructs restoring stress in GPa. Supply the original
`stress_method` when reviewing nondefault gradients. Compare repeated
translations and known equivalent index pairs separately. For interpolation,
pass `heldout_fractional`, `heldout_prediction`, `heldout_gamma` and a
`gamma_limit_mj_m2`. Periodic copies of training nodes are rejected.

### Loaded paths and grid checks

Use `canvas.gsfe.sliding.translation_orbits(structure, mobile, grid, environment_invariant=True)`
only when translating the mobile subset preserves the full environment.
Otherwise pass False for the unreduced grid. The check preserves species
and selective masks. `audit_saddle(solver, fractional, direct_gamma,
tolerance_mj_m2=...)` compares the interpolated path maximum, neighboring
points and both endpoints against a callback in mJ/m².

For an unwrapped fractional path use `path_resistance(path, gamma_mj_m2,
lattice, normal_pressure_gpa=...)` with the in-plane lattice in Å and
potential per area already evaluated under that normal load. The pressure
is a record of the load. Forward and reverse values are positive ideal
static resistances in GPa. Optional signed tangential stresses are compared
to the restoring stress. Refine the path before interpreting the maximum.

## Independent slip samples

Choose `num_workers = 2` in `[execution]` for independent CPU slip points.
Rigid sliding can also use `inference_batch = 2` with a batch calculator.
For `relax_z` and `full_internal` leave the batch size at one. Keep
polarization tracking serial. The coordinator preserves shift order,
sample IDs and the common energy reference. Negative console values remain
signed relative to the first sample. Stored surface energies retain the
minimum sampled energy as their reference.
