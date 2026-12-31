# Phonon unfolding input contracts

`StrictForceConstants` has one structural meaning: `primitive` is the dynamical
basis, `supercell` is its finite-displacement sampling cell, and
`r_lattice_shifts` contains Bravais translations in Angstrom. Do not overwrite
these fields to introduce an ideal host reference.

The `[UNFOLDING]` task keeps `displacement_symmetry=False` by default.
Select it explicitly for a compatible defect calculator. A direct
`PhononEngine` calculation uses the [harmonic defaults](../phonon/README.md).

## Free sheets and imposed strain

For [free graphene](../../examples/unfolding_graphene/README.md), set 2D
periodicity, `auto_relax = true` and `relax_mode = full` to optimize the
periodic axes and ions before replicating the host. Check the in-plane
stress and vacuum length. Use `asr_type = stress_free` only for an
unloaded equilibrium reference. An unconverged pre-relaxation aborts
this mode. Convergence of ionic forces alone cannot certify zero stress.
For prescribed strain, keep the cell fixed with `relax_mode = positions`
or disable pre-relaxation, and retain `asr_type = simple`.

## Pristine crystal

Existing compact host IFC input remains supported:

```python
engine = PhononUnfoldingEngine(fc_data=host_fc, params=unfold_params)
result = engine.run(path_definition=host_path)
```

Replacing elements at otherwise ideal sites while retaining host IFCs invokes a
**mass-only model**: actual site masses change, while host force constants stay
fixed. A warning identifies this approximation. This is not a calculation of
chemical changes to the force constants or of relaxation around a dopant.

## Periodic defect, vacancy or relaxed motif

Compute IFCs with the actual defect motif as the phonon primitive and a larger
sampling cell built from that motif. Keep the resulting IFC object intact, and
supply the ideal host separately:

```python
from canvas.phonon.engine import PhononEngine
from canvas.unfolding.engine import PhononUnfoldingEngine

# host_primitive: ideal host cell
# defect_motif: actual relaxed structure, including dopants/vacancies
# sampling_matrix: expansion of the DEFECT motif for converged IFC extraction
fc_defect = PhononEngine(
    struct=defect_motif,
    potential=potential,
    params={
        "supercell_matrix": sampling_matrix,
        "finite_disp": 0.01,
        "auto_relax": False,
    },
).extract_ifc()
fc_defect.symmetrize()

engine = PhononUnfoldingEngine(
    fc_data=fc_defect,
    reference_primitive=host_primitive,
    params=unfold_params,
)
result = engine.run(path_definition=host_path)
```

The defect lattice must be an integer expansion of the ideal host lattice;
only internal positions may change. The host-to-defect matrix is inferred
independently of the defect-to-sampling matrix stored in the IFC object.
The actual defect motif determines the matrix dimension, atom-selection
indices and masses. The ideal host determines the path and normalization cell.
The sampling size must be converged for the retained interaction range.

A legacy `(N_defect, 3, N_defect, 3)` Gamma Hessian with its host reference
substituted into `fc.primitive` is accepted **only at K=0**. It does not determine
the individual intercell IFC images needed at finite K. Such data now raises an
explicit error at finite K rather than producing an artificial dispersion.
An intact defect IFC with a 1x1x1 sampling cell has the same restriction.

## Unfolded DOS

Use `dos_method = tetrahedron` for the [graphene example](../../examples/unfolding_graphene/README.md).
The [shared frequency bins](../phonon/README.md) integrate the supercell
spectrum and divide by the host multiplicity once. A 3×3×1 motif with a
12×12×1 host mesh uses 4×4×1 supercell points. For compatibility, unfolding
selects corrected projections with `tetrahedron` or `blochl`, and linear
projections with `ltm`. Only the latter guarantees nonnegative individual
channels for nonnegative vertex weights. Gaussian DOS remains optional.
The kDOS path broadening and Bloch weights are independent of this choice.

## CPU workers

With `[execution] num_workers` above one, the parent dispatches unique
folded K points and independent DOS representatives. It restores path
order before band connections and projections, checks symmetry before
reusing a representative, and retains the full DOS grid. A mass-disorder
solver stays sequential while its dense-solver fallback can still change
the gauge. No worker infers continuous dispersion from a Γ-only Hessian.

## Projection conventions and verification

- Lattices are row vectors: `A_defect = M @ A_host` and
  `q_defect_frac = q_host_frac @ M.T`.
- The solver returns the internal gauge
  `e_internal(i) = exp(-i K.R_i) * e_cell(i)`.
  `R_i` is the ideal host-cell translation matched to atom `i`, with the same
  supercell representative as its actual coordinate.
- Host Fourier coefficients are summed over all ideal sites, including vacant
  output sites. Missing input sites have zero amplitude. Physical weights are
  retained without a display cutoff, so `sum_G W_G(mode) = 1`.
- Each interstitial is assigned a separate localized auxiliary orbit with
  uniform weight over reciprocal cosets. This is an explicit auxiliary-basis
  convention, not a continuous plane-wave model of the interstitial.
- Partial EBS channels use the positive fat-band convention
  `W_channel = W_total * sum_selected_atoms |e_i|^2`. This assigns interference
  through mode participation rather than coherent species amplitudes. Complete,
  disjoint atom groups sum to the total weight. DOS channels remain ordinary
  actual-atom mode participation.
- At a fixed reciprocal coset, the trace is `3*N_actual/abs(det(M))`, which
  accounts for vacancies and interstitials. It is not always `3*N_host`.
- At exactly the folded zone center, the three rigid translations are solved at
  zero frequency if the acoustic sum rule is active and their residual is
  consistent with roundoff. The other folded modes keep their signed
  frequencies and are projected using the same weights as at any other point.
- Runtime verification checks eigenpairs, orthonormality, weight bounds, the
  fixed-coset trace, per-mode reciprocal completeness, and channel partition.
  Failures raise exceptions. These are consistency checks; they do not certify
  the physical convergence of IFCs.

Independent regression tests are in `src/tests/test_unfolding.py`: analytic
periodic spring chains, non-diagonal cells, vacancy and mass-disorder models,
periodic defect IFCs, DOS/PDOS integration, negative cases, and the user's Si
checkpoint when available. Run from `src` with the scientific Python runtime:

```sh
python -B tests/test_unfolding.py -v
```

## Localization-resolved unfolding

Copy [the Ar example](../../examples/phonon_modes/unfold/) to a fresh
directory and run `canvas --run task.in`. Set `unfold_localization = true`
in `[unfolding]` or the JSON task object. The equivalent direct flag is
`--unfolding.unfold-localization true`. Python accepts the same parameter
through `run_unfolding` or `PhononUnfoldingEngine`. For MCP submit the JSON
job as described in the [example guide](../../examples/phonon_modes/).
The default is false. The calculation reuses the solved eigenvectors.

![Phonon unfolding — Fold to unique supercell wave vectors, project Bloch weights and optionally align localization weights.](figures/unfolding.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Fold q to K] --> B[Supercell modes at unique K]
    B -.-> C[Optional participation on occupied sites]
    B --> D[Host Bloch projection]
    D --> G[Weighted spectrum with optional band sorting]
    C -.-> E[Use the same branch order]
    G -.-> E
    E --> F[PR and IPR weighted spectra]
```

</details>

For normalized mass-weighted eigenvectors use $p_a=\sum_\alpha|e_{a\alpha}|^2$,
averaging $p_a$ over degenerate modes within $10^{-5}$ THz first.
Then $\mathrm{IPR}=\sum_a p_a^2$ and $\mathrm{PR}=1/(N\,\mathrm{IPR})$,
where $N$ counts actual dynamical sites. Vacant sites count only in the
virtual host projection. For $X=\mathrm{PR}$ or $\mathrm{IPR}$ compute

$$
A_X(q,\nu)=\sum_j W_j(q) X_j(K)
\frac{\exp[-(\nu-\nu_j(K))^2/(2\sigma^2)]}{\sqrt{2\pi}\sigma}.
$$

Here σ is `smear_width` in THz. These intensity maps in THz⁻¹ are weighted
sums, not conditional averages. They use the same grid and signed frequencies
as the primary spectrum. The original Bloch weights remain unchanged.

`*_phonon_localization.npz` stores `q_frac`, `frequencies`, `weights`,
`pr`, `ipr`, `grid`, `pr_map` and `ipr_map`. Ratios use [q, band] order
and maps use [frequency, q]. The result exposes the last two maps and
both ratios as attributes. The PDF encodes PR by color and Bloch weight
by marker area. See the analytical and FFT checks (local archive `benchmark/phase5a_20261213/README.md`).

## Reviewing saved evidence

Import `diagnostic` from `canvas.io.result_diagnostics`. Additional
evidence belongs in the offline field mapping. It adds no input keywords.

Use `diagnostic("unfolding", vars(result))`. For multiplicity $M$ and
$N$ actual atoms the trace is $3N/M$, including vacancies. Compare the sum
over each complete degenerate group (`mode_groups`, `reference_weights`).
`weights_by_g` must cover every reciprocal coset at a common supercell
wavevector. Only assert `channels_partition_atoms` for disjoint exhaustive
groups. Supply recorded eigenpair residuals and limits separately. Gamma-only
force constants support commensurate points. They cannot certify a continuous
path or Brillouin-zone DOS.

## Disorder averages

Use **configuration_spectrum(results, frequency_grid_thz, sigma_thz)**
on at least two independently sampled results at matching q points.
Match the host, origin and q convention before comparison. A Γ-only
Hessian supports commensurate q only. Each trace is checked against three
times the actual atom count per host cell, including vacancies.

The routine broadens the original signed lines on one ascending THz grid.
Choose a mesh finer than the Gaussian sigma and cover the tails. The mean
and sample variance are indexed by frequency then q. The positive-weight
support records the unbroadened frequency interval per configuration and
q. The standard deviation of the weighted centroid measures configuration
variability. It includes shifts between configurations and has no inferred
dynamical lifetime. The following graphene tests (external reference `src/tests/test_unfolding_ensemble.py`)
use synthetic modes with exact projector traces.

## IFC2 extraction

The unfolding section accepts the phonon `derivative_method` values
`finite_difference` (default), `autodiff` and `auto`. They apply to IFC
extraction on the actual structure. Keep the host mapping separate from
the larger sampling cell required for finite-K dispersion. Leave symmetry
off for an unrestricted defect calculation.

## CPU spectral accumulation

A [CPU thread budget](../core/README.md#native-openmp-kernels) enables
independent q columns for large double-precision Gaussian maps.
Each column accumulates $P_m \exp[-(f-f_m)^2/(2s^2)]/(s\sqrt{2\pi})$
in mode order, with dimensionless positive weight $P_m$, signed frequency
$f_m$ and width $s$ in THz. An analytic doublet and negative-frequency
line check integrated weight without rescaling the spectrum.
