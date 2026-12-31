# TDEP effective IFC2

The existing `TDEPEngine` constructor, `run(mode, num_samples, md_steps, stride)`,
`sample_stochastic_configurations`, `fit_force_constants`, and
`compute_mic_displacements` signatures are retained. `run()` still returns
`StrictForceConstants`. New constructor options use its existing `**kwargs`.
The FD baseline follows the [common displacement controls](DISPLACEMENT_SYMMETRY.md).

## Sampling and backwards compatibility

`mode="stochastic"` now samples the reference harmonic covariance in normal
coordinates. The full periodic Hessian is expanded using the native compact-IFC
translation maps. Modes use internal masses in eV fs²/Å², and Cartesian
samples are obtained by undoing mass weighting. The three rigid translations
are removed in mass-weighted coordinates, preserving the center of mass for
mixed species. Classical variances are kBT/ω². Optional Bose variances are
ℏ coth(ℏω/2kBT)/(2ω), including zero-point motion at T=0.

No imaginary eigenvalues are replaced with absolute values or frequency floors.
A nonpositive internal reference mode requires a stable starting IFC or MD
sampling. Classical T=0 returns a copy of the zero-temperature baseline without
claiming a finite-temperature fit. The normal-mode construction is dense and
its memory/time cost grows with supercell size.

The former isotropic Gaussian probe remains explicitly available:

```python
engine = TDEPEngine(primitive, potential, baseline_fc=baseline,
                    stochastic_sampling="legacy")
fc = engine.run(mode="stochastic", num_samples=40)
```

Legacy probes are not canonical, quantum or self-consistent sampling. Default
canonical sampling corrects their thermodynamic meaning; numerical stochastic
results therefore intentionally differ from the former heuristic. Existing
positional arguments and return objects remain compatible.

## Optional controls

| Direct constructor keyword | PhononEngine parameter | Default |
| --- | --- | --- |
| `dt_fs` | `tdep_timestep_fs` (aliases `timestep_fs`, `dt_fs`) | 1.0 |
| `equilibration_steps` | `tdep_equilibration_steps` | None: discard first 30% of recorded frames |
| `random_seed` | `tdep_random_seed` | 42 |
| `max_iterations` | `tdep_max_iterations` | 1 |
| `convergence_tol` | `tdep_convergence_tol` | 0.001 |
| `mixing` | `tdep_mixing` | 0.5 |
| `stochastic_sampling` | `tdep_sampling_method` | canonical |
| `quantum_sampling` | `tdep_quantum_sampling` | False |
| `tdep_symmetrize` or `symmetrize` | `tdep_symmetrize` | False |

One sampling/fit pass is retained by default to preserve the previous force-call
budget. To enable self-consistency:

```python
engine = TDEPEngine(primitive, potential, supercell_matrix=[3, 3, 3],
                    temperature_k=300, baseline_fc=baseline,
                    max_iterations=12, convergence_tol=1e-3, mixing=0.5)
fc = engine.run(mode="stochastic", num_samples=80)
print(engine.diagnostics["converged"])
```

Common random numbers reduce Monte Carlo noise in iteration differences. Each
iteration samples the current IFC model, but the ridge prior remains the
original baseline. Convergence measures the **unmixed** fitted-IFC update;
mixing alone cannot make this residual appear small. An exhausted iteration
budget returns the last fitted IFC with a warning and `converged=False`.
This convergence does not replace sample-count or supercell convergence.

## Fitting, symmetry and diagnostics

The existing force law, F=-Φu, baseline-residual ridge objective and intercept
centering are retained. There are no hidden conversions from forces to
mass-weighted forces. Fits require at least two configurations and nonzero
feature variation. Data rank is measured before adding ridge rows, so a ridge
prior does not conceal underdetermination.

`engine.fit_diagnostics` reports actual force RMSE after constraints, constant
basis-dependent force offsets, data ranks and the constraint-induced IFC change.
These are **training** diagnostics, not independent held-out errors.

`engine.diagnostics` reports sampling, iteration residuals and convergence. For
MD, it also records retained/discarded frames, an approximate displacement
correlation-based effective frame count and retained temperature statistics.
The effective frame estimate is a warning aid, not proof of equilibration.
Explicit thermalization steps are integration-step counts, not frame counts.
Positions and forces are retained from the same recorded snapshots.
`PhononEngine.extract_ifc()` exposes these records as `engine.tdep_diagnostics`.
No additional files are written by these diagnostics automatically.

The optional `tdep_symmetrize=True` projects the fitted IFC over reference
operations compatible with the sampling cell. Each rotated row is
reanchored at its own home image. No operation may mix a periodic axis
with an open direction or wrap individual atoms through a vacuum
boundary. The direct constructor also accepts the original `symmetrize`
keyword. Projection follows each fit. Pair and translational constraints
follow projection if the ASR mode is enabled. The operation is off by
default. It leaves sampling and the regression objective unchanged. The
diagnostic `compatible_symmetry_operations` counts compact operations.
See the [equations](README.md#finite-temperature-effective-ifc2) and
projection checks (local archive `benchmark/transport_20261212/README.md`).
Full integer supercell matrices are accepted through PhononEngine as well as
through direct TDEPEngine calls.

## Physical scope

The method fits effective second-order IFCs around the supplied fixed reference
cell. It does not optimize finite-temperature centroids or lattice parameters,
fit higher-order IFCs, add a TDEP energy offset U0, or evaluate complete
anharmonic free energies. Harmonic thermodynamics evaluated from IFCs fitted
at one temperature remains a fixed-model harmonic approximation. Sampling and
IFC convergence must be assessed independently for the intended material.
MD sampling is classical; the quantum option applies only to canonical
stochastic configurations.
MD trajectories with diffusion/site exchange are outside the fixed-site model;
nearest-image displacements do not constitute a continuous trajectory unwrap.

Primary references:
- https://tdep-developers.github.io/tdep/program/extract_forceconstants/
- https://tdep-developers.github.io/tdep/program/canonical_configuration/
- https://github.com/tdep-developers/tdep-tutorials/blob/main/02_sampling/sTDEP/README.md
