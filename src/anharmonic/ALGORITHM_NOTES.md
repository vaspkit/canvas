# Anharmonic IFC3 and scattering: conventions and validation

Existing public constructor signatures and result arrays are retained.
The [task guide](README.md) lists additional controls and diagnostics. The implementation uses `Phi3 = d³E/du³ = -d²F/du²`, with compact
storage `(primitive_atom, xyz, sc_atom, xyz, sc_atom, xyz)`.

## Periodic geometry and Fourier interpolation

Pair-image searches use a complete Cartesian-radius bound expressed through the
inverse lattice. They do not assume a reduced lattice or restrict translations
to 27 images.

For a triplet anchored at its first atom, write its other positions as `x` and
`y`. The default `joint` interpolation selects all periodic image pairs minimizing
`|x|² + |y|² + |x-y|²`, and averages `exp(i q'·Rk + i q''·Ri)` over those *joint*
pairs. The objective and tie weights treat all three atoms symmetrically.
Multiplying two independent pair-image averages can violate this symmetry.
The optional `r0_average` convention restores symmetry by averaging the
three anchor choices at the complex amplitude level. For fixed atom indices
and anchor $a$, let $S_{ab}$ contain the Bravais translations of all shortest
images of site $b$ relative to $a$. In the cell-periodic gauge,

$$
P_{ab}(q)=|S_{ab}|^{-1}\sum_{R\in S_{ab}}e^{i q\cdot R},
\qquad
W=\frac{1}{3}\sum_{a=0}^{2}\mathcal{P}_a^{-1}
\sum_{b,c}\frac{\Phi_{abc}}{\sqrt{m_a m_b m_c}}
P_{ab}(q_b)P_{ac}(q_c).
$$

The inner sum runs over the two supercell indices for a fixed output
basis triplet. $\mathcal{P}_a^{-1}$ restores both site and Cartesian order.
Use $q_0=-q_1-q_2$ modulo a reciprocal lattice vector. The phases contain
Bravais translations only. Averaging the squared amplitudes instead would
discard interference. The commensurate shortcut assumes permutation-symmetric
IFC3. With imported data, check S3 before disabling symmetrization.
A diameter constraint couples both images, so only `joint` accepts it.

The reference implementation is phono3py 4.14.0,
`phonon3/real_to_reciprocal.py`, `_real_to_reciprocal_r0_average`.
CANVAS explicitly sums the three anchors off the commensurate grid.
The pair table remains available for compatibility. The transport path
stores distinct translation phases or evaluates them by batch under the
memory budget. If all wavevectors are commensurate and there is no
diameter cutoff, all translation-equivalent images have the same phase.

Eigenvectors use the all-incoming convention `q + q' + q'' = G` without
conjugating the first eigenvector. Linewidths are cyclic-frequency HWHM in THz;
`tau_ps = 1 / (4*pi*Gamma_THz)`.

Monkhorst-Pack sampling shifts the primary mesh by half a spacing on even
axes. If there is a shift, the two internal legs occupy opposite grid cosets.
Their two assignments are integrated with equal weight `1 / (2*N_q)` per
pair. The complementary coset is Gamma-centered. Integer mesh addresses
enforce momentum for the physical processes `q = q' + q'' + G` (emission)
and `q + q' = q'' + G` (absorption). Output q-points and conductivity weights
use the primary mesh. A shifted even grid supports RTA only. An all-odd Monkhorst-Pack mesh coincides with the
Gamma-centered mesh.

Finite-supercell IFC3 values still alias distinct real-space interactions.
Symmetric interpolation cannot recover missing image-resolved information or
certify convergence at arbitrary q. In particular, compact ASR is a constraint
on the aliased tensor; it alone does not certify the acoustic limit of its
interpolation between supercell-commensurate points. Supercell, interaction
support, mesh and smearing convergence remain necessary. Candidate force
pairs are discovered by a graph-reach heuristic, not a complete proof of the
support of an arbitrary message-passing potential.

## Triplet cutoff and ASR

For fully periodic crystals, `symmetry_prec` controls the space-group and
symmetry-operation audit of the equilibrium cell shown during IFC3 extraction.
[Stencil matching](README.md#automatic-displacement-reduction) further caps the tolerance at 1e-8 Å.
Finite differences continue to use the supplied equilibrium geometry.

`pair_cutoff` controls the candidate displacement-pair graph.
`triplet_cutoff`, when supplied, additionally zeros a block unless some periodic
embedding has all three edges within the requested diameter. The three edges
must belong to the same embedding. Three separately minimized pair distances
are not sufficient.

ASR corrects only allowed entries when a triplet cutoff is present.
With S₃ enabled the solver alternates translation projection and periodic
permutation averaging. With S₃ disabled it projects the three lattice
sums explicitly. Failure to reach the requested tolerance emits a warning. A small residual is not a measurement of force-constant accuracy.

## Temperatures and restart files

Zero and subkelvin temperatures retain their input values. At exactly 0 K,
Bose occupations and heat capacities vanish. Spontaneous three-phonon emission
remains possible. Positive numerical broadening and regularization values are
used as requested instead of being silently raised to undocumented floors.

Checkpoint version 6 validates model-file contents, calculator head,
dtype, configuration, geometry, boundary flags, cutoff, step, symmetry
controls and the displacement schedule including reconstruction weights.
Each file is replaced atomically. A checksum rejects inconsistent pairs
after an interrupted update. The cache stores partial sums of the
completed stencils before any ASR or S₃ projection.
Older caches are recomputed. Non-file calculators need a stable
`checkpoint_fingerprint` attribute/property/callable to enable verified resume.
This fingerprint must distinguish all their physical settings.

## Regression coverage

Run `python -B tests/test_anharmonic.py -v` from the source directory using the
project environment. Tests use independently differentiated cubic potentials,
periodic permutation identities, direct discrete Fourier sums, exhaustive skew
geometry, zero-temperature decay/absorption, cutoff-preserving ASR, and restart
invalidation. They require no MACE model.

The Si cross-check (local archive `benchmark/si_ifc3_20261212/README.md`) compares
linewidths and RTA conductivity with phono3py on full Gamma-centered grids.
It documents small-cell and boundary exceptions. Shifted grids were only
tested internally.

The transport comparison (local archive `benchmark/transport_20261212/README.md`)
also covers general rotations, open boundaries, tetrahedron integration,
isotopes, linearized BTE, and projections. The displacement and tensor
checks run with `test_transport_symmetry.py`. The
[reproduction scripts](../../examples/anharmonic_transport/README.md)
include the real MCP, CLI, file and import entry points.
