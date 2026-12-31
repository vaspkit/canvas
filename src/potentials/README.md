# Potential capabilities and atomic contributions

Use `from canvas.potentials import check_potential` and call
`check_potential(potential, structure, forces=True, stress=True)` with the
properties needed for the calculation. Pass `heat=True` for heat transport.
The returned mapping reports backend, device, head, elements, properties
and units. Unknown third-party backends retain their runtime checks and
return `None` unless heat transport is requested.

## HyFF

HyFF 1.5 and MACE can share one environment on Linux x86-64 with Python
3.11 or 3.12. The standard CANVAS installation does not install HyFF or
download model weights. For both backends, start a fresh environment in
the CANVAS root and point pip to the official HyFF source directory.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.7.1' --index-url https://download.pytorch.org/whl/cpu
python -m pip install '.[mace]' ../Hyra-results/AI4Science/hyff
python -m pip check
```

The CPU example uses [HyFF 1.5.0](https://github.com/Tencent-Hunyuan/Hyra-results/tree/be5d728826e81da9c5053c68d196ef30f4fcace8/AI4Science/hyff).
For GPU prerequisites see the upstream installation instructions.
The optional DeePMD wheels in `.[all]` require a different Torch version.
Keep those in a separate environment. Other platforms retain the existing
Torch bounds for CANVAS and MACE.

Use a single local checkpoint with its matching architecture file, e.g.
`models/weights.safetensors` and `models/weights.json`.

```ini
[system]
task_type = single_point
input_structure = POSCAR

[potential]
potential_type = hyff
potential_file = models/weights.safetensors
compute_device = cpu
tensor_dtype = auto
```

Run `canvas --run task.in`. The same keys work in the JSON `potential`
section and as direct CLI options. In Python, use
`get_potential("hyff", model_path="models/weights.safetensors", device="cpu")`
from `canvas.potentials`. Use a checkpoint suited to the intended system.

The adapter assumes zero charge and multiplicity one. It returns energy in
eV and Cartesian forces in eV/Å. A fully periodic cell also provides symmetric
tensile-positive stress in eV/Å³. An isolated cluster has no stress. Mixed
periodicity is rejected. Do not change PBC to bypass this check. Use CPU
or CUDA where available. The backend selects inference precision. Do not
set a model head or force an explicit dtype. CPU force workers reload the
verified checkpoint. Use serial Crystor quenching. This adapter does not
implement HyFF training or atomic heat currents.

## Choosing a derivative method

Set `derivative_method` in the task section. The supported sections are
`phonon`, `anharmonic`, `soec`, `toec`, `piezoelectricity`, `tensile`,
`neb`, `dimer`, `akmc`, `qha` and `unfolding`. Each shares the same three choices.

| Value | Behavior |
| --- | --- |
| `finite_difference` (default) | Keep the established displacement, strain sampling or fitting path. |
| `autodiff` | Require an energy graph for the requested derivative. Report unsupported cases. |
| `auto` | Use AD when the preflight check recognizes the backend and target. Otherwise retain the existing path. |

The choice applies to the target derivatives. It does not change the force
backend, activate optional analyses or replace a thermal ensemble. An AD
failure during evaluation propagates to the caller. Imported IFCs, TDEP
fits, thermal SOEC and generalized SSNEB Hessians cannot be replaced by a
static Cartesian energy derivative. Piezoelectric derivatives need
MACE-Field. Independent response verification may still sample displacements.

See [the Ar example](../../examples/phonon_Ar/README.md). For direct access
use `canvas.potentials.derivatives` with native LJ, MACE or MACE-Field
and PyTorch. Check `derivative_capabilities(potential)` before requesting a
graph. At fixed neighbors, `compute_hessian(potential, structure)` returns
the energy Hessian in eV/Å², with atom-major xyz order. Use `atoms=[i]`
for three rows and all columns. For a flat direction of length 3N,
`compute_hvp(potential, structure, vector)` avoids a dense matrix.
`hessian_rows` streams selected rows. `compute_third_derivatives` takes
pairs of zero-based Cartesian indices and returns one 3N row per pair in
eV/Å³. Avoid neighbor changes and configurations exactly on a cutoff.
Higher derivatives require differentiable model operations at the reference
geometry. Backend recognition alone cannot certify a custom model graph.

## Backend layout

Use `get_potential` for registry-based construction. For direct Python imports,
each family exposes its calculator classes.

| Package | Implementations |
|---|---|
| [empirical](empirical/) | Lennard-Jones, EAM, SW, Tersoff, MEAM and the ZBL correction |
| [dft](dft/) | VASP static calculations and the Adonis GPW adapter |
| [mlip](mlip/) | MACE, MACE-Field, HyFF, NEP, CHGNet, SevenNet, MatterSim, ORB and DeepMD |

```python
from canvas.potentials import get_potential
from canvas.potentials.dft import VASPPotential
from canvas.potentials.empirical import LennardJonesPotential
from canvas.potentials.mlip import MACEPotential

assert type(get_potential("lj")) is LennardJonesPotential
```

The registry, factory, base class, capabilities, ensembles, precision and
worker management remain shared. Existing input keys and flat Python imports
still work. Legacy nested network imports resolve to the same classes as the
new paths, including when loading trusted historical checkpoints. Only known
source revisions with import-only differences retain their original restart
identities. Changes to model files or calculation parameters still require the
usual restart checks. Install from a fresh wheel or use the updated source tree
to avoid mixing old files with the new packages.

![Potential evaluation — Potential, Model identity, Capabilities, Response](figures/potentials.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Load parameters or model] --> B[Verify backend and model identity]
    B --> C[Check elements and periodic cell]
    C --> D{Required properties available?}
    D -->|Yes| E[Evaluate structure]
    D -->|No| F[Report incompatible request]
```

</details>

| Backend | Input | Scope |
|---|---|---|
| GPW | `GPWPotential(gpw_basis_file=..., gpw_potential_file=...)` | Periodic Si or C, restricted PBE, Gamma or Monkhorst-Pack, CPU FP64 |
| LJ | `LennardJonesPotential(epsilon, sigma, cutoff)` | One parameter set, CPU |
| EAM | `EAMPotential(path)` | Tabulated species, CPU |
| SW | `SWPotential(path)` | Standard SW tables, CPU |
| Tersoff | `TersoffPotential(path)` | Standard unshifted tables, CPU |
| MEAM | Parameter file, library and element order | Screened MEAM, CPU |
| MACE-Field | `MACEFieldPotential(model_path=path, dataset_type="pt_head")` | Periodic field response in 1D, 2D and 3D |
| MACE | `MACEPotential(model_path=path, device="cpu")` | Selected head, available device and calculator properties |

EAM, SW, Tersoff, MEAM and MACE checks verify SHA-256 file digests.
For checked tasks inspect `data.tasks[0].potential` in the result receipt.
Where available, it records the CANVAS version, precision, supported elements,
cutoff in Å, settings and file hashes. MEAM restart identity includes the
parameter file, library and resolved element order.
MACE coverage uses the calculator's atomic-number table when exposed.
The scientific range of a model remains unknown. A successful check does
not establish transferability. Use energy in eV, lengths in Å, forces in
eV/Å and stress in eV/Å³.

## Electric fields

The native implementation restores field-conditioned interaction layers
through the CANVAS MACE loader and evaluates the electric enthalpy and
its derivatives with PyTorch. Install the CANVAS MACE inference dependencies.
It does not import the external MACE package or ASE. Field checkpoints
require a trusted local file. Select a named head explicitly for multi-head
models without a default.

Only the independent reference tests (local archive `benchmark/ferroelectricity`) use
the [official calculator](https://github.com/mdi-group/mace-field).
Keep it in a separate environment because both mace-torch and
mace-field-torch export the mace namespace. The tested reference uses
Python 3.12, CPU PyTorch 2.5.1, e3nn 0.4.4, ASE and mace-field-torch 1.2.0.
The native backend implements inference. Field-model training and fine-tuning
are outside the current training interface.

Before running, place the trusted local
[MACEField-MH-1 checkpoint](https://github.com/mdi-group/mace-field/releases/tag/1.1.0)
at `models/MACEField-MH-1.model`. Verify SHA-256
`3e654f1cd043df8df68002f7d7eec626b3e9dce7763dedbbf3710188bff048d0`.
The backend does not download weights. Select `potential_type = mace_field`,
`dataset_type = pt_head`, and the local `potential_file`. A different multi-head
model needs its own head. The default Cartesian field is [0, 0, 0] V/Å.
The model provides energy (electric enthalpy at nonzero field), forces and
stress through the mechanical interface. The stress uses the simulation
volume. For low-dimensional insulators, specify the periodic axes explicitly.
The field API returns `dipole_e_a` and, with tensors enabled, `born_e` and
`polarizability_e_a2_v`. Use [periodic normalization](../polarization/README.md)
for chain or sheet polarization. A 3D calculation returns polarization per
volume and bulk relative permittivity as shown below.

```python
from canvas import MACEFieldPotential, Structure

atoms = Structure.from_file("polar.vasp")
model = MACEFieldPotential(
    "../../models/MACEField-MH-1.model",
    dataset_type="pt_head", electric_field=[0.0, 0.0, 0.001],
)
response = model.electric_response(atoms)
print(response["polarization_e_a2"], response["born_e"], response["dielectric"])
```

See [polarization](../polarization/README.md) for units and tensor ordering
and [ferroelectric scans](../ferroelectricity/README.md) for relative energies.
See the [finite-field relaxation](../../examples/relax_BaTiO3_field) for an applied bias. Standard MACE can evaluate
zero-field distortion curves and use separately supplied linear response data.

## Silicon GPW reference

Select `potential_type = gpw` for `single_point` or `relax` in
[the Si example](../../examples/gpw_si/README.md). The optional Python
`adonis` package (`adonis.methods.gpw`) reads local CP2K files, without launching CP2K. Supply
`gpw_basis_file` and `gpw_potential_file`. The default entry names are
`gpw_basis = DZVP-MOLOPT-SR-GTH-q4` and `gpw_potential = GTH-PBE-q4`.
`gpw_cutoff` sets the positive density-grid cutoff in Ry. Omitting it
uses the GPW package default. The files must match the electronic method
and valence. See the [CP2K data conventions](https://manual.cp2k.org/trunk/methods/dft/pseudopotentials.html).

For insulating Si, set `gpw_kmesh = 2 2 2` to sample a Monkhorst-Pack
mesh along the three reciprocal lattice vectors. Use the string `"2 2 2"`
in JSON and MCP, or `gpw_kmesh=(2, 2, 2)` with `GPWPotential`. Omitting
the parameter or using `1 1 1` selects Gamma. Even subdivisions use a
half-step shift. The closed-shell solver requires a positive indirect gap.
Check convergence for each cell and mesh separately.

Use a right-handed 3D periodic cell. The single-species shortcuts are
`gpw_element = Si` (default) and `gpw_element = C`, both with q4 records.
For mixed cells, supply a JSON object in `gpw_kinds` and one label per atom
in `gpw_site_kinds`. The labels follow the structure's atom order. For
example, a four-atom AlN cell ordered Al, Al, N, N can use

```ini
gpw_kinds = {"Al":{"element":"Al","basis":"DZVP-MOLOPT-SR-GTH-q3","potential":"GTH-PBE-q3"},"N":{"element":"N","basis":"DZVP-MOLOPT-SR-GTH-q5","potential":"GTH-PBE-q5"}}
gpw_site_kinds = Al Al N N
gpw_kmesh = 2 2 2
gpw_cutoff = 640
```

With the Python extension features, `gpw_kpoints` accepts an explicit
JSON array of fractional [kx, ky, kz, weight] rows in place of the mesh.
Weights must be positive and sum to one. `gpw_temperature` is the
electronic temperature in K. For collinear spin, set `gpw_magnetization`
to the total moment in μB or use `free` at positive temperature.
`gpw_moments` supplies one initial moment per site. In a relaxation,
`gpw_warm_start = previous` or `extrapolate` reuses accepted steps only.
The single-species local integration prototype accepts `gpw_local` as
a JSON object and requires a cold, closed-shell calculation.

The returned energy is per cell in eV. At positive temperature this is
the electronic free energy U − TS. Cartesian forces use eV/Å and
tensile-positive configurational stress uses eV/Å³. The corresponding
virial equals minus the volume times stress. The adapter exposes the
latest SCF record separately via `potential.diagnostics`. Unsupported
inputs, modified data files and SCF failure stop evaluation. Static
validation does not run a solver. Verify the requested grid, basis and
sampling independently before interpreting any material property.

## Model precision

Use tensor_dtype in the potential section of INI, JSON or MCP.
The direct CLI flag is --potential.tensor-dtype float64. Python callers
can keep using dtype or use the common factory keyword.

~~~ini
[potential]
potential_type = nep
potential_file = Si.nep
tensor_dtype = float64
~~~

~~~python
from canvas.potentials import get_potential

model = get_potential("nep", model_path="Si.nep", tensor_dtype="float64")
print(model.dtype)
~~~

| Backend | auto (default) | Explicit choice on CPU |
|---|---|---|
| GPW | float64 | float64 |
| LJ, EAM, SW, Tersoff, MEAM | float64 | float32 or float64 |
| MACE, NEP | float64 on CPU | float32 or float64 |
| CHGNet, SevenNet, MatterSim, ORB v2 | Loaded model precision | float32 or float64 |
| DeepMD | Provider precision | Must match verified frozen weights |

ZBL follows the underlying model when its precision is known.
Choose ensemble precision when constructing members. The setting
controls potential kernels and model tensors. Neighbor searches, table
construction, unit conversion, returned arrays and downstream solvers
can retain independent precision. FP64 cannot recover digits lost when
writing a checkpoint. Use auto for mixed or unidentified DeepMD weights.

For finite differences, start with FP64 and check step sensitivity.
The force estimate $[E(x-h)-E(x+h)]/(2h)$ amplifies energy roundoff
as $h$ decreases. See CPU checks (local archive `benchmark/d12/README.md`)
and [validation](../validation/README.md).

## Physical applicability before calculation

CANVAS follows committee and ZBL members to detect directly predicted
forces such as ORB v2. A runtime warning explains the risk for relaxation,
NEB, GSFE, phonons, anharmonic force constants, QHA, SSCHA, SOEC, TOEC,
tensile loading and MD. Validation also records `applicability_warning`.
The warning leaves existing solver choices unchanged. For a conservative
model $F=-\nabla E$ and $\sigma=V^{-1}\partial E/\partial\varepsilon$.
Independent heads can violate these relations. An unflagged model still
requires data coverage checks for the composition and state of interest.

## Independent frames and total virial

`potential.compute_batch(cells)` returns one ordinary
`(energy, forces, stress)` tuple per frame in input order.
`compute_batch_forces(cells)` omits the stress request.
`check_potential(potential, cell)["batch_mode"]` reports native batching
for MACE, CHGNet and DeepMD. DeepMD uses ordered calls for different
element sequences. MACE separates incompatible stress requests.
An ordered fallback provides the same interface on the other backends.
For identical LJ inputs set the cutoff explicitly. Task configuration
defaults to 5.5 Å and the Python constructor defaults to 10 Å.

![Batched inference — Use a native batch when available, otherwise evaluate frames in order.](figures/potentials_2.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Independent frames] --> B[Check periodicity and requested outputs]
    B --> C[Native graph or tensor batch]
    B --> D[Ordered single frames]
    C --> E[Restore frame and atom order]
    D --> E
    E --> F[Energy, forces, stress]
    F --> G[Total virial for periodic input]
```

</details>

For a periodic cell, `get_virial(cell)` returns $W=-V\sigma$ in eV.
Positive diagonal virial denotes compression. Single-point results store
`virial` alongside stress from the same evaluation. Nonperiodic frames
have no stress-derived virial. The full cell volume includes vacuum.
The ORB v2 direct heads predict forces and stress separately. Check their
energy derivatives before using them for gradient-based calculations.

Set `inference_batch` in the execution section for finite-displacement
phonons, QHA, unfolding, interior NEB images or labeled validation frames.
The default is 1. Larger values cap the number of frames. MACE also
counts atoms and directed edges, including periodic self images. It groups
consecutive frames up to a nominal float64 cost of 576 directed edges,
charging an extra quarter edge per atom and scaling by dtype width.
Each cell stays intact even above this target. The target bounds packed
graph work, with no guarantee that a single graph fits device memory.
A short materialized batch can share frames across available CPU workers.
See [single-node execution](../core/README.md#single-node-execution)
for eligible strain and sampling branches. A worker reloads a native CPU
MACE model from its verified file. A session can reuse that model across
volumes. Run serially for modified parameters or process-local hooks.
A changed artifact requires explicitly reloading the intended model.
Use validation on exported, labeled MD or Crystor frames.
Live MD time integration and adaptive candidate generation remain sequential.
EAM, SW, Tersoff, NEP and ZBL share buffered half lists. A changed lattice,
periodicity or cutoff, or motion beyond half the 0.30 Å skin rebuilds the
list. MACE and SevenNet expand exact half lists into directed graphs.

## Atomic energy and virial

LJ and EAM expose `atomic_energy_virial(structure)` with shapes `(N,)`
and `(N,3,3)`, both in eV. For LJ the pair energy is
$u(r)-u(r_c)$ below the cutoff and zero beyond it, with
$u(r)=4\epsilon[(\sigma/r)^{12}-(\sigma/r)^6]$.
For EAM, $\rho_i=\sum_j f_{ij}(r_{ij})$ and the embedding contribution
belongs to site $i$. With periodic images included,

$$
U_i=F_i(\rho_i)+\tfrac12\sum_j\phi_{ij},\qquad
W_i=\tfrac12\sum_j(\mathbf r_i-\mathbf r_j)\otimes\mathbf F_{ij}.
$$

LJ has zero embedding. EAM pair forces include derivatives of both
embedding terms. The configurational stress is $-\sum_i W_i/V$.
For [heat transport](../md/README.md#green-kubo-heat-transport), the
energy derivative of the *other* site multiplies each site's velocity.
EAM `atomic_heat_terms` therefore redistributes the embedding part while
leaving the pair stress partition above available to callers.

Local MACE and ScaleShiftMACE with site energies in native length units
use an image-resolved energy moment following
[Langer et al.](https://arxiv.org/abs/2303.14434). For primary site $i$
and images $k$ of site $j$,

$$
W_{j,ab}=\sum_i\sum_{k\in j}(R_{i,a}-R_{k,a})
\frac{\partial U_i}{\partial R_{k,b}}.
$$

For two-layer ScaleShiftMACE with a readout per layer and no joint
embedding, reuse the primary graph and index first-layer features by
sender image at the second hop. The direct edge derivative and the
first-layer image correction together recover the same moment. Other
supported models unfold the incoming graph for the full interaction depth. The three energy moments and the total derivative use detached
lever arms. Keep the full nonsymmetric site tensor in eV. Its sum is
$-V\sigma$. A minimum-image pair assignment would lose repeated paths.
Use a single local head without field or extra graph embeddings. A
MACE-Field deployment can pass export checks while remaining ineligible
for this heat-current estimator.


## Capability checks and model assessment

The controller maps task aliases to the canonical task before deciding
which derivatives to request. For example, `ci_neb` needs forces and
`elastic` needs stress. A third-party evaluator can declare
`implemented_properties`, using the names `energy`, `forces` and
`stress`. Without this declaration the controller cannot certify the
available derivatives. Native heat-current checks still require site
energies and virials. A mixed task list needs a model whenever an included
task requires one, even if a different step is exempt.

Capability checks cannot establish training-domain coverage. Use the
offline report (local archive `benchmark/README.md`)
to separate agreement with another implementation, measurement errors
and numerical convergence.

## Native Stillinger–Weber and Tersoff

Start from the [two-atom Si example](../../examples/manybody/README.md).
Both adapters default to double precision on CPU without a LAMMPS runtime.
Place the original parameter file next to the input deck.

```ini
[system]
task_type = single_point
input_structure = POSCAR
[potential]
potential_type = sw
potential_file = Si.sw
```

For Tersoff change both fields to `tersoff` and `Si.tersoff`.
Use `canvas --run task.in --result-file result.json` or the equivalent
`canvas --task single_point --input-structure POSCAR --potential-type sw --potential-file Si.sw --result-file result.json`.
The [JSON deck](../../examples/manybody/task.json) works with `--run`
and MCP `execute_request` in an authorized workspace. In Python:

```python
from canvas import Structure, SWPotential, TersoffPotential

cell = Structure.from_poscar("POSCAR")
for model in (SWPotential("Si.sw"), TersoffPotential("Si.tersoff")):
    energy, forces, stress = model.compute(cell)
    print(energy, forces, stress)
```

Supply a text table in LAMMPS metal units. Records can span multiple
lines. The three leading labels must match structure species exactly.
Every ordered triplet of active elements must exist once. Missing files,
duplicate records, unsupported units, absent species and incompatible
symmetries raise errors. The two-body parameters come from the I J J
record. Use the standard unshifted forms only. This reader does not
implement sw/mod, tersoff/mod, ZBL, user element remapping or unit conversion.
The EAM `pair_style` setting does not select these models.

### Geometry and derivatives

Each directed bond uses $d_{ij}=r_j-r_i+S_{ij}H$ with integer image
shift $S_{ij}$ and row cell $H$. Neighbors with distinct shifts remain
distinct even for equal atom indices. The shared half-list is expanded
in both directions. Rebuild it for cell or periodicity changes, or
displacements exceeding half of the 0.30 Å skin. For two outgoing
unit vectors $u,v$, let $x=u\cdot v$. The derivative with respect to
the first bond is $(v-xu)/r_{ij}$.

### Stillinger–Weber

The [standard SW table](https://docs.lammps.org/pair_sw.html) supplies
$\epsilon,\sigma,a,\lambda,\gamma,x_0,A,B,p,q,\mathrm{tol}$.
For $r<a\sigma$ define $w(r)=\sigma/(r-a\sigma)$.

$$
V_2=A\epsilon[B(\sigma/r)^p-(\sigma/r)^q]e^{w(r)},\qquad
V_3=\lambda_{ijk}\epsilon_{ijk}(x-x_{0,ijk})^2
e^{\gamma_{ij}w_{ij}+\gamma_{ik}w_{ik}}.
$$

Sum pairs once and unordered neighbor angles once per center. Positive
tol shortens the active distance to $a\sigma+\sigma\min(1,\gamma)/
\ln(\min(0.01,\mathrm{tol}))$. The energy is zero outside the active
cutoff. Pair terms must agree when exchanging endpoints and angular
coefficients must agree when exchanging neighbors.

### Tersoff

The [standard Tersoff table](https://docs.lammps.org/pair_tersoff.html)
supplies $m,\gamma,\lambda_3,c,d,h,n,\beta,\lambda_2,B,R,D,\lambda_1,A$.

$$
E=\tfrac12\sum_{ij}f_C(r_{ij})[Ae^{-\lambda_1r_{ij}}-
b_{ij}Be^{-\lambda_2r_{ij}}],\qquad
b_{ij}=[1+(\beta\zeta_{ij})^n]^{-1/(2n)}.
$$

$$
\zeta_{ij}=\sum_{k\ne j} f_{C,ijk}(r_{ik})\gamma_{ijk}
\left[1+\frac{c^2}{d^2}\frac{(h-x)^2}{d^2+(h-x)^2}\right]
e^{[\lambda_3(r_{ij}-r_{ik})]^m}.
$$

Use the I J K entry for each environment term. The repulsive parameters
must be symmetric. Evaluate bond order in log space. For $D>0$, the
cutoff decreases from one to zero across $[R-D,R+D]$ as
$[1-\sin(\pi(r-R)/(2D))]/2$. For $D=0$ use $r<R$.
Avoid differentiating across a hard cutoff. For higher derivatives
also test sensitivity to the smooth switching boundaries.

### Outputs and scope

With $G_{ij}=\partial E/\partial d_{ij}$, add $G_{ij}$ to the
central force and subtract it from the neighbor force. The stress is
$\mathrm{sym}(\sum d_{ij}\otimes G_{ij})/V$ in eV/Å³, positive in
tension. An isolated cluster has no stress. Partial periodicity still
uses the full cell volume, including vacuum. The per-site partition
assigns directed energies and $-d_{ij}\otimes G_{ij}$ to each center.
Only the sums have been checked. Site partitions may differ from those
of LAMMPS. Native MD heat current remains disabled for both models.

See LAMMPS and finite-difference checks (local archive `benchmark/manybody/README.md`).

## MEAM on CPU

Use [the B2 NiAl example](../../examples/manybody/meam.in) with
`POSCAR.meam`, `library_2nn.meam` and `MoCoNiVFeAlCr_2nn.meam` in one
directory. Run `canvas --run meam.in --result-file result.json`.
PyTorch (CPU) is required for evaluation. LAMMPS is only needed
for the external comparisons.

```python
from canvas import Structure
from canvas.potentials import get_potential

model = get_potential(
    "meam", model_path="MoCoNiVFeAlCr_2nn.meam",
    library_file="library_2nn.meam", meam_elements="Mo Co Ni V Fe Al Cr",
)
energy, forces, stress = model.compute(Structure.from_poscar("POSCAR.meam"))
```

Keep the full parameter index order even when only two species are present.
Use `Al:AlS Si:SiS Mg:MgS Cu:CuS Fe:FeS` with `AlSiMgCuFe.meam` and
`library.meam`. The first library entry matching each label is used.

The factory can omit `meam_elements` when a matching `pair_coeff` comment
in the parameter file identifies a unique element order for both files.
Always provide `library_file`. For zincblende SiC use the following block
with a SiC structure. Its table does not declare the order.

```ini
[potential]
potential_type = meam
potential_file = SiC.meam
library_file = library.meam
meam_elements = Si C
```

Elemental reference lattices include FCC, BCC, HCP and diamond. Mixed
pairs allow B1, B2 and diamond. Diamond uses coordination 4, a shell
radius ratio $\sqrt{8/3}$ and third angular shape factor $32/9$.
For `ibar=1` the density factor is $G(\Gamma)=\exp(\Gamma/2)$.
See the initial benchmarks (local archive `benchmark/manybody/meam.md`) and
Phase VII A comparisons (local archive `benchmark/phase7a_20261213/README.md`)
for tested files. MS-MEAM, spline MEAM, L12, GPU, atomic heat current
and trainable parameter gradients remain unsupported.

For directed image bonds **d** the energy is
$E=\sum_i F_i(\bar\rho_i)+\tfrac12\sum_{ij}S_{ij}\phi_{ij}$.
The normalized density uses the screened radial density and three
trace-corrected angular moments. The pair table includes the second-shell
reference correction when enabled. With $g_{ij}=\partial E/\partial d_{ij}$
each directed bond contributes $+g_{ij}$ to the center force and
$-g_{ij}$ to its neighbor. The tension-positive stress is
$\mathrm{sym}(\sum_{ij}d_{ij}\otimes g_{ij})/V$.
Units are eV, eV/Å and eV/Å³. Nonperiodic clusters return no stress.

## Optional ML checkpoints

Run the [two-atom Si example](../../examples/ml_potentials/README.md)
with a trusted local checkpoint. Use the same `potential_type` and
`potential_file` keys for INI, direct CLI, JSON, MCP and Python
`run_task`. Direct Python construction uses
`get_potential("sevennet", model_path="checkpoint_sevennet_0.pth")`.

| Type | Optional distribution | Tested file or architecture |
|---|---|---|
| nep | PyTorch | GPUMD NEP4 single-hidden-layer energy text file |
| sevennet | [sevenn](https://github.com/MDIL-SNU/SevenNet) | SevenNet-0, 11 July 2024 |
| chgnet | [chgnet](https://github.com/CederGroupHub/chgnet) | CHGNet 0.3.0 saved model |
| mattersim | [mattersim](https://github.com/microsoft/mattersim) | MatterSim-v1.0.0-1M |
| orb | [orb-models](https://github.com/orbital-materials/orb-models) | ORB-D3-XS-v2 only |
| deepmd | [deepmd-kit](https://github.com/deepmodeling/deepmd-kit) | Frozen PyTorch energy model with an element map, .pth |

Each provider loads on demand. Use `compute_device=cpu`, 3D periodic
cells and one inference at a time. Select precision as described above.
Optional `dataset_type` selects a SevenNet modality or a DeepMD head.
Keep it unset for single-head examples. A missing file stops execution.
Install the named provider and its dependencies if the import fails.
Some loaders deserialize Python objects. Only use trusted model files.

![Local model loading — Checkpoint, File identity, Model inputs, Predictions](figures/potentials_3.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Local checkpoint] --> B[Verify file and compute SHA-256]
    B --> C[Provider graph or DeepPot arrays]
    C --> D[Check cell and requested properties]
    D --> E[Total energy, ordered forces, full stress]
```

</details>

The adapter preserves the Cartesian coordinates and atom order. The
provider returns cell energy in eV, force in eV/Å and tension-positive
stress in eV/Å³. CANVAS expands ordered Voigt components
$(xx,yy,zz,yz,xz,xy)$ to a symmetric tensor. A configurational virial
$W$ corresponds to $\sigma=-(W+W^T)/(2V)$. CANVAS performs this conversion for DeepMD. For a conservative potential $F_i=-\nabla_i E$.
ORB-D3-XS-v2 predicts forces and stress directly. Energy conservation
and energy-derivative agreement cannot be assumed for this model.

Thermal currents and partial periodicity are unsupported. When a model
does not expose an element table, element support remains unverified
until inference. Check validation scope (local archive `benchmark/phase7b_20261213/README.md`)
before using a checkpoint for production calculations.


### Direct inference and dependencies

From the CANVAS source checkout, install the default dependencies with
`python -m pip install .`. MACE is included.
No GPU, ASE, mace-torch or local C++ build is required for this path.
Use trusted local checkpoints only. Python model deserialization can execute code.

```python
from canvas.potentials import get_potential

pot = get_potential("mace", model_path="mace-mh-1.model",
                    dataset_type="omat_pbe", device="cpu", dtype="float64")
energy, forces, stress = pot.compute(structure)
forces_by_frame = pot.compute_batch_forces(structures)
```

![MACE inference — Build a periodic graph and request derivatives as needed. Stress requires periodicity.](figures/potentials_4.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Local eager or TorchScript model] --> B[Species and head]
    C[Structures] --> D[Directed periodic graph]
    B --> D --> E[Equivariant energy network] --> F[Autograd]
    F --> G[Forces and input-volume stress]
```

</details>

Each image displacement is $r_j-r_i+S H$ for row lattice $H$ and integer
image $S$. Each half-list edge contributes both directions. With total
energy $E$, forces are $-\partial E/\partial r_i$ and tensile stress is
$\partial E/\partial\epsilon / |\det H|$ for symmetric strain.
Partial PBC retains the supplied volume. Nonperiodic frames return no
stress. The graph retains species order, periodic self-images and frame
boundaries. Choose the head explicitly for reproducibility. The default
is the stored fine-tuning head, Default or the first preferred solid-state
head (omat_pbe first). Unknown heads fail. Upstream-only calculator
plugins and non-energy models are outside this adapter.
See [network provenance](mlip/mace_core/README.md) and CPU checks (local archive `benchmark/mace_native/README.md`).

### Repeated MACE inference

Use the same potential object for successive calls. The native energy model
automatically uses a bounded, process-local cache for MD, relaxation, NEB
images and finite-displacement FC2 batches. No input change is needed.
Training, field models and differentiable Hessian construction keep fresh
graphs. A restart builds a new cache.

The candidate radius is $r_c+s$ with $s$ at most 0.30 Å. For a fixed
lattice, the bound $2\max_i\lVert r_i-r_i^0\rVert < s$ ensures no missing
edges. Each evaluation tests $\lVert r_j-r_i+S H\rVert^2 < r_c^2$ again.
Crossing an image boundary or changing the search order can force a rebuild.
The ordered species, periodic axes, cell and cutoff must match. Head,
checkpoint species table, precision, device and active edges govern reuse
of static graph tensors. Coordinates and strain derivatives are fresh on
each forward. A changing cell or frequent tree repartition can eliminate
the speed benefit.

Frozen CPU float64 inference can also reuse the nonzero coefficients of
third-order symmetric contractions with a single unit attribute. Compatible
channel-preserving (uvu) interactions accumulate messages directly on the
receiver. Their analytic backward pass differentiates the sender, angular
features and radial weights. This avoids materializing the full per-edge
message and its gradient. First use compiles a serial C11 library using
`CC` (default `cc`) in the existing native cache. Without a compatible
compiler or matching tensor layout the corresponding operation stays in
Torch. Cartesian Hessian and Hessian-vector products use a second analytic
derivative of the symmetric contraction with the original differentiable
Torch edge messages. Third derivatives, elastic strain, field response and
training retain the original Torch graph. Contraction order may affect
last-bit rounding.

### Periodic CPU checkpoints

The default installation includes CHGNet, SevenNet, MatterSim and ORB.
For DeePMD, use `python -m pip install '.[deepmd]'` to install the compatible
PyTorch runtime. Use the same local checkpoint and
`potential_type` for import, INI, CLI, JSON and MCP. Install the wheel into
the interpreter that starts MCP. Its worker does not inherit PYTHONPATH.

| Extra | Network source | Graph |
| --- | --- | --- |
| chgnet | CHGNet 0.4.2 | pymatgen sites and Python bond graph |
| sevennet | SevenNet 0.13.0 | CANVAS periodic half list expanded in both directions |
| mattersim | MatterSim 1.2.5 | pymatgen sphere search and NumPy triplets |
| orb | orb-models 0.5.5 | ORB direct v2 periodic graph |

The adapted Python layers live in `networks/<provider>` with the original
license files. No provider calculator or external ASE package is loaded.
MACE and SevenNet can share e3nn 0.5.6. The MACE loader adapts legacy
e3nn 0.4.4 TorchScript state during local deserialization. MACE alone
also accepts e3nn 0.4.4. See the tested versions (local archive `benchmark/n31/README.md`).
Only load trusted local checkpoints. These four adapters require 3D PBC.
Use `potential.compute(structure)` for energy, forces and stress. The legacy
`calc` property exposes the native evaluator. External calculator methods
and ORB tuple loaders are outside this interface.

CHGNet intensive energies are multiplied by atom count. CHGNet and
MatterSim GPa outputs are divided by 160.21766208. SevenNet compressive
components are negated and reordered. See the CPU checks (local archive `benchmark/noase/README.md`)
and [fine-tuning](../train/README.md).

### NEP4 without ASE

The default CANVAS installation (`python -m pip install .` from the source
root) includes the NEP backend and compatible PyTorch dependencies. NEP needs neither ASE,
Calorine, GPUMD nor a local C++ build. Use a trusted local energy file
for the elements in a three-dimensionally periodic POSCAR.

```ini
[system]
task_type = single_point
input_structure = POSCAR
[potential]
potential_type = nep
potential_file = nep.txt
compute_device = cpu
```

Save as `INPUT.in` and run `canvas --run INPUT.in --result-file result.json`.
The receipt points to arrays containing eV/Å forces and eV/Å³ stress.

```python
from canvas import Structure
from canvas.potentials import get_potential

model = get_potential("nep", model_path="nep.txt")
energy, forces, stress = model.compute(Structure.from_poscar("POSCAR"))
```

The default is CPU float64. Set `compute_device = mps` for Metal float32
inference or `compute_device = cuda` for CUDA float64. In Python, pass
`device="mps"` or `device="cuda"` to `get_potential`. An unavailable
device raises an error. Neighbor searches run on the CPU. The model
uses batched angular moments and reuses candidate pairs within a 0.30 Å
buffer. It rebuilds the list when the lattice, periodicity, atom count or
cutoff changes, or any atom moves more than 0.15 Å from its build position.
Each frame uses current bond vectors and the original physical cutoffs.
See the precision and timing checks (local archive `benchmark/nep_opt/README.md`).

The reader supports the legacy `nep4` header and the tested v1
`model nep` layout with zero explicit energy references, global radial
and angular cutoffs, three angular flags and one hidden layer. Keep
species in file order. Unsupported headers, missing species and invalid
parameter counts raise errors. ZBL, charge, spin and dispersion extensions
are outside the tested format.

For $u=r/r_c<1$, each basis function is
$f_k=[1+T_k(2(u-1)^2-1)][1+\cos(\pi u)]/4$ and vanishes beyond cutoff.
Ordered element pairs select coefficients in $g_n=\sum_k c_{nk}f_k$.
The radial channels sum $g_n$ over neighbors. Angular channels use
$\sum_m|\sum_jg_n(r_{ij})Y_{\ell m}(\hat r_{ij})|^2$.
Optional four- and five-body terms use the cubic trace of the traceless
second moment and the fourth power of the norm of the first moment,
respectively, with NEP normalization. For scaled descriptors $q_i$,
$E=\sum_i[w_{1,t_i}\cdot\tanh(W_{0,t_i}q_i-b_{0,t_i})-b_1]$.
For directed image vectors $d$, automatic differentiation gives
$F_i=-\partial E/\partial r_i$ and
$\sigma=\mathrm{sym}(\sum_d d\otimes\partial E/\partial d)/V$.

Validation (local archive `benchmark/nep_native/README.md`) · [Training and fine-tuning](../train/README.md)

## Composite potentials

For a model trained on residual energies and forces, explicitly set
`zbl_inner` and `zbl_outer` in the potential section, in Å. Both default
to zero (disabled). In Python use
`from canvas.potentials.zbl import ZBLPotential` and
`ZBLPotential(residual_model, 0.8, 2.0)` with appropriate radii.
The additive term uses the [ZBL screened interaction](https://docs.lammps.org/pair_zbl.html)
$U=k Z_i Z_j\phi(r/a)/r$ with $a=0.46850/(Z_i^{0.23}+Z_j^{0.23})$.
CANVAS multiplies it by $S=(1-x)^3(1+3x+6x^2)$ with the fractional
position between radii clipped to [0,1]. Forces and stress include both
$U'S$ and $US'$. This taper differs from LAMMPS switching. Explicit
nested corrections and MEAM tables with active ZBL are rejected.
Unknown learned repulsion cannot be detected automatically. Verify the
training convention before enabling this option. No automatic subtraction
of ZBL labels is performed during training.

Use `from canvas.potentials.ensemble import EnsemblePotential` and
`ensemble = EnsemblePotential([model_a, model_b])`.
The compute method returns mean observables and predict additionally
returns disagreement. Atomic force spread is the population RMS vector
distance from the mean. Supply compatible models and calibrate uncertainty
against independent labels. Composite potentials do not provide heat currents.
See [validation](../validation/README.md) for the calculation workflow.

### Inspecting precision

Use [paired validation](../validation/README.md) to inspect checkpoint
weight precision when available, effective inference precision and the
arrays actually returned. Text tables have no intrinsic binary tensor
type. A Python scalar may be reported as float64 after FP32 inference.
Mixed intermediate operations and the original training precision cannot
be inferred from output arrays. [Paired scans](../convergence/README.md)
compare a selected observable without changing tensor_dtype.

### Legacy MACE checkpoints

When loading a trusted older MACE model under e3nn 0.5, CANVAS restores
missing tensor-product compilation metadata for TorchScript export.
Existing metadata and model weights are preserved. Check the deployed
model against validation frames after fine-tuning.

### Model metadata in runtime preflight

For MACE, the capability record includes the selected head, available heads,
execution precision, checkpoint precision, element coverage and the checkpoint
digest. These fields describe the loaded checkpoint. The MCP model preflight
supports a single evaluation for energy, Cartesian forces and supported
periodic stress. See the [MCP guide](../mcp/README.md) for the request and
execution permissions.

## Register a Python potential

Register a trusted implementation in each process before it is used.

```python
from canvas.potentials import get_potential, register_potential
from canvas.potentials.empirical import LennardJonesPotential

register_potential("example_pair", LennardJonesPotential)
pair = get_potential("example_pair", epsilon=0.2, sigma=1.0, cutoff=3.0)
```

Names are case-insensitive. Supply a BasePotential subclass or a zero-argument
loader returning one. A duplicate registration warns before replacing the
previous entry for compatibility. Use a unique name. A lazy loader is
checked when resolved. The Python configuration factory can construct a
registered extension with default constructor arguments. For file-backed
models and custom arguments call `get_potential` explicitly.

Installation alone does not register a backend. Call your registration
function in the worker initializer when using spawned Python processes.
Registration does not extend the built-in CLI or MCP schema, nor does a
manifest import executable plugin code. See the worker check (local archive `benchmark/audit/audit15.yIwjvo/contracts_retest.py`).

## Static VASP

Use `potential_type = vasp` with `vasp_binary`, `incar_file`, `kpoints_file`
and `potcar_file`. Supply local files to [the Si example](../../examples/single_point_Si_vasp/README.md).
Use a right-handed 3D cell, a nonmagnetic self-consistent calculation,
`NSW=0`, `IBRION=-1`, `ISIF=2` and a regular Gamma or Monkhorst-Pack mesh.
The datasets must follow POSCAR species order. Use one CPU thread per rank,
`inference_batch=1`, and an optional positive `vasp_timeout_seconds`.
The default timeout is 1800 seconds. Set both `vasp_mpi_launcher` and
`vasp_mpi_ranks` for a local launcher accepting `-np N`. No shell command
or scheduler is required. The operator must provide all VASP runtime libraries.

`single_point`, `relax`, `eos`, finite-displacement `phonon`, `soec`, `toec` and
`tensile` share the static evaluator. The [Al example](../../examples/soec_Al_vasp/README.md)
uses static stresses for clamped-ion stiffness, extension and simple shear.
The [nonlinear checks](../../examples/nonlinear_Al_vasp/README.md) cover
transverse relaxation, post-peak loading and clamped-ion TOEC.
Keep `IBRION=-1` for CANVAS. Only the separate native reference uses `IBRION=6`.

The cell energy is `e_fr_energy` in eV. The parser returns
forces in the input site order and converts compression-positive kbar
to tensile eV/angstrom cubed. The controller applies `-V * stress` once
to obtain the virial. This backend provides no atomic energy decomposition,
heat current, ZBL mixing or ensemble support.

Each prefix owns a `.vasp.d` directory. Keep the entire directory with its
input files for explicit recovery. The run index binds initial geometry,
task settings and file hashes. Each geometry stores its own immutable
receipt and numbered attempts. Failures keep their logs. A changed input
or damaged successful receipt needs a new prefix. Relaxation replays
the recorded evaluation sequence from the initial geometry to reconstruct
the deterministic solver state. A different trajectory stops recovery.
There is no portable binary optimizer or electronic wavefunction checkpoint.

## Trace one electronic calculation

For an existing VASP static directory, run the Si replay (local archive `benchmark/roadmap-20261229/stage-02/agent-c/007-si.py`)
from the project root with Python. It checks a saved two-site structure, its
energy and a stress component, then prints `read_static(...).calculation_record`.
New VASP journal entries also save it in `result.json`. The original XML
INCAR fields, reported settings, sampling and dataset names remain distinct.
Hashes identify staged files when available. A missing hash is unknown.
A grouped POSCAR row maps to a zero-based input site via `solver_to_candidate`.

After `GPWPotential.compute`, read `model.calculation_record` for the last
successful call. A failed call clears it. GPW reports resolved basis and GTH
settings, electronic temperature and sampling. Consult `model.diagnostics`
for solver-specific convergence. Unreported fields stay null. The two energy
references and occupation schemes cannot be mixed without explicit alignment.
VASP compression in kbar becomes tensile eV/Å³ by multiplying the symmetric
tensor by $-0.1/C$, where $C$ is the CANVAS eV/Å³ to GPa conversion.

## Check a property on one model and structure

```python
import numpy as np
from canvas import Structure
from canvas.potentials import get_potential
from canvas.potentials.probes import check_target, probe_target

cell = Structure(np.eye(3)*16, [[0, 0, 0], [3.55, .4, .2]], ["Ar", "Ar"],
                 coords_are_cartesian=True)
model = get_potential("lj", cutoff=7.)
print(check_target(model, cell, "heat_current"))
print(probe_target(model, cell, "hessian", step=1e-4,
                   limits={"force_ev_a": 1e-7, "curvature_ev_a2": 1e-6}))
```

`check_target` checks declarations only. `probe_target` runs the model.
For `single_point` check finite total energy and forces. For `conservative`
compare the largest force component with $-\partial E/\partial x$. The
`hessian` screen compares one diagonal energy curvature with
$-\partial F_x/\partial x$. For `stress` check all six symmetric components
against $V^{-1}\partial E/\partial\epsilon$. For `heat_current` additionally
check site sums against $E$ and $-V\sigma$. This checks prerequisites only.
For `electric`, use float64. The probe runs the shared polarization
verification on every atom and Cartesian component. Compare the dipole
with the negative field derivative of electric enthalpy, Born charges
with both dipole displacement and force field derivatives, and the
field derivative of polarization with the clamped dielectric tensor.
Open cells use dipole polarizability in e Å²/V. To set absolute gates,
include `force_ev_a`, `dipole_e_a`, `displacement_born_e`, `field_born_e`
and either `field_dielectric` or `field_polarizability_e_a2_v`.
Numerical work grows with atom count. Start with a small cell.

The centered difference step defaults to 0.0001 in Å, dimensionless
engineering strain, or V/Å. Use small nonsymmetric structures and test step
sensitivity. Only caller-supplied absolute limits assign pass or fail.
The result records the model file hashes, head, device, precision and
observed output dtypes. `precision_difference` compares energy, forces and
available stress on matching records. A measured result on one structure
cannot certify a material domain or replace transport validation.

### Additive terms and cutoff checks

For a `ZBLPotential`, call `model.components(structure)` for independent
`base` and `zbl` tuples in eV, eV/Å and eV/Å³. A missing response from
the base remains unavailable in the total. Use
`canvas.potentials.probes.cutoff_probe(model, ["Si","Si"], 2.4, step=1e-5, cell_length=16.)`
to compare both one-sided forces with derivatives of the pair energy.
Choose a cell large enough to isolate the pair and repeat with a smaller
step. An energy shift alone leaves a force jump at the LJ cutoff.

### Fixed-charge bulk Ewald sum

`canvas.potentials.empirical.ionic.IonicPotential` accepts species charges
in elementary-charge units, a source string, Ewald splitting parameter
`alpha_inv_a` and cutoffs `real_a` and `reciprocal_inv_a`.
It requires neutral, fully periodic cells. The outer boundary is conducting.
An optional short-range model must exclude electrostatics. The direct and
reciprocal sums are intended for small-cell reference calculations.
Verify both cutoffs at more than one alpha. Inspect `components` for the
real, reciprocal, self and optional short-range parts.

### Quantum ESPRESSO output audit

`canvas.potentials.dft.qe_audit.audit_scf(text)` inspects a single
converged PWSCF segment with ordered forces. Values remain in native
Ry, Ry/bohr and compression-positive Ry/bohr³. Missing pseudopotential
paths, occupations and incomplete job markers remain visible. The
reader has no executable launcher or automatic energy-reference mapping.

## CPU force kernels

The [OpenMP settings](../core/README.md#native-openmp-kernels) apply to
nonperiodic LJ clusters and selected empirical kernels. With $s=\sigma/r$,
each unordered LJ pair adds $4\epsilon(s^{12}-s^6)-U(r_c)$ in eV and
opposite forces in eV/Å. Fixed triangular strips own private force arrays
(up to 64 MiB total) and merge in strip order. Within the original rounding
guard, NumPy decides cutoff and overlap membership. Periodic LJ retains its
image enumeration. Buffered empirical neighbors refresh Cartesian image
vectors only while the original skin and cell checks hold.

EAM uses the same Hermite tables for values and slopes. SW and Tersoff
accumulate angular derivatives by directed bond in stable order. Set
`OMP_WAIT_POLICY=PASSIVE` before startup for the threaded angular path.
Validation uses synthetic tables and LAMMPS forces and stresses. No accuracy
claim for a fitted material follows from this comparison.
