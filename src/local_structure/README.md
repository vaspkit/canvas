# Local atomic environments

Run `canvas --run task.in` from a fresh copy of the
[Cu Σ5 example](../../examples/microstructure/README.md). The example
uses the optional OVITO Python package for grain and Voronoi analysis.
For a native single-structure calculation with an existing POSCAR
use this minimal input.

```ini
[system]
task_type = local_structure
input_structure = POSCAR

[local_structure]
neighbor_cutoff = 4.0
neighbor_count = 12
adaptive_cna = true
output_prefix = sample
```

Read `sample_local_structure.json`. `counts` summarizes CNA labels and
`sites` contains one record per input atom. Python callers use
`canvas.local_structure.analyze_structure(structure, params)` to obtain
the same dictionary. The calculation needs no interatomic potential.

![Local coordination — Geometry, Periodic neighbors, Local order, Site descriptors](figures/local_structure.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    A[Current coordinates and periodic cell] --> B[Image-resolved neighbors]
    B --> C[Coordination, fixed CNA, CSP and bond order]
    B --> D[Complete nearest shells for adaptive CNA]
    A --> E[Optional OVITO PTM and Voronoi]
    E --> G[Grain segmentation and orientations]
    R[Reference cell and sites] --> F[Fit reference bonds to current bonds]
    A --> F
    F --> S[Green strain and D2min]
    C --> J[Site JSON and optional separate plots]
    D --> J
    B --> K[Optional element subset and connected components]
    K --> J
    E --> L[FCC planar faults]
    L --> J
    A --> X[Optional DXA snapshot and ExtXYZ series]
    X --> Y[Line geometry, nodes and frame statistics]
    Y --> J
    A --> M[Map to aligned WS reference sites]
    M --> J
    G --> J
    E --> J
    S --> J
```

</details>

## Coordination and order

Distances are in Å. Lattice vectors are rows of $H$. Count every periodic
image $D_{ijS}=x_j-x_i+SH$ with $|D_{ijS}|<r_c$ except the central
self. `neighbor_cutoff` sets $r_c$ (default 4 Å). `neighbor_details=true`
adds counts by species and a distance-sorted bond list. Each bond contains
a one-based site index, integer image and distance. Images refer to the
coordinates held by CANVAS after reading the file. POSCAR coordinates
are wrapped on input.

`adaptive_cna=false` uses the fixed shell radius for both central and
neighbor bonds. Adaptive CNA (default) completes the nearest 12 or 14
images even when the coordination cutoff is short. For close packing
the bond threshold is $(1+\sqrt{2})/2$ times the mean first 12 distances.
For BCC use the first 14 distances after scaling the nearest eight by
$2/\sqrt{3}$. The CNA signatures are 12×421 for FCC, 6×421 and 6×422 for
HCP, 12×555 for ICO and 8×666 plus 6×444 for BCC. Other covers unmatched
environments. A small coordination count may coexist with a complete
adaptive classification. See [OVITO CNA](https://www.ovito.org/manual/reference/pipelines/modifiers/common_neighbor_analysis.html).

For the nearest `neighbor_count` bonds within $r_c$ (even $n$, default 12),
`csp_a2` sums the smallest $n/2$ values of $|D_i+D_j|^2$ over distinct
pairs in Å². Local `q4` and `q6` use normalized spherical harmonics,

$$
q_l=\sqrt{\frac{4\pi}{2l+1}\sum_m
  \left|\frac{1}{n}\sum_{j=1}^{n} Y_{lm}(\hat D_j)\right|^2}.
$$

Fewer than `neighbor_count` bonds yield nulls. For equal distances, the
input site index and then the integer image $(S_x,S_y,S_z)$ determine
the order. Distinct distances remain distinct, even when very close.
If the chosen count cuts through an equal-distance shell, the selected
subset can depend on site numbering and has no unique physical meaning.
Prefer complete shells such as 12 neighbors for FCC and 14 for BCC.
See [LAMMPS orientational order](https://docs.lammps.org/compute_orientorder_atom.html).

## Local strain and nonaffine motion

![Local strain — Reference cell, Current cell, Matched bonds, Local transform, Site response](figures/local_structure_strain.svg)

Set `reference_structure = reference.vasp` for a reference POSCAR or
single-frame ExtXYZ with the same elements in the same order. A POSCAR
inherits the current periodic axes. ExtXYZ must specify matching PBC.
Preserve the cell basis, orientation convention and the identity of each
site. An exchange of identical species cannot be detected from symbols.

Build all reference bonds $X$ inside $r_c$. For reference cell $H_0$
and current cell $H$, set $A=H_0^{-1}H$ and $u_i=x_i-x_i^0 A$.
The matched row bond is $Y=XA+\mathrm{MIC}_H(u_j-u_i)$. This preserves
the reference image under a cell change. Use nearby frames if relative
nonaffine motion can exceed the minimum-image range.

$$
F=\arg\min_F\|Y-XF^T\|_F^2,\quad
D^2_{\min}=\|Y-XF^T\|_F^2,\quad
E=\tfrac12(F^TF-I).
$$

`deformation_gradient` and `strain` are 3 × 3 Cartesian matrices.
`d2min_a2` is the residual sum in Å² without division by neighbor count.
`hydrostatic_strain` is $p=\mathrm{tr}(E)/3$ and `shear_strain` is
$\|E-pI\|_F/\sqrt{2}$. Strains are dimensionless. Report the reference
neighbor count and fit rank. A rank below three gives nulls and increments
`invalid_fits`. Three independent bonds alone leave no redundant
observations to measure nonaffinity. Use the existing MD
`compute_nonaffine_d2min` with explicit Cartesian axes for in-plane fits.
See [OVITO atomic strain](https://www.ovito.org/manual/reference/pipelines/modifiers/atomic_strain.html).

## Optional OVITO calculations

Install OVITO in the executing Python environment. The following switches
default to false and import the backend only when requested.

- `calculate_ptm` enables the available templates including diamond.
  `ptm_rmsd_cutoff` defaults to 0.1. Report the template, dimensionless
  RMSD, fitted interatomic distance in Å and quaternion `orientation_xyzw`.
  Unclassified sites have null fit properties.
- `calculate_voronoi` requires three periodic axes. Return volume in Å³,
  cavity radius in Å, face count and the backend Voronoi index. Entry
  $k-1$ counts faces with $k$ edges. The face count is distinct from
  radial coordination. Check that volumes sum to the cell volume.
- `calculate_grains` enables orientation-resolved PTM and automatic graph
  clustering. Set `min_grain_size` (default 100) in atoms. Orphan adoption
  is off. CANVAS always uses IDs starting at 1 and reserves 0 for
  unassigned sites. `grains` stores sizes, phases and mean quaternions.
  `unassigned` counts unassigned sites. A system smaller than the minimum
  yields an empty table. Use a sufficiently large cell for segmentation.
  Labels are local to a frame. Reduce rotations by crystal symmetry when
  comparing orientations. Unassigned sites alone do not define a boundary.

See [PTM](https://www.ovito.org/manual/reference/pipelines/modifiers/polyhedral_template_matching.html)
and [grain segmentation](https://www.ovito.org/manual/reference/pipelines/modifiers/grain_segmentation.html).

Set `auto_plot=true` in the task to generate separate scalar site profiles
and a grain population chart. The task defaults to JSON only. Missing
samples are omitted. The shared plot configuration controls style and
format (PDF by default). See the validation report (local archive `benchmark/phase6a_20261213/README.md`).

## Populations and crystal defects

Run the [Cu example](../../examples/microstructure_b/README.md) to
combine the following independent options. All are off by default.

- With grain segmentation, `grain_sizes` records the count of grains
  containing exactly n assigned atoms. Zero IDs are excluded.
- `calculate_clusters=true` labels connected components in the periodic
  neighbor graph at `neighbor_cutoff` (Å). Optional `cluster_element=Cu`
  enables clustering on Cu alone. Excluded sites receive ID zero.
  Repeated image edges do not increase population. Components include
  isolated atoms and are ordered by decreasing size, then first site.
  Inspect `cluster_id`, `clusters` and `cluster_sizes`. A fully connected
  crystal can contain several grains in a single component.
- `ws_reference=reference.vasp` accepts aligned POSCAR or ExtXYZ sites.
  Use the same origin, cell basis convention and periodic axes. Remove
  rigid drift first. For row cells, map current Cartesian coordinates
  to the reference as $x'=x H^{-1} H_0$. Assign each atom to the nearest
  periodic reference site in this metric. Distinct sites tied within
  1e-10 Å cause an error. Atom order and population may differ. Use
  `reference_structure` separately only for ordered strain fits.
  `ws_site` is one-based and `ws_distance_a` is in reference Å.
  For occupancy $n_i$, vacancies count empty sites and interstitials
  count $\sum_i\max(n_i-1,0)$. Their difference (interstitials minus
  vacancies) equals the atom count change. The `wigner_seitz.sites`
  table includes species counts. Substitutions count singly occupied
  sites with a changed element. A single snapshot cannot establish
  persistent defects or identify a unique excess atom on a crowded site.
- `calculate_faults=true` enables OVITO PTM and FCC planar fault analysis.
  Use an FCC host. Read `fault_counts` and per-atom `fault_type`
  (0 non-HCP, 1 indeterminate HCP-like, 2 intrinsic stacking fault,
  3 coherent twin boundary, 4 multilayer stacking fault). These are
  atom counts. Non-HCP includes unclassified environments. Inspect
  PTM and RMSD before interpreting disordered regions.
  See paired examples (local archive `benchmark/phase6b_20261213/README.md`).

## Dislocation lines and network evolution

Start with the [BCC Fe example](../../examples/dislocations/README.md).
Set `calculate_dxa=true` and choose the host `dxa_lattice` explicitly.
Supported OVITO templates are FCC (default), BCC, HCP, CubicDiamond and
HexagonalDiamond. This optional feature requires OVITO with network
connectors (3.10.2 or later, tested with 3.12.0). Use an ordered host
with sufficiently large crystalline regions. A zero length alone cannot
distinguish a perfect crystal from failed recognition of a disordered host.

The [OVITO DXA modifier](https://www.ovito.org/manual/reference/pipelines/modifiers/dislocation_analysis.html)
constructs the network with its default circuit and line processing settings.
Read `dxa.lines` for frame-local backend IDs, unwrapped vertices in Å,
crystal Burgers components and spatial Burgers vectors in Å.
Reversing a line sense changes the signed Burgers convention.
Each entry in `nodes` lists incident [line ID, head or tail] pairs.
A loop can supply both endpoints. Only nodes of degree three or more
contribute to `junction_count`. Use `periodic_line` to distinguish
periodically spanning lines from finite loops.

Sum polyline lengths $L=\sum_i\sum_j |x_{i,j+1}-x_{i,j}|$ in Å without
wrapping vertices. The field `family_lengths_a` groups lengths by DXA
Burgers family. For full periodicity, `density_m2` is
$\rho=10^{20} L/|\det H|$ in inverse square meters with cell rows in Å.
Open boundaries yield null density because the material volume is ambiguous.

Optional `dxa_trajectory=frames.extxyz` enables DXA and adds `dxa.frames`
in file order. Supply matching composition and periodicity, consistent atom
order within the series, and a cell per frame. The input snapshot remains
separate. Frame identifiers and optional raw time values retain source units.
Compare network statistics across frames. Line IDs carry no identity across
frames. No velocities or reaction events are inferred. Coordinates are read one frame at a time. Keep the default
`dxa_frame_geometry=true` to retain per-frame line vertices and nodes.
Set `dxa_frame_geometry=false` to omit these two arrays from trajectory
frames while retaining the static network and all frame statistics.
Memory still grows with the retained results. See the
comparison and memory measurements (local archive `benchmark/phase6d_20261213/README.md`).
With `auto_plot=true`, the nonempty static network and separate series
for length, junctions and available density are saved as independent plots.
See paired checks (local archive `benchmark/phase6c_20261213/README.md`).

## Identity across frames

Call `canvas.local_structure.populations.track_groups(frames, cell, pbc)`
with one list per frame. Each group provides persistent `atom_ids` and
a periodicity-aware Cartesian `center_a`. Unique overlap carries the
identity forward even if rows are permuted. New groups record nucleation,
retired groups record annihilation, and mergers and splits create new IDs
with parent links. A minimum-image center step records boundary crossings.
This requires resolved motion and nonoverlapping groups with trusted
membership. Line tracking needs stable core memberships supplied upstream.
