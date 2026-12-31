# Neutral point defects

Use **defect** to construct symmetry-distinct defects, compare fixed-cell
energies and follow a vacancy hop. The input lattice defines the strain.
Choose the lattice and a potential appropriate to all elements and local
environments before running a calculation. No electronic charge reservoir,
potential alignment or charged-cell correction is available.

For site-to-site energy differences and substitutional solute binding to a
vacancy, use [segregation](../segregation/README.md). Both tasks share the
fixed-cell optimizer and the positive-for-attraction binding convention.
The optional recovery of free EAM substitutions runs only in segregation.
Point-defect calculations still require the original force convergence.

## Workflow

![Formation and binding energies — Combine perfect, isolated and cluster cell totals for binding. Use the appropriate reservoir reference for formation.](figures/defect.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    A["Python · task.in · task.json"] --> B["Validate parameters and build the supercell"]
    B --> C["Evaluate the perfect cell at fixed lattice"]
    C --> D["Reduce candidate sites and pairs by symmetry"]
    D --> E{"Reservoirs defined or exchange cancels?"}
    E -->|No| X["Stop and report the missing reference"]
    E -->|Yes| F["Save the initial defect and evaluate its energy"]
    F --> G{"Static run or converged relaxation?"}
    G -->|No| Y["Stop without ranking an unconverged result"]
    G -->|Yes| H["Compute neutral formation energy"]
    H --> I{"Defect family"}
    I -->|Complex| J["Evaluate isolated defects and compute binding"]
    I -->|Vacancy hop| K["Relax the other endpoint and verify atom mapping"]
    K --> L["IDPP path and climbing-image NEB"]
    L --> M{"Climbing image converged?"}
    M -->|No| Y
    M -->|Yes| N["Forward and reverse barriers"]
    I -->|Single defect| O["Collect applicable stress and thermal estimates"]
    J --> O
    N --> O
    O --> P{"More representatives?"}
    P -->|Yes| E
    P -->|No| Q["Rank by formation energy and save report, JSON and figures"]
    classDef input fill:#e1edff,stroke:#2862a9,color:#143d72
    classDef energy fill:#e2f5ed,stroke:#19815e,color:#10513f
    classDef stop fill:#ffe9e7,stroke:#bd4a3a,color:#842e21
    classDef path fill:#eee8ff,stroke:#7954be,color:#4a2c87
    class A,B,C,D input
    class H,J,O,Q energy
    class X,Y stop
    class K,L,N path
```

</details>

## Quick start

The [worked example](../../examples/defect/README.md) includes an FCC Al POSCAR,
two manifests and the independent comparison scripts. Set the EAM path in each
manifest to the same local Zhou table. Run from the example directory with a
CANVAS installation containing this package.

```bash
python -m canvas.defect --template defect
python -m canvas.defect --run task.json --validate-only
python -m canvas.defect --run task.in
python -m canvas.defect --run task.json
```

For a single vacancy use this INI file. The potential path is relative to the
manifest. Use a different output prefix for each run.

```ini
[system]
task_type = defect
input_structure = POSCAR

[potential]
potential_type = eam
potential_file = Al_zhou.eam.alloy

[defect]
defect_type = vacancy
element = Al
supercell = [3, 3, 3]
force_tol = 0.0001
output_prefix = al_vacancy
```

The Python engine accepts a native structure, a potential and a parameter
dictionary or keyword arguments. Preview sites without loading a potential.

```python
from canvas import DefectEngine, DefectGenerator, EAMPotential, Structure

host = Structure.from_poscar("POSCAR")
params = dict(defect_type="divacancy", supercell=[2, 2, 2], force_tol=1e-4)
generator = DefectGenerator(host, params)
for candidate in generator.generate():
    print(candidate.sites, candidate.multiplicity, candidate.distance)

potential = EAMPotential("Al_zhou.eam.alloy")
result = DefectEngine(host, potential, params, output_prefix="al_pair").run()
best = min(result.candidates, key=lambda row: row["rank"])
print(best["formation_ev"], best["binding_ev"])
```

The preview uses unrelaxed geometry. The engine enumerates on the evaluated
host. Lattice vectors are rows, with Cartesian coordinates $\mathbf r=\mathbf s A$.
Python generator indices are zero-based. **Input site numbers and saved maps
are one-based** in supercell order. Each input atom precedes its translated
copies as a group. Use the saved map when selecting a specific pair.

## Defect families

| defect_type | Construction and scope |
| --- | --- |
| vacancy | Remove one selected host atom. Default family. |
| interstitial | Insert element at periodic 3D Voronoi vertices or a supplied input-cell fractional position. Supply a position for a sheet. |
| substitution | Replace a selected atom with dopant. Equal-species replacements are skipped. |
| antisite | Replace one atom with another host species. This is a single antisite, not an exchange pair. |
| dumbbell | Split a selected atom into two identical atoms about its site along the chosen Cartesian axis. |
| divacancy | Remove an unordered pair. Default search uses the closest eligible shell. |
| cluster | Remove the explicit list of at least two sites. No global cluster search. |
| frenkel | Move a selected atom to the specified interstitial site. Enumerate vacancy sites at fixed insertion position. |
| schottky | Remove one atom of each species from a binary AB crystal. Leave element unset. |
| migration | Move a like-species neighbor into a vacancy. An explicit pair gives the vacant site first, then the moving atom. |

Bulk symmetry uses spglib space-group operations. Sheets use layer operations
with one open axis. Distances use Cartesian minimum images on periodic axes.
Operations act on both pair members together. Constraints or additional site
properties can restrict reduction to the identity. Multiplicity counts only
the selected configurations in this finite cell. Explicit pairs and clusters
count once. A fixed dumbbell axis or insertion site restricts the count.
Automatic void generation supplies trial positions, without guaranteeing
exhaustive coverage of interstitial minima. Check the final structures for
reconstruction, recombination and duplicate relaxed minima.

## Settings

| Parameter | Default | Meaning |
| --- | --- | --- |
| supercell | [1, 1, 1] | Positive integer repeats. Keep open axes at one. Increase the cell if deletion would leave it empty. |
| element, dopant | empty | Host selection or inserted species, and incoming substitution species. Specify the inserted element for compounds. |
| select_atoms | empty | One-based supercell selector, e.g. 1-4. Combined with element for host sites. |
| defect_sites | [] | Explicit pair or vacancy cluster. Omit element and select_atoms when using it. |
| interstitial_site | [] | Three fractional coordinates in the original input cell. |
| dumbbell_axis, split_distance | [1, 1, 0], 1.5 | Cartesian direction and initial full separation in Å. |
| pair_cutoff | 0 | Nearest eligible distance at zero, otherwise maximum separation in Å for enumerated pairs. |
| symmetry_prec | 1e-5 | Symmetry tolerance in Å. |
| chemical_potentials | empty | Comma-separated element=value entries in eV/atom. Python also accepts a dictionary. |
| relax_atoms | true | Fixed-lattice L-BFGS for perfect, defect and isolated cells. False evaluates static structures. |
| force_tol, max_iters | 0.001, 300 | Force tolerance in eV/Å and step cap per relaxation or band. |
| image_count, neb_force_tol | 5, 0.03 | Intermediate images and band force tolerance in eV/Å. |
| stiffness_file | empty | Bulk 6 by 6 engineering stiffness in GPa with optional six compliance rows. |
| temperature_k | 0 | Disable thermal estimates at zero. Positive values request one dilute estimate. |
| output_prefix | canvas | Path stem for results. Shared plotting settings control figure output. |

## Energies and reference choices

All energies below are total eV per cell or defect complex. Let $E_0$ be the
perfect supercell energy, $E_D$ its defective counterpart and
$\Delta n_i=N_{i,D}-N_{i,0}$ the signed atom exchange. With the same potential
and strain for all cells,

$$
E_f(D)=E_D-E_0-\sum_i\Delta n_i\mu_i,\qquad
E_f^v=E_{N-1}^{v}-\frac{N-1}{N}E_N .
$$

The second form uses the default elemental reservoir $\mu=E_N/N$. Negative
formation energies are retained. For a sulfur vacancy, supply the sulfur
chemical potential on the same energy scale as the host. For an A-to-B
substitution supply both reservoirs, unless the host default covers A.
No chemical potential is needed for composition-preserving Frenkel pairs.
An AB Schottky pair without explicit reservoirs assumes
$\mu_A+\mu_B=2E_0/N$. The user must check phase stability and reservoir bounds.

For a complex of $m$ constituents, each isolated energy $E_j$ uses its own
copy of the same supercell. The atom exchange sums to that of the complex.

$$
E_b=\sum_{j=1}^m E_j-E_D-(m-1)E_0,\qquad E_{\rm int}=-E_b .
$$

Positive binding favors association. The distance is the initial minimum-image
separation, or the largest pair separation for a cluster. Periodic interactions
remain in the reference cells. Repeat at increasing size.

## Migration, elastic response and concentration

![Vacancy migration — Vacancy hop, Endpoints, Optimized band, Migration barriers](figures/defect_hops.svg)

Migration requires relaxed unconstrained endpoints. Check that the assigned
host sites remain nearest, interpolate with IDPP and run the existing CI-NEB
engine. With climbing-image energy $E^\ddagger$, the forward and reverse
barriers are $E^\ddagger-E_{\rm initial}$ and $E^\ddagger-E_{\rm final}$.
The formation energy in a hop row refers to its initial vacancy. The band
does not certify a first-order saddle by vibrational analysis.

For bulk tensile-positive stresses in eV/Å³ and cell volume $V$ in Å³,

$$
P_{ij}=-V(\sigma^D_{ij}-\sigma^0_{ij}),\quad
\Omega_{\rm rel}=S_{iikl}P_{kl},\quad
\Omega_f=\Omega_{\rm rel}-\sum_i\Delta n_i\bar V_i .
$$

The symmetric dipole is in eV. Supply a stable stiffness in the same Cartesian
frame and order xx, yy, zz, yz, xz, xy. The inverse engineering compliance
is expanded with shear factors and converted to Å³/eV. Formation volume uses
$V/N$ for a pure host reservoir. For other reservoirs call
**canvas.defect.elastic.formation_volume** with explicit partial atomic
volumes. No bulk response is inferred from vacuum-normalized slab stress.

For a dilute noninteracting population with $g$ enumerated configurations,

$$
F_f=E_f+\Delta F_{\rm vib}-T\Delta S_{\rm extra},\qquad
x\simeq\exp[-F_f/(k_BT)],\qquad \langle n\rangle\simeq gx .
$$

The engine uses $F_f\simeq E_f$ and skips migration populations. Nonpositive
energies give a null fraction. The one-percent flag is a diagnostic only.
Use **formation_free_energy** and **dilute_fraction** from
**canvas.defect.thermodynamics** for externally supplied corrections in eV
and eV/K. Include reservoir contributions consistently. Do not add vibrational
entropy twice. No automatic phonon calculation or interacting population
solver is performed.

## Outputs and validation

- The prefix followed by **_defect_report.txt** gives ranks and persistent IDs.
  **_defects.json** records energies, reference mapping, Cartesian translations
  in Å, multiplicities, distances and applicable response data. An inserted
  atom has a null origin. The candidate list stays in generation order.
- **_defects/** contains perfect.extxyz and numbered directories with initial,
  final and applicable isolated structures or NEB outputs. An error stops
  the run. Partial files may remain. Use fresh prefixes for new calculations.
- **_formation.pdf**, **_binding.pdf**, **_forward.pdf** and **_reverse.pdf**
  appear separately when applicable under the default PDF setting. See the
  [plot settings](../io/PLOT_CONFIG.md). Use DefectPlotter(result).plot(prefix)
  to redraw the candidate plots.

See the benchmark record (local archive `benchmark/defect/README.md`) for FCC Al and Cu
LAMMPS comparisons, finite-size trends, regression checks and remaining gaps.
These tests do not establish quantitative accuracy for other materials.

## Vacancy rates, periodic connectivity and kinetic Monte Carlo

Run [migration_kmc.in](../../examples/defect/migration_kmc.in) from
`examples/defect` with the specified Al EAM file in place.
`canvas --run migration_kmc.in` uses the existing vacancy CI-NEB path.

![Vacancy transport — Use converged barriers and a positive prefactor to construct rates, with complete hop orbits for network analysis and optional KMC.](figures/defect_2.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Symmetry-distinct hops] --> B[Converged CI-NEB barriers]
    B --> C[Directional Arrhenius rates]
    C -->|Complete hop set| D[Expand symmetry orbits]
    D --> E[Periodic winding rank]
    D -.->|Positive rates and requested steps| F[Single-vacancy KMC]
```

</details>

Set `attempt_frequency_thz` and `temperature_k` positive for migration.
A zero prefactor disables this extension. Each directed edge uses
k = 10¹² ν exp(−E_m/k_B T) s⁻¹ for ν in THz. The example value of 10 THz
is an assumption. Rates are conditional on an existing vacancy. They
exclude formation, vibrational free energies and tracer correlations.
The JSON candidate stores both directions. Explicit `defect_sites` gives
one pair only. Automatic enumeration generates `<prefix>_network.json`
with one-based site IDs, degrees and rank of independent lattice
translations around closed graph walks. Rank 0 means a confined component.
Use a larger cell for ambiguous shortest images. Missing jumps outside
the chosen shell or selection can change connectivity.

Set `kmc_steps` positive to sample one continuous-time vacancy trajectory
per connected component with edges. Both `kmc_steps` and `kmc_seed` default
to zero. The first site is the lowest index. Each event draws a waiting
time from an exponential distribution with mean 1/Σk and chooses the
outgoing edge with probability k/Σk. Symmetry-equivalent forward/reverse
rates must agree within relative tolerance 1e-4 and are averaged.
Inspect `<prefix>_kmc_1.dat` for elapsed seconds, one-based site and
unwrapped displacement in Å. Resample the piecewise constant position
on a regular time grid before using a fixed-step MSD estimator. The
vacancy diffusivity differs from atomic tracer diffusivity. Check
equilibration, clock time, independent seeds and rate consistency before
quantitative interpretation.

## Energy terms and externally supplied charged data

`formation_terms` in each saved candidate decomposes the raw energy path
from the perfect cell through unrelaxed and locally relaxed configurations
at fixed lattice. Signed reservoir terms are `-delta_atoms * mu`. A Schottky
formula-unit exchange without individual reservoirs uses the bulk average
per removed atom. The fixed-cell elastic term is zero. To assess a separate
linear stress release, call `canvas.defect.formation.formation_terms`
with the two raw fixed-lattice energies, `boundary="linear_stress_release"`,
an independently justified `elastic_ev` and the resulting direct energy.
Do not apply the release term again to a relaxed-cell energy.

Python functions in `canvas.defect.thermodynamics` take external tables.
`vacancy_series` uses the first supercell as the reference and withholds
differences for changed occupancy, local environment or channel labels.
Compare formation energies, dipoles and barriers separately by shape.

`defect_chemistry` accepts corrected VBM-referenced intercepts in eV,
charge numbers, site densities including degeneracy in cm⁻³, and a
coefficient multiplying kT ln(p/p₀). Supply effective densities of states
at each temperature. The solver assumes dilute populations and Boltzmann
carriers. Inspect the largest fraction, signed charges and residual. No
in-gap root leaves the Fermi level unresolved. `charged_levels` evaluates
external base energies including atomic reservoirs, explicit VBM and CBM,
alignment and a separate image correction. Verify the dielectric tensor
and correction source. Incomplete data leave only the supplied terms.
Neutral interatomic potentials provide no electronic charge-state energies.

## Plotting externally corrected concentrations

**DefectPlotter(None).plot_brouwer(rows, labels, "oxide")** uses the output
of **defect_chemistry**. Supply distinct labels in the same order as the
input defects. The plot separates temperatures and includes electrons
and holes. Gaps represent missing charge-neutral solutions or values
outside the log scale. In the dilute donor limit for a doubly positive
oxygen vacancy, negligible holes imply $n^3(p/p_0)^{1/2}=\mathrm{const}$.
The oxide test (external reference `src/tests/test_kinetic_protocols.py`) checks the resulting
slope of −1/6 over nine pressures.

For a linear elastic stress release call
**canvas.defect.elastic.stress_release_formation**. Pass host and defect
tensile stresses in eV/Å³, engineering-Voigt stiffness in GPa, fixed-cell
energy terms, volume in Å³ and an independent direct comparison energy in eV.
The returned strain uses xx, yy, zz, 2yz, 2xz, 2xy. The solver applies
the release once, including shear, and checks the direct energy cycle.
