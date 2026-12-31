# Composition-conserving phase stability

Use `canvas.phase.phase_diagram(phases, pressure_gpa=0.0)` in memory or
`run_phase(params)` for files. No structure or potential is needed.

```ini
[system]
task_type = phase
[phase]
phases = [{"name":"Al","composition":{"Al":1},"energy_ev":-3},{"name":"Ni","composition":{"Ni":1},"energy_ev":-4},{"name":"AlNi","composition":{"Al":1,"Ni":1},"energy_ev":-8}]
pressure_gpa = 0
output_prefix = demo
```

![Phase stability — Phase energies, Atomic basis, Lowest mixture, Stability](figures/phase.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Cell totals] --> B[Atomic fractions and enthalpies]
    B --> C[Lowest pure references]
    C --> D[Balanced mixture minimization]
    D --> E[Formation energies and hull distances]
```

</details>

The data above are illustrative. All entries need consistent energy zeros,
chemical conditions and cell counts. For nonzero pressure supply positive
`volume_a3` per cell and structures equilibrated at that pressure.
$h_i=(E_i+P V_i/160.21766)/N_i$ in eV/atom for GPa and Å³.
$\Delta h_i=h_i-x_i\cdot\mu$ uses the lowest supplied pure enthalpy for
each element. Missing pure references are errors. Minimize
$\sum_j w_j\Delta h_j$ subject to $\sum_j w_j x_j=x_i$ and $w_j\ge0$.
The reported decomposition coefficients are atomic fractions. Equal-energy
solutions need not have unique decompositions. A phase within 1e-8 eV/atom
of the lower envelope is on the hull, including coplanar points.

`*_phase.json` includes the references, decompositions and hull distances.
The binary PDF shows the lower envelope. Ternary colors encode distance
above hull. All stability statements are conditional on the supplied
competitors. This task does not minimize volume or add entropy.

The fixed Al–Cu validation (local archive `benchmark/p1_20261213/hull.json`)
compares CANVAS with LAMMPS energies and ASE decomposition. Each array
lists enthalpy, formation enthalpy and distance above the supplied hull
in eV/atom at zero pressure. The expanded cell checks a positive distance.

## Pressure series and balanced products

Set `pressure_grid_gpa = [0, 5, 10]` in the phase section for additional
fixed-volume comparisons. For a cell of N atoms at pressure P in GPa,
h = (E + P V / 160.21766208) / N in eV/atom with E in eV and V in Å³.
At each target composition c, minimize sum(w_j h_j) subject to
sum(w_j c_j) = c, sum(w_j) = 1 and nonnegative weights, using atomic
fractions. The hull distance is max(0, h - h_min). The on-hull tolerance
is 1e-8 eV/atom. The metastable list includes off-hull entries up to
`metastable_limit_ev_atom` (default 0.05). For a target containing N atoms,
`formula_units` reports w_j N / N_j units of the supplied product j.

`fixed_volume_crossings` compares same-composition branches on the lower
envelope in the selected interval. For per-atom energies e and volumes v,
P = 160.21766208 (e₂ - e₁)/(v₁ - v₂) when the volumes differ. A transition
pressure requires pressure-dependent relaxation and adequate competing
structures. A static crossing alone cannot establish one.

## Relaxed-volume phase equilibrium

From [examples/phase_pt](../../examples/phase_pt/) run `canvas --run task.in`.
Read the grid and transitions from `sample_phase.json`. Python callers use
the existing `run_phase(params)`. The static `phases` path is unchanged.

![Thermal phase stability — Temperature grid, Convex spline, Gibbs hull, Stable mixtures](figures/phase_2.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Stable F versus V at each T] --> B[Convex spline]
    B --> C[Minimize F plus PV]
    C --> D[Atomic Gibbs hull]
    D --> E[Mixture fractions]
    D --> F[Stable polymorph crossings]
```

</details>

Set `thermal_phases` instead of `phases`. Each entry has a unique name,
integer composition, at least four increasing positive `volumes_a3` and
a `free_energies_ev` matrix with one row per `temperatures_k` and one
column per volume. Energies and volumes must refer to the specified cell.
Include elemental references. Use finite stable data with matching
physical contributions. The code cannot infer imaginary modes or missing
thermal terms from numbers alone. Use fully relaxed shapes and internal
positions at each volume if required by the intended interpretation.

Interpolate in V by a cubic spline and in T linearly at fixed V.
For N atoms minimize (F + PV/160.21766208)/N in eV/atom, P in GPa,
V in Å³. Solve F′(V) = −P/160.21766208. The bulk modulus is
160.21766208 V F″(V) in GPa. Nonpositive curvature and boundary minima
are rejected. The pressure set combines `pressure_gpa` (default 0)
and `pressure_grid_gpa`. The grid uses all supplied temperatures.

To obtain discrete equilibrium mixtures set, for example,
`target_composition = [{"Al":2,"Cu":2,"Ni":1}]`. Linear programming
minimizes Σw_i G_i per atom at fixed overall atomic fractions. Weights
are atom fractions, not phase volume fractions. A degenerate optimum
may have several valid decompositions. A finite list of stoichiometries
cannot establish continuous solubility limits.

Crossings compare equal compositions only and require both phases on
the competing hull. Pressure root brackets are split at equal-volume
extrema of the Gibbs difference. Temperature roots require a sign
change across sampled temperatures. Refine temperature spacing for
reentrant phases. Boundary ties, tangencies and continuous transitions
are not reported as first-order switches. Volume change is the value
after minus before the switch along the increasing scan axis.

## Relaxed pressure crossings

![Pressure-induced transition — Crystal pair, Relaxed cells, Enthalpy gap, Transition pressure](figures/phase_3.svg)

Run the [atomistic pressure task](../../examples/atomistic/pressure/)
with the LAMMPS Si.sw file beside POSCAR. Use `canvas --run task.in`
and inspect `sample_atomistic.json`. The first phase comes from POSCAR.
The single `second_phase` mapping supplies row lattice vectors in Å,
ordered elements and fractional coordinates. The cells must be periodic
in 3D and have the same atomic fractions. Use the same potential.

At each trial pressure P in GPa, including every Brent root iteration,
[Relax](../relax/README.md) optimizes all six strain components and
internal coordinates from each supplied starting cell, with no symmetry
projection. The objective per atom is
\(h=(E+PV/160.21766208)/N\) for E in eV and V in Å³. Positive P means
compression. Inspect `grid` and `crossings` for residuals, geometries,
second minus first Δh and ΔV. A failed relaxation stops the calculation.
The scan targets first-order sign changes with a volume discontinuity.
Check phase identity after relaxation. Coarse pressure grids can miss
multiple roots. A stationary structure does not imply dynamical stability.
The [atomistic guide](../atomistic/README.md) lists all tolerances.

## Continuous binary solutions

In [solution](../../examples/atomistic/solution/) run `canvas --run task.json`.
Read `sample_phase.json`, or pass the phase section to `run_phase`.
Supply increasing positive `temperatures_k`, overall `solute_fractions`
in [0,1] and `solution_ev_atom = [L0, L1]` with L1 optional. These
are fixed-pressure model parameters in eV/atom. Do not mix this model
with the discrete phase tables. For solute atomic fraction x,

\[
g=k_BT[x\ln x+(1-x)\ln(1-x)]+x(1-x)[L_0+L_1(1-2x)] .
\]

Pure-component linear terms cancel from the construction. The spinodal
solves \(g''=0\). Maximize \(-x(1-x)g''_{ex}/k_B\) for the critical
temperature. Below it solve \(g'(a)=g'(b)=\mu\) and
\(g(b)-g(a)=\mu(b-a)\) using the two outer stable branches.
For \(a<x<b\) the solute-rich fraction is \((x-a)/(b-a)\).
Read the binodal, spinodal, phase fractions, homogeneous and equilibrium
mixing energies. The unstable flag describes local negative curvature.
A homogeneous state between binodal and spinodal is metastable.
The implementation covers a single regular or first-order subregular
solution. Very small solubilities can exceed floating-point resolution.

![Binary phase separation — Binary alloy, Free energy, Common tangent, Phase fractions](figures/phase_3_binary.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Crystal pair] --> B[Relax H at each P]
    B --> C[Bracket equal enthalpy]
    D[Binary interactions and T] --> E[Spinodal and common tangent]
    E --> F[Lever rule]
```

</details>

[Regular solution examples](https://www.phase-trans.msm.cam.ac.uk/2003/C9.examples.pdf)
and LAMMPS, SciPy and pycalphad checks (local archive `benchmark/phase4a_20261213/README.md`).

### Fixed-temperature mixtures

`canvas.phase.competition.composition_equilibrium(phases, target, missing_phases=[], reservoir="Li")`
takes the same phase list as `phase_diagram` with energies per listed
formula unit and arbitrary positive target amounts. At nonzero temperature
supply compatible free energies for every phase. The dual LP bounds one
chemical potential supporting the equilibrium mixture. An explicit list
of missing phase names suppresses that interval. The code cannot determine
whether a user-supplied list is complete.

### Balanced precursor combinations

`canvas.phase.competition.precursor_routes(target, precursors, byproducts=[gas])`
enumerates independent one-step balances for one product formula unit.
Each phase supplies a name, a composition dictionary and `gibbs_ev` per
formula at matching conditions. Positive coefficients denote reactants.
Missing gas energies leave the route unranked. The thermodynamic ranking
does not predict rates or yields.


## Continuous ternary solution

The registered analysis tool and Python function
`canvas.phase.ternary.ternary_solution(target, temperature_k, interaction_ev_atom)`
accept normalized fractions in A, B, C order and pair energies in AB, AC,
BC order. The single regular-solution surface is relative to pure end members.

A coarse composition mesh initializes a continuous chemical-potential and
material-balance solve. The returned `phase_compositions` are the contact
points, `phase_fractions` are molar weights and `mu_ev` gives partial molar
energies. An adaptive triangular subdivision certifies that the supporting
plane lies below the free-energy surface to 1e-10 eV/atom. The search can
fail near degeneracies or when the initial mesh misses a narrow feature.
Uncertified results raise an exception. Exact binary edges use the existing
binary solver and omit the absent component's chemical potential.

Example with no input contact compositions

```python
import math
from canvas.phase.ternary import ternary_solution

pair = 8.617333262e-5 * 400 * math.log(8) / .7
result = ternary_solution([.289, .254, .457], 400, [pair]*3)
print(result["phase_fractions"])  # approximately 0.27, 0.22, 0.51
```
