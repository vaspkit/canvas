# Monolayer GeSe · 90° ferroelastic switching

Calculate the zero-stress barrier between two orthogonal variants of a
four-atom GeSe monolayer with climbing-image solid-state NEB. Both the
Ge–Se relative displacement and the in-plane lattice can change.

![Calculated path with the published DFT barrier](barrier.png)

[Vector PDF](barrier.pdf) · Five-image trajectory (local archive `benchmark/ssneb-GeSe/example.IJAYOu6P/ini/gese_trajectory.extxyz`) · Transition state (local archive `benchmark/ssneb-GeSe/example.IJAYOu6P/ini/gese_ts_poscar.vasp`)

## Run one route

Use CANVAS with SSNEB support and MACE installed. Place the trusted
[MACE-MH-1 checkpoint](https://github.com/ACEsuit/mace-foundations/releases/download/mace_mh_1/mace-mh-1.model)
at `models/mace-mh-1.model` under the repository root. The example does
not download a model. Verify its SHA-256 against the tested file.

```text
a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47
```

From the repository root, enter the example folder and choose one command.

```sh
cd examples/neb_GeSe
canvas --run task.in
# Equivalent alternatives
canvas --run task.json
python run.py
```

All three routes use the same output names. To keep separate runs,
copy this folder into separate sibling directories under `examples/`.
Keep the two-level relative path to the model. Append `--validate-only`
to either CLI command to check inputs before launching.

The structures are relaxed with the same model and head. Preserve atom
order and the nearest periodic correspondence in POSCAR_IS and POSCAR_FS.
The two variants exchange the long and short axes. The 18 Å cell height
stays fixed. The POSCAR files rely on `lattice_dim = '2D'` for periodicity.

## Inspect the calculation

The calculations used the omat_pbe head, CPU float64, one thread,
linear initialization, three interior images and zero applied pressure.
Check for CONVERGED in `gese_report.txt`. The three runs converged after
91 steps. The peak is image 2, counting from zero. The maximum projected
atomic force was 8.92 × 10⁻⁵ eV/Å (limit 10⁻⁴), and the maximum cell
residual was 0.000807 N/m (limit 0.001).

| Image | a (Å) | b (Å) | Relative energy (meV/cell) |
|---:|---:|---:|---:|
| 0 | 4.56027 | 3.83974 | 0.000000 |
| 1 | 4.28837 | 3.97486 | 16.968511 |
| 2 | 4.10254 | 4.10243 | 57.230248 |
| 3 | 3.97722 | 4.28782 | 17.714500 |
| 4 | 3.83974 | 4.56027 | −0.000003 |

CANVAS writes `gese_mep.pdf` automatically. Run `python plot_barrier.py`
in the output folder to regenerate the comparison PDF and PNG from
`gese_cell.dat`, `gese_mep.dat` and `reference.json` without running MACE.
The script replaces the two comparison figures. The blue points are the
calculated images. The interpolating curve is a visual guide. The barrier
is 1000 times the peak minus initial enthalpy in eV per cell. At zero
pressure the enthalpy and energy differences coincide.

## Literature comparison

Wu and Qian, [Two-dimensional multiferroics in monolayer group IV monochalcogenides](https://doi.org/10.1088/2053-1583/4/1/015042).
See [Fig. 2 and supplementary Tables S1 and S4](https://arxiv.org/pdf/1606.04522).
The horizontal line represents the reported DFT barrier only. Table S5
concerns a different, fixed-cell ferroelectric path.

| Observable | MACE-MH-1 | Published DFT | Relative deviation |
|---|---:|---:|---:|
| Initial a (Å) | 4.56027 | 4.26 | +7.05% |
| Initial b (Å) | 3.83974 | 3.98 | −3.52% |
| Forward barrier (meV per four-atom cell) | 57.230248 | 19.23 | +197.61% |

The model reproduces the axis exchange and predicts a much higher
barrier. An independent same-model saddle search (local archive `benchmark/ssneb-GeSe/run.SBZYxELf/README.md`)
gave 57.230234 meV/cell. Treat the result as a solver example. No
image-count convergence study or experimental comparison is implied.

Three-route checks and raw outputs (local archive `benchmark/ssneb-GeSe/example.IJAYOu6P/README.md`) · [SSNEB conventions](../../src/neb/README.md#solid-state-neb)

## Optional saddle verification

Keep the supplied domain correspondence. To repeat the
stationarity and curvature check (local archive `benchmark/ssneb-GeSe/checks.E4zQO3io/README.md`),
add the following settings to the existing `[neb]` section in a fresh
copy of this example. Equivalent JSON and Python options use the same keys.

```ini
auto_relax = true
check_endpoints = true
check_initial_path = true
check_saddle = true
vib_step_size = 0.0001
```

Inspect `gese_curvature.json`. The four-atom cell has nine internal and
three in-plane strain coordinates after removing rigid translations.
The check therefore adds 72 finite-displacement evaluations. The
expected negative counts are 0, 1 and 0 at the two minima and intervening
saddle, respectively. No phonon frequency is inferred from strain curvature.
