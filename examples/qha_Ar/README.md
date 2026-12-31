# A small FCC argon QHA comparison

This example exercises volume sampling, fitting and pressure-domain checks.
It uses a one-site periodic [primitive cell](initial.extxyz) with a
Lennard–Jones pair potential. The parameters are ε = 0.01032 eV,
σ = 3.405 Å and cutoff = 4.9 Å. Treat this as an algorithm comparison.
The chosen cutoff and mesh do not establish experimental accuracy.

## Reproduce

From this directory use a new output directory for each run.

~~~sh
python run.py --check
python run.py --output-dir ../../benchmark/example_outputs/qha_Ar/first
~~~

The shared checkout adapter checks [task.json](task.json) against
[task.in](task.in). For installed packages, use case `qha_Ar` in the
[paired launcher](../entry_points/README.md). In the recorded mesh scan
the same inputs have ID `qha_Ar/mesh4`. This ID is used for replay only.

Seven fixed-shape volumes span a fractional volume range of ±0.13.
The displacement amplitude is 0.002 Å in a 2 × 2 × 2 supercell. The
4 × 4 × 4 mesh shift is (0.25, 0.25, 0.25) in mesh steps. Gaussian
broadening is 0.07 THz. BM3 fits the total Helmholtz free energy F(V,T).
The bulk modulus follows from V times the second volume derivative at
the minimum. The pressure query minimizes F + PV on the stable branch.

## Read the results

The zero-pressure values below use the single-atom reference cell.

| T (K) | Volume (Å³) | Isothermal modulus (GPa) | Cv (J/mol-atom/K) | Cp (J/mol-atom/K) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 41.211673 | 1.631788 | 0 | 0 |
| 15 | 41.451601 | 1.501098 | 12.899272 | 13.606434 |
| 30 | 42.606517 | 1.078537 | 21.340061 | 26.624509 |

At 0.1 GPa the sampled interval admits a stable root. At 99 GPa it does
not. Expect `no_stable_sampled_root` with missing physical quantities at
each temperature. A number extrapolated outside this interval would fail
the check. At zero temperature the ratio involving zero Cv is undefined.

The comparison (external reference `../canvas++/runs/global-parity/r6/checks/framework/replay02/comparison.json`)
checks API, CLI flags, INI, JSON and MCP on Python and C++. All ten
matched within their observable-specific tolerances. The largest Cp
difference on the pressure branch was 4.043e-7 J/mol-atom/K or less.
The mesh scan (external reference `../canvas++/runs/global-parity/r6/checks/qham01.json`)
checks each mesh independently. Agreement at one sampling density does
not establish mesh convergence.
