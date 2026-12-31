# Nonlinear response of four-site fcc Al

Work in a fresh copy for each calculation. Provide a licensed Al PAW-PBE
`POTCAR` and executable `vasp_std` in the working directory. Activate
CANVAS and load the local VASP dependencies. On the test WSL2 host use
`ulimit -s unlimited` and one thread per MPI rank.

~~~sh
canvas --run free.json --validate-only
canvas --run free.json --result-file result.json --result-data full
~~~

Replace `free.json` in both commands for other paths.

| Input | Observable and constraints |
|---|---|
| `free.json` | [100] extension through 1.5% in 0.5% steps. The y and z lengths relax until both transverse normal stresses are below 0.025 GPa. Transverse strain is relative to the relaxed initial widths. |
| `peak.json` | [100] extension to 60% in 4% steps with fixed lateral lengths. Report the largest sampled Cauchy stress. |
| `drop.json` | Coarse 8% steps to exercise the stress-drop stop and restart. The deliberately large upper bound tests control flow only. |
| `toec.json` | Clamped ions. One ±2% pair and zero for each of 23 Green–Lagrange strain patterns, sharing a single reference evaluation. |

The conventional cell aligns the loading direction with x. No random
noise is applied. The ideal symmetry path may continue into unstable
states. The independent WSL2 checks (local archive `benchmark/vasp/README.md`)
test stability by perturbing alternating atomic planes.

The two tested metallic meshes yield substantially different responses.
These decks test software behavior. Establish the reference lattice,
electronic sampling, smearing, strain window and allowed instabilities
independently before using coefficients as material data.
