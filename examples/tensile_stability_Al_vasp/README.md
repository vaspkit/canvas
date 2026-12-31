# Sampled lattice stability of fcc Al under [100] tension

Use a separate copy of this directory per case. Install CANVAS and set up
your licensed VASP environment. Provide the PAW-PBE Al POTCAR as `POTCAR`
and a local executable or symlink named `vasp_std`. For the WSL2 run we
used VASP 6.6.1, `ulimit -s unlimited`, one thread per rank, and set
`vasp_mpi_launcher` to the absolute path of mpirun and `vasp_mpi_ranks`
to 2 in the potential section. The supplied decks also support a serial run.

~~~sh
canvas --run phonon.json --result-data full --result-file result.json
cat phonon_x_stability.dat
~~~

Run the same command with each other JSON file in its own directory.

| Deck | Input | Check |
|---|---|---|
| off.json | initial.POSCAR | Omitted stability settings. No displacement calls or stability table. |
| phonon.json | initial.POSCAR | Two atoms, doubled along x for the displacements. Sample Gamma and (0.5, 0, 0). |
| gamma.json | doubled.POSCAR | Four atoms. Sample the complete fixed-cell Gamma Hessian. |

The two-site cell has lattice lengths a, a/sqrt(2), a/sqrt(2) with
a = 4.04 Angstrom. Hold the transverse lengths fixed. The four-site
calculation doubles the first length. Its zone center includes both the
in-phase and opposite-phase vibrations of the two copies. Their minimum
frequencies can therefore be checked independently using the four-site
force derivatives. Compare the two-site stress and energy only with off.json.
The same electronic mesh on the doubled cell changes the k-point density.

In the WSL2 results (local archive `benchmark/vasp/results/tensile_stability_Al/comparison.json`)
the lowest Gamma and half-grid frequencies are 4.71 and 3.61 THz at zero
strain and -5.50 and -0.96 THz at 60% strain. Negative values denote imaginary
frequencies. The doubled-cell Gamma minimum follows the lower of the two.
The 2 x 3 x 3 electronic mesh leaves about 13.19 GPa axial stress at zero
strain in the two-site cell. These deliberately coarse endpoints test
detection and folding only. Converge the reference crystal, electronic mesh,
displacement size, loading steps and q sampling before interpreting a critical strain.

## Scan with a strain increment of 0.02

Use [step02.json](step02.json) in a fresh directory with the same input files.
The strain increment is 0.02, the upper bound is 0.60, and both transverse
lengths remain fixed. Use the same licensed VASP setup as above.

~~~sh
canvas --run step02.json --result-data full --result-file result.json
~~~

The built-in stress-drop condition terminates this particular path at
6% on the archived WSL2 setup. This is a numerical stop. At that point
the three non-translational Gamma modes and the sampled finite-q modes
still have positive squared frequencies. To inspect larger strains, the
benchmark procedure (local archive `benchmark/vasp/README.md`)
evaluates individual strained structures on the same symmetric branch
and checks their residual forces. See the data and plots (local archive `benchmark/vasp/results/tensile_stability_Al/step02`).
