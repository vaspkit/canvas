# Hydrogen in fcc palladium

This short check exercises the MACE pressure interface. It does not estimate
the Pd–H phase boundary. Keep the directory layout and use the original
`models/mace-mh-1.model` with the omat_pbe head.
Verify the SHA-256 digest before use.

```text
a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47
```

From this folder use one command per fresh working copy, preserving the
relative model location. A sandboxed MCP worker needs a copy of that
same model inside its permitted root with the corresponding relative path.

```sh
canvas task.in
canvas --run task.json
python run.py
```

The precomputed standard chemical potential is −6.819745027580377 eV per
H₂ at 300 K and 1 bar. It includes the electronic energy, ideal translational
partition function, symmetry-corrected rotation and harmonic vibration
including zero point. Nuclear spin factors are omitted. This value is tied
to this model, head, temperature and reference. Recompute before changing
any of them. The atomic reservoir uses half the molecular chemical potential.
No H₂ is inserted into the metal as an intact molecule.

The fixed 4-Pd host uses the MACE equilibrium lattice parameter
3.933248 Å. Inspect `gas_isotherm.json` and `gas_000_summary.json`.
Divide mean H count by four for H/Pd. A short run can give zero uptake even
with a valid reservoir. Check the block status and longer independent runs
before interpreting a mean. Concentration estimates here are classical.

See reference and comparison (local archive `benchmark/gcmc-extended/REPORT.md`),
gas calibration (local archive `benchmark/gcmc-extended/pd2/relax.py`) and
production settings (local archive `benchmark/gcmc-extended/production/gas.py`).
