# Grand-canonical examples

Start with a fresh copy of one subdirectory. Run one command per copy with
CANVAS installed. The three commands use the same seed and LJ parameters.

```sh
canvas task.in
canvas --run task.json
python run.py
```

| Folder | What changes | What to inspect |
| --- | --- | --- |
| atomic | One fixed Ar atom, initially no guests | Count, energy and histogram |
| mixture | Two reservoirs in a fractional region | Per-component count and covariance |
| scan | Three activities | Per-point summaries and gas_isotherm.json |
| rigid | Two-site molecule | Parent ID, site index and invariant 1.12 Å bond |
| hybrid | Mobile host and refreshed momenta | MD acceptance and variable atom count |
| biased | Three whole-guest proposals | Acceptance and potential calls |

These are short numerical fixtures. The one-component LJ parameters also apply
to both species in the mixture and to intramolecular pairs in the dimer.
They do not model experimental argon adsorption. For the atomic fixture, seed
42 gives 100 production samples, mean guest count 1.97 and mean total energy
−0.00253405 eV on the tested CPU wheel. Four blocks are insufficient for a
standard error. Increase the budget and use independent seeds for inference.

Use `canvas --run task.json --resume` in the original working directory with
unchanged physics and the matching trajectory and checkpoint. A scan uses
numbered prefixes and resumes each state separately. For a return scan try
`activity_factors = [0.5, 1.0, 2.0, 1.0]` and `scan_restart = true`.
Compare the two visits at 1.0 in the JSON report. A difference alone cannot
establish physical hysteresis.

Regenerate the atomic count plot without evaluating the potential.

```sh
canvas --plot-only --plot-data gas_count.pdf.plot.json --output counts.pdf
```

Keep the companion NPZ archive. Do not supply both activity and chemical
potential or use SGCMC chemical potential differences. See the
[MC reference](../../src/mc/README.md) for units and the sampling convention.

## Pressure, adsorption and exchange

Run the same commands in a fresh copy of any folder below.

| Folder | Inputs | Primary results |
| --- | --- | --- |
| pressure | 70:30 Ar/Ne feed, 100, 250 and 500 bar | gas_mmol_g.dat, gas_selectivity.dat, gas_qst_kj_mol.dat and numbered Widom JSON files |
| fugacity | Two supplied illustrative coefficients with sequential initialization | gas_isotherm.json and per-state fugacities in Pa |
| exchange | Three temperature slots at a common atomic chemical potential | gas_exchange.json with acceptance counts and round trips |
| dissociation | X₂ gas reservoir with X = H and an artificial chemical potential | gas_isotherm.json and atomic chemical potentials |

The pressure example uses one shared LJ interaction for all pairs. Its
apparent selectivity is noisy. The dissociation example only illustrates
the input convention. For a model-specific example see
[Pd–H](../gcmc_PdH/README.md). The five public routes share the MC registry.
For the four new examples the comparison table is
here (local archive `benchmark/gcmc-extended/wheel/comparison.log`).
