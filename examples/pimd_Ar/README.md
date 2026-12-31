# Four-bead Ar crystal smoke test

Run one command from a writable copy.

```sh
canvas task.in
canvas --run task.json
python run.py
```

Four Ar nuclei, four slices, five discarded steps and twelve production
steps give 72 bead force evaluations including initialization. With seed
23 the mean potential in result_atomistic.json is about −0.19782623 eV.
The primitive ring is thermostatted at P times the physical temperature
and integrated with a split Langevin step. The spring drift is exact in
Fourier space. This short run tests data flow, not quantum convergence.
Use tests/test_rd_quantum.py for a Cartesian harmonic reference.
There is no experimental claim for this illustrative LJ solid.
