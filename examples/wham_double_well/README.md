# wham_double_well

Two synthetic histograms share all three bin centers. Expect symmetric
outer minima and a central free-energy excess of 0.00411110 eV at 300 K.
The fixture checks the discrete WHAM equations against MBAR on the same
centered samples. It is not an equilibrium simulation.

From a writable copy use one of the equivalent commands below. Use a
separate copy for each route to keep the output files independent.

```sh
python run.py
canvas task.in
canvas --run task.json
```

The repository verifier doc/reaction-dynamics/routes.py also exercises
direct CLI flags and MCP in separate directories.
