# Short Monte Carlo integration examples

Copy this folder into a fresh working directory. Use one of the following
commands per fresh copy to avoid overwriting a prefix.

```sh
python run.py
canvas --run vcsgc.in
canvas --run npt.json
canvas --run gibbs.in
canvas --run gibbs.in --resume --extend-steps 10 --extension-id extra01
```

The Python entry runs all three examples. Each mode has equivalent INI and
JSON inputs. The final command extends the preceding Gibbs run once. Keep the
original step budget. Repeating the same extension ID must not add more steps.

These 15-attempt fixtures test file formats and units only. A single species-
independent LJ model treats Ar and Ne as labels. The VC target is the fraction
of Ne, with Ar omitted from the independent coordinates. Pressure is in GPa.
The Gibbs fixture can have an empty box. Inspect both counts and volumes,
not a density difference alone. No material phase boundary is implied.
