# Reversible adsorption

A vacant site adsorbs A at 3 s⁻¹ and desorbs at 1 s⁻¹. Starting from an
empty surface, the A fraction follows 0.75 times one minus exp(−4t).
At 4 seconds it is approximately 0.75. The paired fluxes approach equality.
This example uses effective coefficients at fixed gas activity.

From this directory choose one of the equivalent inputs.

```sh
canvas --run task.in
canvas --run task.json
python run.py
```

Each writes `canvas_microkinetics.json` in the working directory. Copy the output
to a distinct filename before comparing the routes.
