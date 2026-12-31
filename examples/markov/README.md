# Two-state trajectory model

The independent paths have a 0.5 ps frame interval. The first-lag
transition matrix has diagonal entries of 0.6 and a stationary fraction
of one half in each state. The predicted first passage to the opposite
state is 1.25 ps. Inspect the second-lag Chapman–Kolmogorov discrepancy
against the held-out path. These short paths test counting conventions.

From this directory choose one of the equivalent inputs.

```sh
canvas --run task.in
canvas --run task.json
python run.py
```

Each writes `canvas_markov.json` in the working directory. Copy the output
to a distinct filename before comparing the routes.
