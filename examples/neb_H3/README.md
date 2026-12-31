# Constrained collinear H + H₂ exchange

## Use case

Use three H atoms to check the saddle-search and force-mask conventions in a model with a single movable Cartesian coordinate.

## Method and parameters

Freeze the two outer atoms at a separation of 3.50 Å. Allow the middle atom to move in x. The two endpoint minima are found with ASE/MACE and a bounded SciPy scalar minimization. The mirrored geometry puts the stationary saddle at the center. Use linear interpolation, climbing-image NEB and a 0.005 eV/Å force target.

## Reproduce

The deck uses MACE-MH-1 in float64 on CPU with `omol`. It reads the archived checkpoint from `models/mace-mh-1.model`. Use `--model /path/to/checkpoint --head NAME` for an explicit alternative and record the changed model in a new run.

Use this directory as the working directory for the three companion decks.
Outputs go to separate benchmark directories.

```sh
python run.py --validate-only
python run.py --format python
python run.py --format input
python run.py --format json
```

From the project root, retain a separate run with the numerical comparisons:

```sh
python benchmark/verify_six_examples.py NEW_RUN neb_H3 --deck-model --threads 1
python benchmark/validate_small_examples.py NEW_RUN neb_H3
```

## Independent check

Compute the one-dimensional ASE energy profile and the difference between the bounded one-dimensional maximum and the left minimum. The midpoint must have negative curvature and agree with the maximum location. Both NEB barriers should agree within 1 meV, and NEB must report convergence.

## Application scope

The result refers to the specified frozen outer atoms and the selected model head. A free three-body reaction requires a different path and an appropriate electronic reference.

## Retained results

Python, `task.in` and JSON matched 13 result fields at
`rtol=1e-9` and `atol=1e-11`. The independent comparison passed for
the quantities and tolerance windows listed below.

- Forward barrier measured 2.1537828 eV. The maximum difference was 4.23697e-11 eV against a 0.001 eV tolerance.
- Reverse barrier measured 2.1537828 eV. The maximum difference was 4.23697e-11 eV against a 0.001 eV tolerance.
- Converged path passed. Maximum difference 0 boolean.
- Central saddle location measured 8 Å. The maximum difference was 0 Å against a 0.0003 Å tolerance.
- Negative midpoint curvature passed. Maximum difference 0 boolean.

- Execution receipt (local archive `benchmark/example_outputs/neb_H3/small_mace_20261124_r2/execution.json`)
- Independent numerical comparison (local archive `benchmark/example_outputs/neb_H3/small_mace_20261124_r2/publication/cross_validation.json`)
- Vector figure (local archive `benchmark/example_outputs/neb_H3/small_mace_20261124_r2/publication/exchange_barrier.pdf`)

The `python/`, `input/` and `json/` folders in this run retain
the calculation logs, result arrays and native output files.
