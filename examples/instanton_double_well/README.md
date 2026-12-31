# instanton_double_well

The symmetric model V(x) = (1 − x²)² uses Å, eV and one atomic mass unit.
The period ℏ/(kBT) corresponds to elliptic parameter m = 0.4. The exact
turning point is sqrt(2m/(1+m)) = 0.755929 Å. Inspect turning_point_A and
action_over_hbar in canvas_free_energy.json. See tests/test_rd_bias.py for
the independent Jacobi elliptic solution. This is a stationary orbit below
the crossover, without a fluctuation prefactor or experimental rate.

Run one of the equivalent commands in a fresh writable copy of this directory.

```sh
canvas task.in
canvas --run task.json
python run.py
```

The orbit gives S/ℏ ≈ 56.4011. The formal WKB steepest-descent estimate is
boundary_sensitive (1.37 Gaussian widths to the closer integration limit).
Do not use that rate as a quantitative prediction. The independent test
uses the exact elliptic period derivative. For the thermal approximation see
[Richardson, Derivation of instanton rate theory from first principles](https://durham-repository.worktribe.com/OutputFile/1412980).
