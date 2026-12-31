# Heat transport quickstart

From this directory, run one of the following equivalent Ar examples
with an installed CANVAS package. The prefixes differ to keep outputs separate.

```sh
canvas --run Ar.in
canvas --run Ar.json
```

Read the thermal JSON under `../../benchmark/md_thermal/`.
The 64-step trajectory demonstrates the estimator. Its last integral
is unsuitable as a material property. For a real run, equilibrate first,
use fixed-cell NVE production and resolve the current decay before
interpreting a plateau.

For direct CLI use `--md.calculate-thermal-conductivity true` and
`--md.heat-max-lag 12` along with your MD settings. Python and MCP use
the same names as the JSON fields. The [route script](routes.py)
includes a complete Python invocation and calls the shared interface
driver for INI, JSON, CLI and MCP.

```sh
python routes.py /path/to/new-route-results
python compare.py /path/to/CuNi.eam.alloy /path/to/new-paired-results
```

The comparison requires the LAMMPS Python library with MANYBODY.
Use fresh output directories. See [equations and limitations](../../src/md/README.md#green-kubo-heat-transport)
and the reference comparison (local archive `benchmark/md_thermal_20261212/README.md`).

