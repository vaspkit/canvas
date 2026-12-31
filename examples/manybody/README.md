# Native Si single points

Use an installed CANVAS and a writable copy of this directory. Copy
`Si.sw` and `Si.tersoff` from a LAMMPS potentials directory into the
copy, next to `POSCAR`. The native calculation only needs the parameter
files. The two example decks deliberately use different potentials.

```sh
canvas --run task.in --result-file sw.json
canvas --run task.json --result-file tersoff.json
```

Read `data.tasks[0].scalars.energy` in each result. For the supplied
distorted two-atom Si cell and tested files (local archive `benchmark/manybody/paired.json`),
the expected total energies are −8.584189153707 and −9.195462838013 eV,
respectively. The array archive next to each result holds Cartesian forces
and stress. Use `--validate-only` to diagnose a missing file or missing
element. Paths in decks resolve relative to the deck directory.

```python
import json
import numpy as np

with open("sw.json", encoding="utf-8") as stream:
    data = json.load(stream)["data"]
print(data["tasks"][0]["scalars"]["energy"])
with np.load(data["array_file"]) as arrays:
    print(arrays["0_forces"])  # eV/angstrom
    print(arrays["0_stress"])  # eV/angstrom^3
```

## Independent checks

From the checkout root set `POT` to the LAMMPS potentials directory.
Use a fresh output directory outside the source tree. The comparison
requires a LAMMPS Python module with MANYBODY. The five-route script uses
the installed CLI, the repository's regression helper and macOS MCP sandbox.
Run with Python assertions enabled.

```sh
python examples/manybody/compare.py "$POT" "$OUT/paired.json"
python examples/manybody/routes.py "$POT" "$OUT/routes"
```

The first script reads the parameter names listed in the
comparison table (local archive `benchmark/manybody/README.md`). The second needs
only the two Si tables. See the [model equations](../../src/potentials/README.md)
for the boundary and derivative conventions.

## MEAM B2 NiAl

Copy `meam.in`, `POSCAR.meam`, `library_2nn.meam` and
`MoCoNiVFeAlCr_2nn.meam` into a fresh directory. The last two files
come from LAMMPS 29 Aug 2024. With CANVAS and CPU PyTorch installed, run
`canvas --run meam.in --result-file result.json` there. The distorted
two-atom cell has a total energy of approximately -9.04292233 eV.
Preserve all seven library indices in the supplied order. The original
NiAl example table has a matching `pair_coeff` comment, so you may omit
`meam_elements` there. For `SiC.meam`, use a SiC structure, set
`library_file = library.meam` and specify `meam_elements = Si C`.
See [the input block](../../src/potentials/README.md#meam-on-cpu).

For independent comparisons from the checkout, set POT to the LAMMPS
potentials directory and OUT to an empty output directory. Install ASE,
Matplotlib and the Python LAMMPS library with MANYBODY and MEAM enabled.

```sh
python examples/manybody/curves.py "$POT" "$OUT/static"
python examples/manybody/check_meam.py "$POT" "$OUT/meam.json"
python examples/manybody/routes.py "$POT" "$OUT/routes" meam
```
