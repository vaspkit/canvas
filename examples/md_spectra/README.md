# FCC Ar mode spectra from two controlled records

This small example checks the full analysis and export path. The supplied
`trajectory.npz` uses standing waves, small frequency splittings and linear
forces. The 5 and 10 K labels distinguish two synthetic records with stiffness
multipliers 1 and 0.97². They carry no thermodynamic interpretation. Use the
Si and diamond comparisons (local archive `benchmark/phase5b_20261213/README.md`)
for real LAMMPS trajectories.

Run inside `examples/md_spectra` with installed CANVAS and NumPy. The supplied
`POSCAR` is FCC Ar, a = 5.30 Å. The native Lennard-Jones parameters are
ε = 0.01032 eV, σ = 3.405 Å and cutoff = 4.25 Å. No model download is
needed. Run `python prepare.py` only to regenerate the input. It computes
the 3×3×3 supercell Hessian and writes a displacement checkpoint.
Each record contains 512 saved frames at 40 fs spacing. The Fourier
resolution is 0.048828125 THz. Fit within ±0.6 THz of the harmonic
frequencies and use every fourth frame for the force regression.

## Choose one interface

Each command writes `sample_*` in the working directory. Use separate
copies of the example directory to retain results from multiple runs.

```sh
canvas --run task.in
canvas --run task.json
canvas --task phonon --system.input-structure POSCAR --system.pbc-dimension 3 \
  --potential.potential-type lj --potential.lj-epsilon 0.01032 \
  --potential.lj-sigma 3.405 --potential.lj-cutoff 4.25 \
  --phonon.output-prefix sample --phonon.auto-kpath false \
  --phonon.auto-relax false --phonon.qpath-spacing 0.15 \
  --phonon.calculate-dos false --phonon.displacement-symmetry false \
  --phonon.supercell-matrix '[3,3,3]' --phonon.spectrum-file trajectory.npz \
  --phonon.spectrum-qpoints '[0.3333333333333333,0,0,0.3333333333333333,0.3333333333333333,0]' \
  --phonon.spectrum-half-window 0.6 --phonon.tdep-stride 4
```

```python
import json
from pathlib import Path

from canvas import Structure
from canvas.phonon import PhononEngine
from canvas.potentials.lennard_jones import LennardJonesPotential

options = json.loads(Path("task.json").read_text())["phonon"]
result = PhononEngine(
    Structure.from_poscar("POSCAR"),
    LennardJonesPotential(cutoff=4.25),
    options,
).run()
print(result.spectra["md_thz"])
```

For MCP, launch `canvas --mcp --root "$PWD" --allow-execute --allow-operation phonon`
and send the contents of `task.json` as the `request` argument to
`execute_request`. See the recorded initialization and request (local archive `benchmark/phase5b_20261213/routes/mcp/command.json`).

| Installed route | Result |
| --- | --- |
| Python import | Passed, reference arrays and table |
| INI | Passed |
| JSON | Passed |
| Direct CLI | Passed |
| MCP stdio | Passed |

Route log (local archive `benchmark/phase5b_20261213/routes.log`) ·
Table (local archive `benchmark/phase5b_20261213/routes/python/sample_spectra.dat`) ·
Dispersion (local archive `benchmark/phase5b_20261213/routes/python/sample_dispersion.pdf`)

At q index 2, mode 3, the second record shifts the 1.652696 THz harmonic
frequency to 1.603125 THz by TDEP. Its MD peak bin is 1.611328 THz.
Check `sample_spectra.npz` for complex velocities and the full spectra.
Leave unresolved lifetimes undefined. For your own data use the same
site order, fixed cell and a commensurate path. Increase production time
to improve resolution and decrease the sample interval to avoid aliasing.
See [methods and file units](../../src/phonon/README.md#fixed-cell-md-spectra-and-temperature-dependent-phonons).
