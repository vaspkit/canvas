# Phonon mode analysis

Copy one complete example directory into a fresh working directory. Use an
installed CANVAS build containing the Phase V A phonon options. All three
examples use the built-in shifted Lennard-Jones potential for periodic Ar
with ε = 0.01032 eV, σ = 3.405 Å and cutoff 4.25 Å. No model download is
required. From the copied directory run

```sh
canvas --run task.in --validate-only
canvas --run task.in
```

| Directory | Purpose | Check after completion |
|---|---|---|
| [bulk](bulk/) | Fixed fractional coordinates, FCC Ar, three volumes and a 4×4×4 mesh | Inspect `sample_gruneisen.dat`, `sample_gruneisen_dos.pdf` and `sample_polarization.npz`. The three translational Γ modes have undefined γ. |
| [soft](soft/) | Compressed simple cubic Ar with a transverse instability | Inspect point 15, band 1 in `sample_soft_volumes.dat`. The central frequency is about −0.268 THz. Both signs should relax below their seed energies in `sample_soft_relax.dat`. |
| [unfold](unfold/) | Unfold a doubled Ar motif with independent IFC sampling | Check `sample_phonon_localization.pdf` and the PR/IPR maps in `sample_phonon_localization.npz`. The weight sum is three per q. |

The generic reciprocal-axis fallback is intentional. The soft example uses
the first segment endpoint (½, 0, 0). Changing path spacing, sorting or
symmetry may change indices. Run with only `track_soft_modes = true` first
when selecting a mode in a new material. Remove both `soft_mode` and
`relax_soft_mode` for detection alone. Use a periodic 3D cell for volume
derivatives. The examples test algorithms at fixed cells and do not establish
equilibrium material properties.

## Other entry points

Use `canvas --run task.json` for the equivalent JSON job. The following
Python example reads the same inputs from any of the three directories.

```python
import json
from pathlib import Path

from canvas import Structure
from canvas.phonon import PhononEngine
from canvas.potentials.lennard_jones import LennardJonesPotential
from canvas.unfolding.workflow import run_unfolding

doc = json.loads(Path("task.json").read_text())
task = doc["system"]["task_type"]
args = (Structure.from_poscar("POSCAR"), LennardJonesPotential(cutoff=4.25), doc[task])
if task == "phonon":
    result = PhononEngine(*args).run()
    print(result.mode_gruneisen.shape)
else:
    result = run_unfolding(*args)
    print(result.pr_map.shape)
```

Direct CLI options are section-qualified. See the full bulk command (local archive `benchmark/phase5a_20261213/routes/bulk/cli/command.json`).
For MCP use an authorized server rooted in the copied directory with
the matching task enabled. Send the parsed `task.json` as the `request`
argument of `execute_request`. See the MCP example (local archive `benchmark/phase5a_20261213/routes/soft/mcp/command.json`).
Replace recorded executable and directory paths with your installation paths.

See the [phonon guide](../../src/phonon/README.md#mode-analysis),
[unfolding guide](../../src/unfolding/README.md#localization-resolved-unfolding)
and validation report (local archive `benchmark/phase5a_20261213/README.md`).
