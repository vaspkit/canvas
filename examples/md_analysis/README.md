# Offline analysis of the archived AgI trajectory

See [19 offline controls](controls/README.md) for minimal inputs, expected
outputs and instructions for Python, INI, JSON, CLI and MCP.

Run from the repository root, for example
`canvas --run examples/md_analysis/rdf.json`. The request writes
`rdf_result.json` next to the input. Set `plot` to true to plot the result.
Use a separate working copy to keep repeated outputs apart.

The 201 saved frames are copied from
`benchmark/md_AgI_transport/run-small-UKQBLV/agi_trajectory.extxyz`.
The SHA-256 digest is `944a72851f70517211a0a135b97cc3fcecd9157b9e50098468ff0a346603755c`.
The saved interval is 10 fs. The transport window uses frames 61–166
(inclusive, one-based). The residence input contains the two contact histories
from the archived pair-distance calculation.

The site occupancy, hopping and migration requests use all 48 ideal
tetrahedral sites of the simulated alpha-AgI supercell. They were replayed
against the same archived trajectory. The five operations requiring other
datasets are described as template references in the manual.

Run `canvas --run examples/md_analysis/concat.json` from the repository
root to join the identified excerpts of frames 1–4 and 4–7. Their shared
fourth frame occurs once. The original `segment_a.extxyz` and
`segment_b.extxyz` contain no IDs and fail automatic concatenation.
For this fixture only, each excerpt was checked line by line against
its range in the same archived trajectory. The identified copies use
that simulation's one-based atom rows as IDs. This relies on the known
fixed atom order of the original run. Independently generated files need
their own trusted atom mapping.

## Checking the AgI diffusion regime

Copy `agi.extxyz`, `plot.json` and one diffusion diagnostics deck to a fresh
output folder under `benchmark/`. From that folder run either command,
with separate folders for separate routes.

```sh
canvas --run diffusion_diagnostics.in --result-format json
canvas --run diffusion_diagnostics.json --result-format json
```

The selection is Ag in three dimensions. Saved frames are 10 fs apart.
The fractional fit window 0.2–0.5 gives 0.40–0.99 ps in this archive.
For ordinary diffusion $D=(d\mathrm{MSD}/dt)/6$. Convert Å²/ps to cm²/s
with a factor of $10^{-4}$. Inspect `diffusion_diagnostics_result.json`.
The apparent slope gives about $9.8742\times10^{-5}$ cm²/s, yet the
logarithmic exponent is 1.362, above the configured upper bound of 1.2.
The accepted coefficient stays null and independent blocks are insufficient.
This example uses only recorded coordinates. It cannot establish transport
at another temperature or validate the interatomic potential.
