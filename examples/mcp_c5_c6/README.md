# MCP offline validation examples for C5 and C6

These examples exercise research workflows with recorded inputs. They use the
current CANVAS Python environment and a real MCP Python SDK client on macOS.
The WSL2 Li₃PS₄ data originate from an existing Slurm job. No MD integration,
training epoch or external VASP job is required to run these checks.

Run the commands below from the CANVAS repository root. Use a fresh output
directory for each run. The verifier copies permitted inputs into the run
workspace and stores the SDK requests, receipts and source checksums there.

| Example | Command after `python benchmark/mcp_enhancement/` | Source |
| --- | --- | --- |
| GaAs joint properties | `verify_c5_gaas.py --compare-existing --output benchmark/mcp_enhancement/c5-gaas` | [GaAs workflow](../workflow_GaAs/README.md) |
| Candidate screening | `verify_c5_offline.py candidates benchmark/mcp_enhancement/replay-candidates` | [Argon candidate inputs](../workflow_candidates_Ar/README.md), including an added symmetry-equivalent input and constrained relaxation |
| Saved RDF | `verify_c5_offline.py rdf benchmark/mcp_enhancement/replay-rdf` | Retained 30 K solid Ar and 110 K liquid Ar data with the same LJ model and seed |
| Li₃PS₄ | `verify_c5_offline.py transport benchmark/mcp_enhancement/replay-transport --wsl2-archive PATH` | Pilot input (local archive `benchmark/supplement_1214/inputs/30/beta-Li3PS4/task.json`) and the verified checkpoint export |
| Five models | `verify_c5_models.py benchmark/mcp_enhancement/replay-models` | Archived calibrated MACE models and Si references (local archive `benchmark/active_learning/si_matched_budget/README.md`) |
| Active learning | `verify_c6_offline.py benchmark/mcp_enhancement/replay-campaign` | [Si campaign inputs](../active_learning_Si/campaign/README.md) |

For Li₃PS₄, stage the original `POSCAR`, `task.json`, `checkpoint.json` and
`checkpoint.json.md-history` in PATH. The WSL2 source was Slurm job 1703,
under `work/canvas/publication-1214/supplement-1214/inputs/30/beta-Li3PS4`.
Compare the source file checksums against the
readback record (local archive `benchmark/mcp_enhancement/c5-c6/wsl2-readback.log`).
The verifier exports committed observations and discards the first 10 ps for
analysis. The one 750 K trajectory is an off-grid pilot of a fixed-cell
diffusion diagnosis. The synthetic temperature series verifies the activation
energy and unit conversion.

The active-learning example selects a fully periodic two-atom Si candidate,
reserves one label slot, verifies an archived VASP label and pauses with an
immutable validation and test split. Start the MCP server with
`--allow-operation active_learning.campaign` only to reproduce the pause.
Malformed label IDs are rejected before the dataset changes. The companion
archive verifier checks model hashes and the retained parent committee after
a real historical proposal was rejected.

See the acceptance ledger (local archive `benchmark/mcp_enhancement/C5-C6.md`) for the
executed scope, reference metrics, figures and remaining input gaps.
