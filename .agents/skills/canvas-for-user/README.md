# CANVAS for users

A single agent skill for using the CANVAS atomistic materials simulation
package through five interfaces. Each reference gives the relevant commands,
request format and execution example.

## Directory structure

```text
canvas-for-user/
├── SKILL.md
├── examples/argon/  (initial.POSCAR, task.in, task.json)
├── README.md
├── references/
│   ├── quickstart.md
│   ├── cli.md
│   ├── ini.md
│   ├── json.md
│   ├── mcp.md
│   └── python.md
└── scripts/
    └── prepare_argon.py
```

For an adaptive kinetic Monte Carlo run, start with the
[AKMC example and resumption rules](references/quickstart.md#akmc).
The example requires an installation that lists `akmc` in task discovery.

## Choose an interface

| Interface | Purpose |
| --- | --- |
| [MCP](references/mcp.md) | Agent operation discovery, authorized execution and result retrieval |
| [JSON](references/json.md) | Structured configuration, automation and workflows |
| [CLI](references/cli.md) | Direct command-line execution and debugging |
| [Python](references/python.md) | Scientific scripts, arrays and native APIs |
| [INI](references/ini.md) | Editable calculation input files |

Load [SKILL.md](SKILL.md) in the agent's skill directory and keep its
`examples/`, `references/` and `scripts/` directories alongside it. The agent reads the
relevant reference according to the chosen interface. An installed CANVAS
environment is required for scientific execution. For MCP, configure an
available stdio client as described in its reference.

## Quick start

For ready-to-run INI and JSON inputs, follow the [Chinese quickstart](references/quickstart.md).
For direct CLI flags, start from this skill directory and create a portable demonstration structure in a new
working directory.

```sh
python scripts/prepare_argon.py argon
cd argon
canvas --task single_point --input-structure initial.POSCAR \
  --potential-type lj --lj-epsilon 0.01032 --lj-sigma 3.405 \
  --lj-cutoff 5.5 --cpu-threads 1 --validate-only
canvas --task single_point --input-structure initial.POSCAR \
  --potential-type lj --lj-epsilon 0.01032 --lj-sigma 3.405 \
  --lj-cutoff 5.5 --cpu-threads 1 --result-file result.json --result-data full
```

The expected shifted Lennard-Jones energy is approximately
−0.00797598931031 eV for the specified two-atom system. This is an analytic
interface demonstration. Use an appropriate potential and conditions for
the actual research calculation.

The installed package's operation catalog and schema are the authoritative
source for parameter discovery. The five references reuse this contract.
Historical validation evidence is retained in the CANVAS project's
`benchmark/skill-invocations/` and `benchmark/five_routes/` directories.
