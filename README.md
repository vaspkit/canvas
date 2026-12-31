# CANVAS

**CANVAS Version 1.1.0 (01 Feb. 2027)**

![CANVAS logo](logo/logo.svg)

CANVAS is a Python framework for atomistic simulations and materials property
calculations with classical and machine-learning interatomic potentials. A
common interface supplies energies, forces and, where available, stresses.
Tasks specify the structure, constraints and reference states. Workflows can
pass relaxed structures, force constants and trajectories to downstream tasks
and reuse compatible results.

The base installation includes native simulation engines and classical
potential evaluators and six machine-learning backends. It runs without ASE,
LAMMPS or GPUMD. Some examples use these packages for comparison or analyze
externally generated data. Machine-learning backends require compatible local
model files.

## Installation

From the repository root, create a Python 3.10–3.12 environment and install
the package. A fresh environment avoids conflicts with independently
installed model-provider packages.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
canvas --version
canvas --help
```

The default installation includes all five classical potential families and
MACE, NEP, CHGNet, SevenNet, MatterSim and ORB. DeePMD uses a separate
installation option because its compiled extensions require a matching
PyTorch version.

| Installation command | Included backends and dependencies |
| --- | --- |
| `python -m pip install .` | All classical potentials and six machine-learning backends |
| `python -m pip install '.[deepmd]'` | Default installation plus a platform-compatible DeePMD wheel |
| `python -m pip install '.[all]'` | Default installation, DeePMD and validation dependencies |
| `python -m pip install '.[mace]'` | Compatibility alias for the default installation |

The repository's `install.sh` also installs the default dependencies. See
[setup.py](setup.py) for version constraints. Provide potential parameter
files or neural model weights separately where required.

The optional DeePMD extra selects the following published wheel combinations.

| Python platform | DeePMD-kit | PyTorch required by that wheel |
| --- | --- | --- |
| Intel macOS (`x86_64`) | 3.0.2 | 2.2.2 |
| Apple Silicon, Linux AArch64, Windows x86-64 | 3.0.1 | 2.5.1 |
| Linux x86-64 | 3.0.1 | 2.5.0 |

Linux wheels require glibc 2.28 or later. If the package index offers a source
archive in place of the compatible binary, use
`python -m pip install --only-binary=deepmd-kit,torch '.[all]'` to require
the published wheels. For the default backends and validation tools, use
`python -m pip install '.[validation]'`.

## What's new in v1.1.0

- [HyFF](src/potentials/README.md#hyff) supports local checkpoints for energy,
  forces and periodic stress through an optional external runtime.
- [Reaction paths and kinetics](manual/tutorials/reaction_paths.md) cover
  solid-state NEB, saddle searches, vibrational rates and jump networks.
- [Ionic transport](manual/tutorials/ionic_transport.md) uses saved MACE
  trajectories to compare directional diffusion, conductivity and Haven ratios.
- Extended free-energy sampling, quantum dynamics and grand canonical Monte Carlo.
  See the [changelog](CHANGELOG.md) for the full list.

## Installation and interfaces introduced in v1.0.1

- One-command installation of the native classical and six machine-learning
  backends, with DeePMD available as an optional dependency.
- Shared operation discovery, template generation and validation across the
  five invocation routes, including MD trajectory analysis controls.
- A distributable [CANVAS Skill](.agents/skills/canvas-for-user/) with one-command installation
  for compatible AI agents.

## Quick start

Run the two-atom argon example with the built-in Lennard–Jones potential.

```sh
cd examples/single_point_Ar
canvas --run task.in --validate-only
canvas --run task.in --result-file result.json
```

The expected total energy is approximately `-0.0079759893 eV`.
The same example includes a JSON request and a Python driver.
See the [argon example](examples/single_point_Ar/README.md) for the analytical
reference and execution details.

## Supported interatomic potentials

CANVAS supports **five classical potential families** and **eight
machine-learning inference families, including MACE-Field within MACE**. Select a backend with `potential_type` in
`[potential]`. For example, the following input runs a silicon single point
with a local Stillinger–Weber parameter file. Save it as `task.in` alongside
a periodic Si `POSCAR` and `Si.sw`, then run `canvas --run task.in`.

```ini
[system]
task_type = single_point
input_structure = POSCAR

[potential]
potential_type = sw
potential_file = Si.sw
```

### Classical potentials

All five evaluators run on the CPU with the base installation. CANVAS reads
the supported LAMMPS parameter formats directly. You do not need a LAMMPS
executable or input script. Non-periodic Lennard-Jones evaluations optionally
build and cache a small C kernel at runtime when a compiler is available, and
fall back to NumPy otherwise (set `CANVAS_LJ_KERNEL=0` to disable it).

| Potential | `potential_type` | Parameters and files | Example application |
| --- | --- | --- | --- |
| Lennard–Jones | `lj` | One parameter set with `lj_epsilon` (eV), `lj_sigma` and `lj_cutoff` (Å). No file required. | [Ar dynamics](examples/md_Ar/README.md) |
| Embedded-atom method | `eam` | Set `potential_file` to a table in metal units. Use `pair_style = eam` for funcfl, `eam/alloy` for alloy setfl or `eam/fs` for Finnis–Sinclair tables. | Al elasticity and Cu vacancy migration |
| Modified embedded-atom method | `meam` | Supply the parameter file, `library_file` and the element order in `meam_elements`. | [Screened interactions in alloys](examples/manybody/meam.in) |
| Stillinger–Weber | `sw` | Standard parameter table such as `Si.sw`. | [Si force and stress calculations](examples/manybody/task.in) |
| Tersoff | `tersoff` | Standard unshifted Tersoff table such as `Si.tersoff`. | [Covalent Si](examples/manybody/README.md) |

For models fitted to residual energies after subtracting short-range ZBL
repulsion, set `zbl_inner` and `zbl_outer` in Å to restore that contribution.
Leave both at zero for models that already include it.

Classical potential files are available from the
[NIST Interatomic Potentials Repository](https://www.ctcms.nist.gov/potentials/)
and the [LAMMPS potential library](https://github.com/lammps/lammps/tree/develop/potentials).
Examples of individual files include
[Al EAM/FS](https://raw.githubusercontent.com/lammps/lammps/develop/potentials/Al_mm.eam.fs),
[Cu--Ni EAM/alloy](https://raw.githubusercontent.com/lammps/lammps/develop/potentials/CuNi.eam.alloy),
[Si Stillinger–Weber](https://raw.githubusercontent.com/lammps/lammps/develop/potentials/Si.sw),
and [Si Tersoff](https://raw.githubusercontent.com/lammps/lammps/develop/potentials/Si.tersoff).
Select parameters for the actual material and use the appropriate file format.

### Machine-learning potentials

The default installation includes the six backends marked below. Supply a
trusted local checkpoint in `potential_file`. CANVAS does not download
weights or substitute another potential when a file is missing.

| Backend | `potential_type` | Installation | Accepted model or setting | Inference device |
| --- | --- | --- | --- | --- |
| MACE | `mace` | Default | Compatible energy checkpoint, e.g. MACE-MH-1. Select the model head with `dataset_type`. | CPU, CUDA, MPS |
| MACE-Field (MACE variant) | `mace_field` | Default | [Field checkpoint and head](src/potentials/README.md) | CPU |
| Neuroevolution potential (NEP) | `nep` | Default | Standard NEP4 text energy model or GPUMD format version 1 energy model with zero explicit reference energies. | CPU, CUDA, MPS |
| CHGNet | `chgnet` | Default | Local CHGNet checkpoint, e.g. pretrained 0.3.0 weights. | CPU |
| SevenNet | `sevennet` | Default | Local checkpoint. Select a modality with `dataset_type` for multimodal models. | CPU |
| MatterSim | `mattersim` | Default | Compatible MatterSim checkpoint, e.g. MatterSim-v1.0.0-1M. | CPU |
| ORB | `orb` | Default | ORB-D3-XS-v2 direct-force weights. | CPU |
| DeePMD | `deepmd` | `.[deepmd]` (optional) | A model readable by `deepmd.infer.DeepPot`. Use `dataset_type` to select a head if needed. | CPU |
| [HyFF](src/potentials/README.md#hyff) | `hyff` | External (optional) | Local `.safetensors` weights with the matching `.json` architecture. | CPU, CUDA |

#### Pretrained model downloads

Download model weights from the original providers. The following table
lists representative general-purpose models, with direct file links where
available. The models are distributed under their respective licenses.

| Backend | Model version | Download | Model information |
| --- | --- | --- | --- |
| MACE | MACE-MH-1 | [mace-mh-1.model](https://github.com/ACEsuit/mace-foundations/releases/download/mace_mh_1/mace-mh-1.model) | [Model card](https://huggingface.co/mace-foundations/mace-mh-1) |
| NEP | UNEP-v1 (16 metals) | [UNEP-v1 .txt](https://raw.githubusercontent.com/brucefan1983/GPUMD/master/potentials/nep/Song-2024-UNEP-v1-AgAlAuCrCuMgMoNiPbPdPtTaTiVWZr.txt) | [NEP model library](https://github.com/brucefan1983/GPUMD-Tutorials/blob/main/potentials/nep/readme.md) |
| NEP | NEP89 (2025-04-09) | [nep89_20250409.txt](https://raw.githubusercontent.com/brucefan1983/GPUMD/master/potentials/nep/nep89_20250409/nep89_20250409.txt) | [Model and dataset record](https://zenodo.org/records/19440424) |
| CHGNet | 0.3.0 | [chgnet_0.3.0_e29f68s314m37.pth.tar](https://raw.githubusercontent.com/CederGroupHub/chgnet/main/chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar) | [CHGNet](https://chgnet.lbl.gov/) |
| SevenNet | SevenNet-0 (11 July 2024) | [checkpoint_sevennet_0.pth](https://raw.githubusercontent.com/MDIL-SNU/SevenNet/main/sevenn/pretrained_potentials/SevenNet_0__11Jul2024/checkpoint_sevennet_0.pth) | [Checkpoint notes](https://github.com/MDIL-SNU/SevenNet/blob/main/sevenn/pretrained_potentials/SevenNet_0__11Jul2024/README.md) |
| MatterSim | v1.0.0-1M / 5M | [1M weights](https://raw.githubusercontent.com/microsoft/mattersim/main/pretrained_models/mattersim-v1.0.0-1M.pth) · [5M weights](https://raw.githubusercontent.com/microsoft/mattersim/main/pretrained_models/mattersim-v1.0.0-5M.pth) | [Pretrained models](https://github.com/microsoft/mattersim#pre-trained-models) |
| ORB | ORB-D3-XS-v2 (20241011) | [orb-d3-xs-v2-20241011.ckpt](https://orbitalmaterials-public-models.s3.us-west-1.amazonaws.com/forcefields/orb-d3-xs-v2-20241011.ckpt) | [Model descriptions](https://github.com/orbital-materials/orb-models/blob/main/MODELS.md) |
| DeePMD | DPA-2.4-7M | [Training checkpoint (.pt)](https://huggingface.co/deepmodelingcommunity/DPA-2.4-7M/resolve/main/dpa-2.4-7M.pt?download=true) | [Model card and freezing instructions](https://huggingface.co/deepmodelingcommunity/DPA-2.4-7M) |

Model availability and CANVAS compatibility are distinct. In particular:

- MACE-MH-1 uses multiple heads. Select the one appropriate for the target
  material and reference electronic-structure method.
- NEP currently accepts standard NEP4 energy models and GPUMD format
  version 1 energy files with zero explicit reference energies. Check the
  downloaded UNEP-v1 or NEP89 variant before use. Full compatibility of these
  universal checkpoints has not been established.
- ORB-D3-XS-v2 predicts forces and stress directly. Check energy–force
  consistency before calculations that require derivatives of an energy.
- The optional DeePMD installation uses the platform-specific versions above.
  The DPA-2.4-7M download is a training checkpoint for a different runtime
  version and requires a compatible frozen inference model. Consult its model
  card before attempting to use it in CANVAS.

For example, download the MACE-MH-1 checkpoint into your calculation
directory:

```sh
curl -L --fail --retry 3 \
  -o mace-mh-1.model \
  https://github.com/ACEsuit/mace-foundations/releases/download/mace_mh_1/mace-mh-1.model
```

To evaluate the same Si structure with MACE-MH-1, place `mace-mh-1.model`
beside `task.in` and replace its `[potential]` section with the following
block. The same swap works in a molecular dynamics input without changing
the integrator, temperature or time step.

```ini
[potential]
potential_type = mace
potential_file = mace-mh-1.model
dataset_type = omat_pbe
compute_device = cpu
tensor_dtype = float64
```

- **Periodicity.** NEP, CHGNet, SevenNet, MatterSim, ORB and DeePMD currently
  require three periodic axes. For a slab or molecule, check the boundary
  conditions and training domain of the selected MACE model.
- **Precision.** `tensor_dtype = auto` keeps the backend default. Request
  `float32` or `float64` where supported. On Apple MPS, use `float32`.
- **Required outputs.** Variable-cell relaxation and pressure-controlled MD
  need stress. Native MD heat-current calculations require LJ or EAM with
  at least two atoms of one element in a fully periodic cell. Check model
  capabilities with [`check_potential`](src/potentials/capabilities.py).
- **Training.** CANVAS supports training [MACE](examples/train_H2/README.md)
  and [NEP4](examples/train_nep/README.md) from scratch. The six default neural
  backends and DeePMD support fine-tuning of compatible checkpoints.
  HyFF supports inference only. DeePMD
  fine-tuning requires a single-head TorchScript `.pth` file.

For reproducible comparisons, record the parameter file or checkpoint hash,
model head, precision and boundary conditions. Use the
[validation example](examples/validation/README.md) to check a model before
applying it to a new material or temperature range.

## Calculations and examples

| Area | Representative capabilities | Example |
| --- | --- | --- |
| Structure and mechanics | Relaxation, structure search, equations of state, elastic constants, tensile response and fracture | [Al equation of state](examples/eos_Al/README.md) |
| Lattice dynamics and heat transport | Harmonic phonons, vibrational DOS, unfolding, anharmonic scattering and phonon BTE | [Phonon response](examples/phonon_response/README.md) |
| Thermodynamics | Quasi-harmonic properties, phase stability and free-energy analysis | [Si quasi-harmonic approximation](examples/qha_Si/README.md) |
| Sampling and dynamics | MD, Monte Carlo, radial distribution functions, diffusion and velocity spectra | [Ar molecular dynamics](examples/md_Ar/README.md) |
| Defects and interfaces | Formation and migration energies, interfacial adhesion, segregation and stacking faults | [Point defects](examples/defect/README.md) |
| Potential development and automation | Model training, active learning and dependent calculations | [NEP training](examples/train_nep/README.md) and [Ar relaxation to MD](examples/workflow_serial_md_Ar/README.md) |

Browse the [example index](examples/README.md) for inputs, model requirements
and reference checks.

## Interfaces

CANVAS accepts direct command-line flags, INI inputs, JSON requests, Python
calls and Model Context Protocol (MCP) requests. Use `canvas --list-tasks` to
discover operations and `canvas --task single_point --help` for task-specific
options. The [CLI and Python guide](src/cli/README.md) shows the five routes for
the same calculation.

## CANVAS Skill for AI agents

The [CANVAS Skill](.agents/skills/canvas-for-user/) gives skill-compatible AI coding assistants
and research agents access to CANVAS's operation catalog, input preparation,
validation, calculation workflows and result interpretation. It covers all
five invocation methods using the installed CANVAS package.

### Install the skill

With Node.js and npm available, install the skill directly from GitHub using
the [skills CLI](https://github.com/vercel-labs/skills).

```sh
npx skills add vaspkit/canvas --skill canvas-for-user
```

To install the CANVAS skill globally for Codex without interactive prompts,
use:

```sh
npx skills add vaspkit/canvas --skill canvas-for-user -g -a codex -y
```

The skill requires an installed CANVAS Python environment for calculations.
Install CANVAS using the package installation instructions above.

For a manual installation, copy the entire skill directory from the cloned
repository root into your agent's skill directory. For example, for Codex:

```sh
mkdir -p ~/.agents/skills
cp -R .agents/skills/canvas-for-user ~/.agents/skills/
```

For other skill-compatible clients, use their configured skill directory.
Keep `SKILL.md`, `examples/`, `references/` and `scripts/` together. Ensure that the agent
can access the Python environment in which CANVAS is installed.

### Use the skill

Select the CANVAS skill in your agent or explicitly ask the agent to use it.
For example:

> Use the CANVAS skill to prepare and validate a two-atom argon single-point
> calculation with the built-in Lennard–Jones potential. Run the calculation
> and report the total energy and units.

The skill guides the agent through operation discovery, input validation,
authorized execution and interpretation of the saved results. For MCP-based
execution, configure a compatible stdio client using the
[MCP setup and execution guide](.agents/skills/canvas-for-user/references/mcp.md).

| Interface | Skill reference |
| --- | --- |
| INI input files | [INI guide](.agents/skills/canvas-for-user/references/ini.md) |
| Command line (CLI) | [CLI guide](.agents/skills/canvas-for-user/references/cli.md) |
| JSON requests | [JSON guide](.agents/skills/canvas-for-user/references/json.md) |
| Python API | [Python guide](.agents/skills/canvas-for-user/references/python.md) |
| Model Context Protocol (MCP) | [MCP guide](.agents/skills/canvas-for-user/references/mcp.md) |

See the [skill directory](.agents/skills/canvas-for-user/), [installation and quick-start guide](.agents/skills/canvas-for-user/README.md)
and [SKILL.md](.agents/skills/canvas-for-user/SKILL.md) for more details and a reproducible
argon example.

## License

CANVAS-authored code is licensed under the GNU General Public License,
version 3 only (`GPL-3.0-only`). See [LICENSE](LICENSE).

Bundled third-party components retain their original license terms and
notices. See the bundled notices for [MACE](src/potentials/mlip/mace_core/LICENSE.md),
[CHGNet](src/potentials/mlip/networks/chgnet/LICENSE.txt),
[MatterSim](src/potentials/mlip/networks/mattersim/LICENSE.txt),
[ORB](src/potentials/mlip/networks/orb_models/LICENSE.txt), and
[SevenNet](src/potentials/mlip/networks/sevenn/LICENSE.txt). Separately obtained
model weights and potential parameter files are subject to their own terms.
