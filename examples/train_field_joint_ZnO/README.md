# One joint MACE-Field update on bulk ZnO

The four-atom ZnO cell supplies a proper clamped-ion $e^0_{33}$, 36 Born
charge entries and nine electronic dielectric entries. The four-atom AlN
cell supplies the same quantities for checkpoint selection. Both sets
include symmetry-related entries and zeros. These are 46 observed scalars
per cell, not 46 independent materials.

## Run one route

Use CANVAS with PyTorch and the native MACE-Field dependencies. Put a trusted
`MACEField-MH-1.model` in the repository's `models/` directory. From the
repository root, use a fresh working copy of the example for each run.

```sh
cd examples/train_field_joint_ZnO
canvas task.in
```

For JSON run `canvas --run task.json`. For Python use `python run.py`.
The launcher passes the JSON values to `TrainEngine`. Direct CLI equivalent

```sh
canvas --task train \
  --potential.potential-type mace_field \
  --potential.potential-path ../../models/MACEField-MH-1.model \
  --potential.tensor-dtype float64 --potential.compute-device cpu \
  --train.train-file train.extxyz --train.valid-file valid.extxyz \
  --train.foundation-head pt_head --train.total-epochs 1 \
  --train.batch-size 3 --train.learning-rate 0.0001 \
  --train.optimizer-type adamw --train.output-dir output \
  --train.output-prefix joint --train.piezo-weight 1 \
  --train.born-weight 1 --train.dielectric-weight 1 \
  --execution.cpu-threads 1
```

For [MCP](../../src/cli/README.md) use the complete `task.json` as the
`request` of `validate_request` and then `execute_request`. The MCP workspace
must allow training and all paths. For a workspace limited to this directory,
copy the trusted checkpoint here and set `potential.potential_path` to
`MACEField-MH-1.model` in the request.

## Inspect the references

The archived P13 data (local archive `benchmark/validation_runs/p13v.OScN2jYf`)
supply the lattice, atomic positions and order from
`raw/<material>/dfpt/POSCAR`. In `comparison.json`, `VASP.born` uses
(atom, dipole component, displacement direction). `VASP.epsinf` is the
electronic relative permittivity. `columns.zz["25"].e0[2]` comes from
the fixed-ion Berry-phase endpoints at ±0.25% engineering strain.
These slopes do not require an OUTCAR piezoelectric tensor correction.
The included ExtXYZ files are sufficient for this run. VASP is not invoked.

The batch has three records, one strain column and two tensors. Each
property has weight one. The scale of each property is set from ZnO only.
If the program reports different active properties in the two splits,
check for a missing `epsilon_inf` header or `born_e:R:9` column. Supply the
missing reference or set the matching weight to zero for both splits.
Never fill missing entries with zeros.

## Read the output

Open `output/joint_field.json`. Check `metadata.best_epoch` and
`physical_rmse`. Compare signed entries in `columns` and `tensors`.
The archived CPU float64 run with `pt_head` gives the following AlN results.

| Validation quantity | Initial | After one update | Relative change |
| --- | ---: | ---: | ---: |
| Normalized loss | 0.55 | 0.55 | −1.19% |
| Clamped piezoelectric RMSE (C/m²) | 0.93 | 0.93 | −0.61% |
| Born charge RMSE ($e$) | 0.18 | 0.18 | +0.66% |
| Electronic permittivity RMSE | 0.25 | 0.25 | +1.58% |

Percentages use unrounded values. The selected update lowers the combined
loss while both tensor errors rise. The signed AlN coefficient changes
from −1.37 to −1.36 C/m² against a reference of −0.43 C/m². This single
update verifies the training path. AlN participates in model selection
and cannot serve as an independent test of accuracy.

`output/joint_train_loss.dat` contains the learning curves. Four separate
PDFs show total loss and the three physical RMSEs. `output/joint_field.model`
is a new checkpoint with shared field layers. Recheck other heads before
using it. See the [loss equations and options](../../src/train/README.md#native-mace-field-fine-tuning)
and verification report (local archive `benchmark/validation_runs/mace_field_joint_zp3HNMGu/REPORT.md`).
