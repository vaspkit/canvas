# MACE-Field transfer from ZnO with a separate AlN validation set

This example asks whether one change to shared weights improves both the
value of the clamped-ion piezoelectric coefficient and its variation with
axial strain. It also measures changes in electric response on two materials
excluded from the update and checkpoint selection.

## Inputs and split

Install CANVAS with the native MACE-Field dependencies and PyTorch. Place a
trusted eager checkpoint at `models/MACEField-MH-1.model`. The packaged
ExtXYZ files contain every required label. No VASP executable is required.

| Role | Files | Head and labels |
|---|---|---|
| Training | `train.extxyz`, `electronic_train.extxyz` | ZnO. MP-ferroelectric learns three e33 values and two adjacent slopes. MP-Dielectric learns 36 Born entries and nine electronic dielectric entries at the central cell. |
| Validation | `valid.extxyz`, `electronic_valid.extxyz` | AlN. The same response components determine the electric part of the selection loss. |
| Force replay | `pt_train.extxyz`, `pt_valid.extxyz` | pt_head. MgCd for fitting and Ca₂NCl for validation. Each has 12 force components in eV/Å. |
| Test | `test.extxyz` | Every checkpoint head predicts BaTiO₃ e33, Si e14, Born charges and electronic permittivities after selection. |
| Benchmark only | `pt_test.extxyz` | A separate TiAlV₂ cell probes force retention on pt_head. |

The P13 archive (local archive `benchmark/validation_runs/p13v.OScN2jYf`) supplies
the zero-background Berry pairs and DFPT tensors. The two other ZnO cells
come from the ZnO extension (local archive `benchmark/validation_runs/field_extend_C05AG3qV`).
The AlN endpoints (local archive `benchmark/validation_runs/field_p1_NRBqRnUx/vasp`)
use the same local strain amplitude. The three force files use the first
frame from each split of the archived OMat replay subset (local archive `benchmark/validation_runs/mace_multi_target_SiC_20261228`).
Membership in the original MACE-Field pretraining corpus is unknown.

## Run one update

Use a separate working copy per route. From the repository root run

```sh
cd examples/train_field_transfer_ZnO
canvas task.in
```

From that directory the JSON route is `canvas --run task.json` and the
Python API example is `python run.py`. The equivalent direct CLI is

```sh
canvas --task train \
  --potential.potential-type mace_field \
  --potential.potential-path ../../models/MACEField-MH-1.model \
  --potential.tensor-dtype float64 --potential.compute-device cpu \
  --train.train-file train.extxyz --train.valid-file valid.extxyz \
  --train.foundation-head MP-ferroelectric --train.total-epochs 1 \
  --train.batch-size 12 --train.learning-rate 0.0001 \
  --train.optimizer-type adamw --train.output-dir output \
  --train.output-prefix transfer --train.piezo-weight 1 \
  --train.born-weight 1 --train.dielectric-weight 1 --train.trend-weight 1 \
  --train.field-balance gradient --train.unfreeze-layers last_product \
  --train.multiheads-finetuning true \
  --train.additional-heads '{"MP-Dielectric":{"train_file":"electronic_train.extxyz","valid_file":"electronic_valid.extxyz"}}' \
  --train.pt-train-file pt_train.extxyz --train.pt-valid-file pt_valid.extxyz \
  --train.replay-weight 1 --train.test-file test.extxyz --execution.cpu-threads 1
```

For [MCP](../../src/cli/README.md), pass the complete JSON deck as
`request` to `execute_request` with training enabled. When the example
directory is the workspace root, copy the model into it and use its
basename in `potential.potential_path`. The benchmark (local archive `benchmark/polar/field_heads/README.md`)
executes the five routes in separate directories and runs two controls.

## Inspect the output

Open `output/transfer_field.json`. Read `columns` in ascending
`background_strain` order. The reference ZnO e33 goes from −0.70 through
−0.73 to −0.76 C/m² as the c axis changes from −1% to +1%. Each value uses
a separate ±0.25% strain about that cell at fixed fractional coordinates.
The two reference slopes are −2.69 and −2.67 C/m² per unit strain. The
selected model predicts +9.25 and +9.36. A smaller error after the update
still leaves the wrong trend.

Compare `physical_rmse.valid_born` with `physical_rmse.valid_dielectric`.
On this CPU run the AlN Born error fell from 0.06739 to 0.06630 e while
the dielectric error rose from 0.00711 to 0.01843. The common objective
can improve with a worse prediction for one quantity. Check the six
individual PDFs and inspect `heldout` for changes on each head. A positive
`delta_rmse` means a larger test error. Near-zero Si entries test symmetry
and can show roundoff. The tiny material set cannot establish transferability.
See the measured controls (local archive `benchmark/validation_runs/field_p1_NRBqRnUx/REPORT.md`)
before using the separate `output/transfer_field.model`.
