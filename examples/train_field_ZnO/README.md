# One MACE-Field update on a ZnO piezoelectric coefficient

Fit one clamped-ion coefficient of wurtzite ZnO and select the checkpoint
using wurtzite AlN. Both cells have four atoms. Each contributes only the
z polarization derivative with respect to zz strain. The example tests
a gradient update and model export. It cannot establish predictive accuracy.

## Run

Use a CANVAS installation with PyTorch and the native MACE-Field dependencies.
Place the trusted `MACEField-MH-1.model` checkpoint under `models/` at the
repository root. Check the path in both decks if your model is elsewhere.
From that root run the following in a clean example directory.

```sh
cd examples/train_field_ZnO
canvas task.in
python ../../benchmark/polar/field_heads/verify_fit.py .
```

Alternatively replace `canvas task.in` with `canvas --run task.json` or
`python run.py`. Choose one training command per fresh output directory.
The verifier reads `task.json`, the two ExtXYZ files and the completed
`output/`. It is specific to the supplied float64 CPU example and tests
an independent per-cell inference path, the parameter gradient, zero-field
mechanics and which weights changed. It does not run the optimizer.

## Inputs and reference

The cells come from `raw/<material>/dfpt/POSCAR` in the archived
P13 run (local archive `benchmark/validation_runs/p13v.OScN2jYf`). The labels are
`<material>.columns.zz["25"].e0[2]` in its `comparison.json`. These are
VASP Berry-phase slopes for the fixed-ion ±0.25% strain endpoints in
`raw/<material>/berry/zz+25/fixed` and `zz-25/fixed`. No OUTCAR tensor
correction is applied to these slopes. The input decks do not launch VASP.

`e0_zz="* * value"` masks the x and y components. The optimizer sees
only ZnO. AlN is used to choose between epoch zero and the single update.
The two groups do not provide an independent test of transfer.

## Inspect and adapt

For the archived checkpoint, `output/zno_field.json` records these values
in C/m². Read the full precision values there when comparing a rerun.

| Cell | Role | Reference | Initial | Selected |
| --- | --- | ---: | ---: | ---: |
| ZnO | Training | −0.73 | −1.20 | −1.19 |
| AlN | Validation | −0.43 | −1.37 | −1.36 |

Inspect `metadata.best_epoch` and the two columns of `epoch_mse` (training,
validation). The one-step errors remain large. The separate model is
`output/zno_field.model`. The original model remains in place. All four
heads share the updated field layers, even though only `pt_head` was used.

For a new small pilot, replace the reference structures and labels together,
preserve their strain steps, and keep correlated frames in the same group.
Set `foundation_head` explicitly. Start with `total_epochs = 1` and
`batch_size = 1`. Adjust `learning_rate` in a separate run only after
checking the initial predictions and units. See the
[training guide](../../src/train/README.md#native-mace-field-fine-tuning)
and recorded checks (local archive `benchmark/validation_runs/mace_field_ZnO_gy05chDE/REPORT.md`).
