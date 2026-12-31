# Check a shifted LJ dimer and its local environments

For a separate cutoff and force regularity exercise, see the
[physical challenge](physical/README.md).

Copy the folder with all three ExtXYZ files. Run one command in the copy
with CANVAS installed.

```bash
python run.py
canvas --run task.in
canvas --run task.json
```

The periodic box is 12 Å across. The pair separation is 1.21 Å, well
inside the 2.95 Å cutoff. The label file follows the shifted potential
$E=4\epsilon[(\sigma/r)^{12}-(\sigma/r)^6]-V(r_c)$, where $V$ is the
unshifted potential. The right atom has
$F_x=24\epsilon[2(\sigma/r)^{12}-(\sigma/r)^6]/r$ in eV/Å.
The left atom has opposite force.

Inspect `out/validation_summary.json` and `out/validation_report.txt`.
The derivative and independent analytic labels pass on this configuration.
The bank contains one 1.20 Å dimer. The query maximum local distance is
0.041957, below the 0.2 alert threshold.

| Holdout distance (Å) | Assigned class | Observed outcome |
| ---: | --- | --- |
| 1.190 | in_domain | True negative |
| 2.100 | out_of_domain | True positive |
| 1.340 | in_domain | False positive |
| 1.201 | out_of_domain | False negative |

The last two labels intentionally challenge the decision rule. This tests
confusion counts only. Neither the labels nor the LJ model describe a
measured failure rate on a real material. See
[model validation](../../src/validation/README.md).
