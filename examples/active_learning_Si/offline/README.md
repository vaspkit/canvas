# Offline active learning with archived Si labels

Use CANVAS with MACE 0.3.16. Run these commands from this directory in order.
Keep the selected structures and their exact training, validation and test
snapshots together.

~~~sh
canvas --run select.json
canvas --run import-labels.json
canvas --run measure-feedback.json
canvas --run refresh-feedback.json
canvas --run calibrate-disagreement.json
canvas --run train.json
~~~

The two initial models and all inputs are included. The archived Si candidate
pool is independent of the initial committee's training, validation and test
splits. The selected zero-based indices are 0 and 4. The imported split
contains 8 training, 3 validation and 3 test frames. Feedback lists the two
labeled candidates, and the independent calibration reports five frames.
The training request runs two epochs per member under intentionally
permissive tutorial gates. Read the generated files under results/.

The historical evidence paths in vasp/provenance.json refer to the original
run. The corresponding OUTCAR and vasprun.xml files are in
the live Si archive (local archive `benchmark/active_learning/si_live_input/README.md`).
Keep the saved labels, provenance and model hashes together.

## Optional new VASP labeling

For your licensed installation, edit executable and potcar in label-vasp.json
or supply vasp/vasp_std and vasp/POTCAR locally. The supplied INCAR and KPOINTS
match the archived static calculations. After running select.json, execute
canvas --run label-vasp.json. The result goes to results/vasp_new. Compare
the per-candidate reference energy, force components and convergence with
the historical files before replacing any training labels. This optional
step is separate from the archived replay above.
