# Two live Si labeling rounds

Use a fresh copy of the example with its sibling `../active_learning_Si/campaign`.
Install CANVAS, MACE and a licensed `vasp_std`, and provide that executable
and a Si PAW-PBE `POTCAR` here. Load the VASP runtime environment.

~~~sh
python bootstrap.py
canvas --run task.json --validate-only
canvas --run task.json --result-file result.json
~~~

The bootstrap reads coordinates from the sibling example and regenerates all
eight energy/force labels locally to match the new binary, potentials and
settings. It trains the two starting members on four training structures
and reserves two validation and two test structures. The campaign selects
one configuration per round. Each round reserves its budget, runs VASP,
imports the selected label, measures errors and evaluates a proposed update.
Restart by running the same campaign request again. The immutable inputs
and completed labeling jobs must remain available.

Check `campaign/campaign.json`, the two `round_*/labels/provenance.json` files,
`feedback.json` and `committee/validation.json` in each round. The test run
used two labels and retained zero outstanding reservations. Both proposed
committees failed the energy regression check. The status `no_progress` and
retention of the original committee are intentional in this case. One epoch
per member exercises the training path and gives no accuracy guarantee.
