# Si active learning

Start from this directory with `canvas --run select.json`. The Si shear pool
and reference split come from benchmark/active_learning/si_round2 and
si_live_input/dataset. The two small Si models are the archived seed 301/302
committee under si_two_atom/committees/initial_committee. The first pool
frame is also supplied for the independent explore example.

The [offline case](offline/README.md) supplies inputs for importing archived
labels, measuring and refreshing feedback, calibrating disagreement and
training a new two-member committee. The [two-label case](campaign/README.md)
runs a complete campaign with archived DFT labels. The
[four-label comparison](campaign_comparison/README.md) independently
reproduces the manual's strategy comparison. The optional live VASP request
uses a locally licensed executable and matching reference settings.

## Property-directed selection and promotion

This optional example needs the local `benchmark/active-cycle-r2/si` archive
with `calibrated.json`, the initial models, splits, request and five VASP
labels. It uses the installed CANVAS and MACE packages. From this example
directory, choose a new empty working directory for each run.

```sh
mkdir property_run && cd property_run
python ../prepare_properties.py
canvas --run task.json
```

The script prepares paths for this working directory. It withholds the
last three structures for a forward/reverse energy contrast and ranks the
first two using the model spread in an EOS curve. Only the winning label
is added to training. Inspect `cycle/round_001/selection/selection.json`
and `cycle/round_001/committee/validation.json` before reading `campaign.json`
in `cycle/`. Seed pair 301/302 selected frame 0 and reached
`property_targets_met`. The largest member error was 0.13250055 eV under
a deliberately loose 0.5 eV workflow limit. These frames do not establish
a physical Si migration barrier. See the [decision rules](../../src/active_learning/README.md#property-directed-learning).
