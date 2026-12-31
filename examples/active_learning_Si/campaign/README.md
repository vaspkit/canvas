# Two-round Si campaign with saved DFT labels

Run `canvas --run task.json` from this directory. The initial committee,
structures, labels, DFT receipts and training inputs are present. The
`archive.json` file records how the static VASP calculations were done.
The executable is needed only when generating new reference labels.
Inspect `campaign/campaign.json` for two labeled rounds and the final budget
status. The permissive loss thresholds exercise the two-round workflow and
are specific to this small software demonstration.
