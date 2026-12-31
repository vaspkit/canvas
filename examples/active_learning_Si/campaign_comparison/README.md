# Four-label silicon campaign comparison

Run from the CANVAS project root with CANVAS, MACE 0.3.16, and an unused output
directory.

~~~sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python examples/active_learning_Si/campaign_comparison/run.py \
  --output ./si_campaign_comparison --workers 2
~~~

The example reads the original Si structures, VASP energies and forces,
split manifests, and training settings from
the benchmark archive (local archive `benchmark/active_learning/si_campaign/README.md`).
It validates the saved OUTCAR and vasprun.xml hashes and regenerates six
complete campaign JSON requests in the output directory. Keep that directory
because the requests refer to its initial committee, calibration and label
files. It is the working directory for every generated request. The archived
data remove the need for a VASP executable.

Each strategy uses two rounds and a four-label total budget. The three
strategies start from the same initial committee for each selection seed.
Model acceptance uses the fixed validation split. Deployed force RMSE uses
three separate held-out configurations. Inspect comparison.json for the
deployed and proposed models, the two selections, the spent budget, and the
validation outcome in each arm. The original comparison (local archive `benchmark/active_learning/si_campaign/comparison.json`)
is retained alongside the latest replay (local archive `benchmark/documentation/tutorials/workflow-active-learning/campaign-four/comparison.json`).
The last proposal for random seed 43 failed the acceptance gate in the latest
replay, even though the selected frames were unchanged. Compare metrics only
within the same seed and
strategy. Reevaluate a completed output with the same command and
--summarize-existing.
