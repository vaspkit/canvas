# Markov state models

Use `assign_states(features, centers)` from `canvas.markov` to classify
each independent trajectory in the same scaled feature space. Fit centers
on training data alone. Tied nearest centers require a new assignment.
Call `analyze(paths, holdout, lags, dt_ps, min_origins)` with consecutive
zero-based state labels and a uniform frame interval. The
[example](../../examples/markov/) includes both input formats.

For each lag, count transitions within trajectories and normalize by
source-state counts. The stationary row vector solves πP = π. Relaxation
times use the magnitudes of nonstationary eigenvalues. The sign partition
of a real positive slow mode is a candidate split whose physical meaning
needs validation. First arrival at the current state is zero. Disconnected
and undersampled paths withhold finite predictions. Check lag dependence,
held-out errors and the Chapman–Kolmogorov discrepancy between a powered
short-lag model and independent longer-lag observations. A missing
discrepancy indicates insufficient support or incompatible lag multiples.

Use `auto_plot = false` to save only the numerical report. With plotting
enabled, `export_plot_data = true` in the shared plot settings also saves
the plot manifests and numerical sidecars for later replay. To render a
saved result from Python call `canvas.markov.plotter.plot_markov` with
the decoded JSON data and a fresh output prefix.
