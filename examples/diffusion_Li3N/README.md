# Directional random walk on an α-Li₃N lattice

Run one command in a fresh writable example directory.

```sh
canvas task.in
canvas --run task.json
python run.py
```

The primitive orientation follows the 3 × 3 × 3 tutorial cell (a = 3.648 Å,
c = 3.875 Å). Here a tracer visits only lattice translates of (0,0,½).
The six basal directions have illustrative rates of 10¹² s⁻¹ per direction,
the two axial directions 2.5 × 10¹¹ s⁻¹. They are not measured rates.

The exact independent-event limits are Dxx = Dyy = 1.5 a² × 10¹² and
Dzz = c² × 2.5 × 10¹¹ with lengths converted to metres. Compare the diagonal
of transport.tracer_m2_s in canvas_network.json. A 1,000-event path has
finite sampling noise and nonzero off-diagonal estimates. The reference
calculation in benchmark/reaction-dynamics/r2/distcheck/li/check.py
integrates pairwise time-interval intersections on the same event record.

[Li₃N NMR measurements](https://pubmed.ncbi.nlm.nih.gov/22964968/)
probe thermally activated diffusion. This constant-rate single-site walk
cannot reproduce the activation energy or replace a vacancy trajectory.
