# Offline molecular dynamics controls

Use a fresh copy of one subdirectory. Each folder contains a small input,
the five entry points and the expected observation. The AgI frames and
Ar stress samples are archived data. Other inputs are constructed tests.

- [Trajectory quality](trajectory_quality/README.md) — AgI. The four archived frames retain IDs 1 to 16 and times of 500, 510, 520 and 530 fs.
- [Trajectory export](trajectory_export/README.md) — AgI. The subset has frames at 510 and 530 fs. Compare IDs and coordinates. The export lists a velocity loss.
- [Pcdat](pcdat/README.md) — This synthetic PCDAT stores three RDF bins at 0, 0.5 and 1 angstrom. Read values 1, 3 and 5. It carries no dynamical trajectory.
- [Msd](msd/README.md) — Two Li atoms stay at fixed fractional positions in an expanding box. The initial-cell MSD vanishes to within 1e-11 square angstroms.
- [Shear viscosity](shear_viscosity/README.md) — The first 128 stress samples of seed 517 come from 108 LJ Ar atoms at 3 fs spacing. A placeholder atom carries the stored pressure tensor in the original volume. Check the first 13 correlation lags and the SI integral. The 9 to 27 fs window cannot establish a viscosity plateau.
- [Local temperature](local_temperature/README.md) — Three Ar atoms share the velocity (500, 100, -100) m/s. Subtracting the local flow leaves zero temperature for the two-atom bin. The one-atom bin has zero degrees of freedom and its value is null.
- [Ion hopping](ion_hopping/README.md) — Two Li atoms exchange sites three times. Two of four hops with enough follow-up are short returns. The return fraction is 0.5.
- [Onsager](onsager/README.md) — The two oppositely moving species in a constructed LiF trace each give a transport number of 0.5. The two partial conductivity tensors sum to the direct charge tensor. The example tests bookkeeping only.
- [Slab rdf](slab_rdf/README.md) — A three-atom slit has partly overlapping center and neighbor groups. Expect eight ordered pairs and an ideal count of 4 times 3 times (2 pi times 8/3) divided by 500. The density uses the accessible height.
- [Current spectrum](current_spectrum/README.md) — A constructed Ar velocity trace with 10 fs spacing has longitudinal and transverse peaks at 10 and 20 THz. Their windowed areas are 0.5 and 2 in the saved normalization.
- [Whole molecules](whole_molecules/README.md) — The first O and two H atoms form a molecule across the periodic boundary. Its first H is reconstructed at 10.6 angstroms along x.
- [Hydrogen bonds](hydrogen_bonds/README.md) — In a constructed O-H...O sequence one event breaks and reforms. At the final lag the continuous correlation is zero and the intermittent correlation is one.
- [Reactive analysis](reactive_analysis/README.md) — The O-H distances give one dissociation and one recombination. With two-frame persistence the first break is confirmed at 8 fs. Distance thresholds do not measure chemical bond order.
- [Four point structure](four_point_structure/README.md) — For six walkers the three lags have 11, 7 and 1 time origins. At zero wave vector S4 equals six times the variance of the overlap fraction. The final lag has no statistical resolving power.
- [Cascade damage](cascade_damage/README.md) — A constructed two-site Si trace has vacancy counts 0, 1, 1 and 0. The observation ends at 1.5 fs. This test does not simulate a collision cascade.
- [Layer profile](layer_profile/README.md) — Two atoms drift by 2 angstroms per frame along z. Following the first atom places both in the first layer at every step. The four densities are 0.008, 0, 0 and 0 per cubic angstrom.
- [Atomic msd](atomic_msd/README.md) — In an expanding box the two Li atoms retain their fractional positions. The initial-cell per-atom MSD stays below 1e-12 square angstroms.
- [Diffusion diagnostics](diffusion_diagnostics/README.md) — The laboratory-frame MSD grows under uniform expansion, but the fixed-reference MSD vanishes. D_cm2_s is null. This trace contains no stochastic motion.
- [Diffusion tensor](diffusion_tensor/README.md) — Fit lags 1 and 3 of a short affine expansion in the initial cell. Every entry in the Li diffusion tensor is zero within 1e-23 square centimeters per second.
