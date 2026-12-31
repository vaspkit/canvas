# Small analysis controls

Use any one directory with an installed CANVAS wheel. The data in the
payload are the complete inputs. Some cases specify LJ parameters inline. No external model file or VASP run is required.

```sh
python run.py debye_cluster
canvas --run debye_cluster/task.in --result-file result-ini.json
canvas --run debye_cluster/task.json --result-file result-json.json
canvas --task analyze --tool debye_cluster --payload '{"cartesian_a":[[0,0,0],[2,0,0]],"q_inv_a":[0,1.5707963267948966],"scattering_lengths_fm":[2,1],"occupancies":[0.5,0.5]}'
```

The expected intensities are 3.5 and 2.5 fm². Python checks the specified
fields against [expected.json](expected.json). Paths within a result are
dot-separated with zero-based array indices. An empty path means the entire
result. An invalid comparison, missing observation or rejected candidate can be
the expected scientific outcome. These inputs test selected algorithms and
do not establish quantitative agreement with experiment.

For the vibrational emission control, the reference uses the installed SciPy
atomic mass constant. The archived number uses 1.6605390666e-27 kg per u.
The mass, displacement and frequency are fixed.

For definitions see [the manual](../../manual/tutorials/roadmap_checks.md).
The route verifier (local archive `benchmark/roadmap-20261229/r2/routes.py`) also
exercises restricted MCP execution and workflow results.

| Tool | Input | Roadmap IDs |
| --- | --- | --- |
| [acoustic_tcv](acoustic_tcv/task.json) | [INI](acoustic_tcv/task.in) | 075 |
| [acoustic_waves](acoustic_waves/task.json) | [INI](acoustic_waves/task.in) | 075 |
| [acoustoelastic](acoustoelastic/task.json) | [INI](acoustoelastic/task.in) | 123 |
| [activation_volume](activation_volume/task.json) | [INI](activation_volume/task.in) | 097 |
| [adsorption_states](adsorption_states/task.json) | [INI](adsorption_states/task.in) | 088 |
| [allen_feldman](allen_feldman/task.json) | [INI](allen_feldman/task.in) | 137 |
| [assess_joint_scan](assess_joint_scan/task.json) | [INI](assess_joint_scan/task.in) | 024 |
| [audit_scf](audit_scf/task.json) | [INI](audit_scf/task.in) | 146 |
| [basin_escape](basin_escape/task.json) | [INI](basin_escape/task.in) | 130 |
| [bending_rigidity](bending_rigidity/task.json) | [INI](bending_rigidity/task.in) | 064 |
| [biaxial_expansion](biaxial_expansion/task.json) | [INI](biaxial_expansion/task.in) | 073 |
| [born_path_contributions](born_path_contributions/task.json) | [INI](born_path_contributions/task.in) | 044 |
| [boundary_motion](boundary_motion/task.json) | [INI](boundary_motion/task.in) | 119 |
| [boundary_projection](boundary_projection/task.json) | [INI](boundary_projection/task.in) | 134 |
| [budget_fronts](budget_fronts/task.json) | [INI](budget_fronts/task.in) | 053 |
| [centroid_curvature](centroid_curvature/task.json) | [INI](centroid_curvature/task.in) | 132 |
| [chain_ensemble](chain_ensemble/task.json) | [INI](chain_ensemble/task.in) | 121 |
| [charged_levels](charged_levels/task.json) | [INI](charged_levels/task.in) | 129 |
| [chemical_expansion](chemical_expansion/task.json) | [INI](chemical_expansion/task.in) | 122 |
| [chemical_order](chemical_order/task.json) | [INI](chemical_order/task.in) | 061 |
| [compare_definitions](compare_definitions/task.json) | [INI](compare_definitions/task.in) | 018, 037 |
| [compare_design](compare_design/task.json) | [INI](compare_design/task.in) | 140 |
| [compare_field_runs](compare_field_runs/task.json) | [INI](compare_field_runs/task.in) | 157 |
| [compare_physical_records](compare_physical_records/task.json) | [INI](compare_physical_records/task.in) | 005, 019 |
| [compare_searches](compare_searches/task.json) | [INI](compare_searches/task.in) | 055 |
| [compare_selections](compare_selections/task.json) | [INI](compare_selections/task.in) | 032, 058 |
| [compare_settings](compare_settings/task.json) | [INI](compare_settings/task.in) | 007 |
| [compare_switching](compare_switching/task.json) | [INI](compare_switching/task.in) | 120 |
| [composition_equilibrium](composition_equilibrium/task.json) | [INI](composition_equilibrium/task.in) | 084 |
| [compute_arrhenius_analysis](compute_arrhenius_analysis/task.json) | [INI](compute_arrhenius_analysis/task.in) | 079 |
| [conditional_shape](conditional_shape/task.json) | [INI](conditional_shape/task.in) | 087 |
| [conductivity_decomposition](conductivity_decomposition/task.json) | [INI](conductivity_decomposition/task.in) | 029 |
| [configuration_spectrum](configuration_spectrum/task.json) | [INI](configuration_spectrum/task.in) | 052 |
| [contact_angle](contact_angle/task.json) | [INI](contact_angle/task.in) | 103 |
| [crack_onset](crack_onset/task.json) | [INI](crack_onset/task.in) | 142 |
| [curvature_response](curvature_response/task.json) | [INI](curvature_response/task.in) | 141 |
| [debye_cluster](debye_cluster/task.json) | [INI](debye_cluster/task.in) | 048, 135 |
| [decorate_sqs](decorate_sqs/task.json) | [INI](decorate_sqs/task.in) | 083 |
| [defect_chemistry](defect_chemistry/task.json) | [INI](defect_chemistry/task.in) | 059 |
| [defect_cycles](defect_cycles/task.json) | [INI](defect_cycles/task.in) | 153 |
| [degradation_series](degradation_series/task.json) | [INI](degradation_series/task.in) | 122 |
| [deletion_influence](deletion_influence/task.json) | [INI](deletion_influence/task.in) | 101 |
| [dielectric_partition](dielectric_partition/task.json) | [INI](dielectric_partition/task.in) | 043 |
| [dielectric_spectrum](dielectric_spectrum/task.json) | [INI](dielectric_spectrum/task.in) | 091 |
| [directional_transport](directional_transport/task.json) | [INI](directional_transport/task.in) | 111 |
| [displacement_bounds](displacement_bounds/task.json) | [INI](displacement_bounds/task.in) | 154 |
| [distill_lj_pair](distill_lj_pair/task.json) | [INI](distill_lj_pair/task.in) | 150 |
| [edit_sites](edit_sites/task.json) | [INI](edit_sites/task.in) | 008 |
| [electrostriction](electrostriction/task.json) | [INI](electrostriction/task.in) | 068 |
| [epitaxial_lj](epitaxial_lj/task.json) | [INI](epitaxial_lj/task.in) | 063 |
| [event_windows](event_windows/task.json) | [INI](event_windows/task.in) | 041 |
| [extend_nep4](extend_nep4/task.json) | [INI](extend_nep4/task.in) | 151 |
| [fatigue_series](fatigue_series/task.json) | [INI](fatigue_series/task.in) | 153 |
| [fit_cell_quartic](fit_cell_quartic/task.json) | [INI](fit_cell_quartic/task.in) | 136 |
| [fit_cubic_landau](fit_cubic_landau/task.json) | [INI](fit_cubic_landau/task.in) | 067 |
| [fit_lj_beads](fit_lj_beads/task.json) | [INI](fit_lj_beads/task.in) | 156 |
| [fit_lj_levels](fit_lj_levels/task.json) | [INI](fit_lj_levels/task.in) | 117 |
| [fit_lj_parameters](fit_lj_parameters/task.json) | [INI](fit_lj_parameters/task.in) | 077 |
| [fit_lj_residual](fit_lj_residual/task.json) | [INI](fit_lj_residual/task.in) | 076 |
| [fit_size_dependence](fit_size_dependence/task.json) | [INI](fit_size_dependence/task.in) | 013 |
| [flexoelectric_tensor](flexoelectric_tensor/task.json) | [INI](flexoelectric_tensor/task.in) | 141 |
| [friction_size_series](friction_size_series/task.json) | [INI](friction_size_series/task.in) | 113 |
| [gap_candidates](gap_candidates/task.json) | [INI](gap_candidates/task.in) | 134 |
| [glass_intersection](glass_intersection/task.json) | [INI](glass_intersection/task.in) | 095 |
| [grain_motion](grain_motion/task.json) | [INI](grain_motion/task.in) | 119 |
| [heat_balance](heat_balance/task.json) | [INI](heat_balance/task.in) | 080 |
| [holdout_errors](holdout_errors/task.json) | [INI](holdout_errors/task.in) | 009 |
| [hopping_channels](hopping_channels/task.json) | [INI](hopping_channels/task.in) | 051 |
| [hugoniot](hugoniot/task.json) | [INI](hugoniot/task.in) | 155 |
| [hysteresis_work](hysteresis_work/task.json) | [INI](hysteresis_work/task.in) | 027 |
| [indentation](indentation/task.json) | [INI](indentation/task.in) | 142 |
| [insertion_campaign](insertion_campaign/task.json) | [INI](insertion_campaign/task.in) | 089 |
| [insertion_orbits](insertion_orbits/task.json) | [INI](insertion_orbits/task.in) | 089 |
| [inspect_labels](inspect_labels/task.json) | [INI](inspect_labels/task.in) | 010, 035 |
| [internal_partition](internal_partition/task.json) | [INI](internal_partition/task.in) | 045 |
| [internal_relaxation](internal_relaxation/task.json) | [INI](internal_relaxation/task.in) | 046 |
| [ionic_terms](ionic_terms/task.json) | [INI](ionic_terms/task.in) | 062, 107 |
| [isotope_fractionation](isotope_fractionation/task.json) | [INI](isotope_fractionation/task.in) | 131 |
| [joint_pressure](joint_pressure/task.json) | [INI](joint_pressure/task.in) | 040 |
| [kinetic_friction](kinetic_friction/task.json) | [INI](kinetic_friction/task.in) | 113 |
| [kmc_channels](kmc_channels/task.json) | [INI](kmc_channels/task.in) | 057 |
| [layer_modes](layer_modes/task.json) | [INI](layer_modes/task.in) | 028 |
| [layer_registry](layer_registry/task.json) | [INI](layer_registry/task.in) | 086 |
| [loaded_paths](loaded_paths/task.json) | [INI](loaded_paths/task.in) | 049, 096 |
| [loading_response](loading_response/task.json) | [INI](loading_response/task.in) | 081 |
| [map_sites](map_sites/task.json) | [INI](map_sites/task.in) | 014 |
| [master_curve](master_curve/task.json) | [INI](master_curve/task.in) | 128 |
| [mechanical_caloric](mechanical_caloric/task.json) | [INI](mechanical_caloric/task.in) | 127 |
| [modal_expansion](modal_expansion/task.json) | [INI](modal_expansion/task.in) | 047 |
| [mode_continuity](mode_continuity/task.json) | [INI](mode_continuity/task.in) | 041 |
| [observed_rate_coverage](observed_rate_coverage/task.json) | [INI](observed_rate_coverage/task.in) | 025 |
| [octahedral_order](octahedral_order/task.json) | [INI](octahedral_order/task.in) | 109 |
| [optical_derivative](optical_derivative/task.json) | [INI](optical_derivative/task.in) | 148 |
| [optical_series](optical_series/task.json) | [INI](optical_series/task.in) | 065 |
| [ordered_crystal](ordered_crystal/task.json) | [INI](ordered_crystal/task.in) | 093 |
| [orientation_texture](orientation_texture/task.json) | [INI](orientation_texture/task.in) | 102 |
| [paired_field_response](paired_field_response/task.json) | [INI](paired_field_response/task.in) | 021 |
| [path_resistance](path_resistance/task.json) | [INI](path_resistance/task.in) | 096 |
| [periodic_components](periodic_components/task.json) | [INI](periodic_components/task.in) | 012 |
| [periodic_modulus](periodic_modulus/task.json) | [INI](periodic_modulus/task.in) | 128 |
| [phase_candidates](phase_candidates/task.json) | [INI](phase_candidates/task.in) | 068 |
| [phase_field_parameters](phase_field_parameters/task.json) | [INI](phase_field_parameters/task.in) | 144 |
| [planar_optics](planar_optics/task.json) | [INI](planar_optics/task.in) | 149 |
| [plastic_order](plastic_order/task.json) | [INI](plastic_order/task.in) | 115 |
| [polar_order](polar_order/task.json) | [INI](polar_order/task.in) | 109 |
| [pore_grid](pore_grid/task.json) | [INI](pore_grid/task.in) | 147 |
| [precision_difference](precision_difference/task.json) | [INI](precision_difference/task.in) | 015 |
| [precursor_routes](precursor_routes/task.json) | [INI](precursor_routes/task.in) | 118 |
| [pressure_stability](pressure_stability/task.json) | [INI](pressure_stability/task.in) | 074 |
| [property_gradients](property_gradients/task.json) | [INI](property_gradients/task.in) | 078 |
| [pulling_work](pulling_work/task.json) | [INI](pulling_work/task.in) | 104 |
| [pyroelectric](pyroelectric/task.json) | [INI](pyroelectric/task.in) | 070 |
| [reaction_chains](reaction_chains/task.json) | [INI](reaction_chains/task.in) | 118 |
| [relaxation_time_fit](relaxation_time_fit/task.json) | [INI](relaxation_time_fit/task.in) | 145 |
| [reverse_monte_carlo](reverse_monte_carlo/task.json) | [INI](reverse_monte_carlo/task.in) | 135 |
| [review_properties](review_properties/task.json) | [INI](review_properties/task.in) | 036 |
| [review_updates](review_updates/task.json) | [INI](review_updates/task.in) | 034 |
| [saddle_graph](saddle_graph/task.json) | [INI](saddle_graph/task.in) | 049 |
| [screen_structures](screen_structures/task.json) | [INI](screen_structures/task.in) | 054 |
| [second_order](second_order/task.json) | [INI](second_order/task.in) | 108 |
| [seed_intervals](seed_intervals/task.json) | [INI](seed_intervals/task.in) | 030 |
| [separation_work](separation_work/task.json) | [INI](separation_work/task.in) | 125 |
| [series_capacitance](series_capacitance/task.json) | [INI](series_capacitance/task.in) | 126 |
| [shared_matches](shared_matches/task.json) | [INI](shared_matches/task.in) | 085 |
| [sheet_expansion](sheet_expansion/task.json) | [INI](sheet_expansion/task.in) | 073 |
| [site_equilibrium](site_equilibrium/task.json) | [INI](site_equilibrium/task.in) | 105 |
| [spatial_heat_balance](spatial_heat_balance/task.json) | [INI](spatial_heat_balance/task.in) | 080 |
| [stacking_texture](stacking_texture/task.json) | [INI](stacking_texture/task.in) | 086 |
| [strain_coupling](strain_coupling/task.json) | [INI](strain_coupling/task.in) | 071 |
| [stress_release_formation](stress_release_formation/task.json) | [INI](stress_release_formation/task.in) | 031 |
| [subspace_topology](subspace_topology/task.json) | [INI](subspace_topology/task.in) | 134 |
| [surface_envelope](surface_envelope/task.json) | [INI](surface_envelope/task.in) | 087 |
| [switching_history](switching_history/task.json) | [INI](switching_history/task.in) | 110 |
| [switching_work](switching_work/task.json) | [INI](switching_work/task.in) | 120 |
| [ternary_solution](ternary_solution/task.json) | [INI](ternary_solution/task.in) | 084 |
| [texture_average](texture_average/task.json) | [INI](texture_average/task.in) | 102 |
| [texture_charges](texture_charges/task.json) | [INI](texture_charges/task.in) | 109 |
| [thermal_desorption](thermal_desorption/task.json) | [INI](thermal_desorption/task.in) | 152 |
| [tracer_network](tracer_network/task.json) | [INI](tracer_network/task.in) | 056 |
| [track_groups](track_groups/task.json) | [INI](track_groups/task.in) | 082 |
| [traction_work](traction_work/task.json) | [INI](traction_work/task.in) | 124 |
| [unwrap_berry_path](unwrap_berry_path/task.json) | [INI](unwrap_berry_path/task.in) | 020 |
| [vacancy_series](vacancy_series/task.json) | [INI](vacancy_series/task.in) | 042 |
| [verify_reverse_event](verify_reverse_event/task.json) | [INI](verify_reverse_event/task.in) | 023 |
| [vibronic_emission](vibronic_emission/task.json) | [INI](vibronic_emission/task.in) | 138 |
| [wall_endpoints](wall_endpoints/task.json) | [INI](wall_endpoints/task.in) | 022 |
| [wall_gradient](wall_gradient/task.json) | [INI](wall_gradient/task.in) | 069 |
| [wall_mobility](wall_mobility/task.json) | [INI](wall_mobility/task.in) | 116 |
| [wall_pinning](wall_pinning/task.json) | [INI](wall_pinning/task.in) | 109 |
| [wetting_series](wetting_series/task.json) | [INI](wetting_series/task.in) | 103 |
| [wigner_conductivity](wigner_conductivity/task.json) | [INI](wigner_conductivity/task.in) | 137 |
| [window_coverage](window_coverage/task.json) | [INI](window_coverage/task.in) | 092 |

## Thermal, mechanical and field-response examples

From this directory, run `python run.py NAME` for a checked Python example.
For INI or JSON select one of the two files under the same name. Each
folder also works outside the checkout. All three forms share the same
analysis signature. The CLI, MCP and workflow request bodies are retained
with the verification records (local archive `benchmark/response34-20261229-1843/REPORT.md`).

| Name | What to inspect |
| --- | --- |
| [thermoelastic_tensor](thermoelastic_tensor/task.json) | Six expansion components, isothermal and adiabatic stiffness |
| [centroid_stability](centroid_stability/task.json) | Signed curvature and replica uncertainty |
| [locate_nodes](locate_nodes/task.json) | Two isolated crossings on a periodic line |
| [surface_spectrum](surface_spectrum/task.json) | Surface and bulk measures per THz² |
| [event_transport](event_transport/task.json) | Reversible mode collisions and conductivity |
| [thermal_emission](thermal_emission/task.json) | Hot bands and missing intensity |
| [relax_core_lj](relax_core_lj/task.json) | Two-site control for a fixed far field |
| [glide_mobility](glide_mobility/task.json) | Signed velocities and drag from a selected window |
| [crack_front](crack_front/task.json) | Connected advance versus isolated damage |
| [stressed_separation](stressed_separation/task.json) | Stress shifts and separation at fixed inventory |
| [wall_kinetics](wall_kinetics/task.json) | Archived PbTiO₃ energies (local archive `benchmark/validation_runs/wall-ci-1798522485907/REPORT.zh.md`) with illustrative pulses |
| [rotated_response](rotated_response/task.json) | Imposed E versus imposed D |
| [nonlinear_dielectric](nonlinear_dielectric/task.json) | Symmetric off-diagonal second response |
| [layered_sh](layered_sh/task.json) | Substrate decay and outgoing power on a coarse grid |
| [relax_registry](relax_registry/task.json) | Fourier adhesion and elastic equilibrium |

Only the wall energies above are a material archive. The other inputs
are controlled tests. The two-site relaxation checks constraints, whereas
the separate screw-cylinder test exercises a full atomistic geometry.

## Dynamics and campaigns

Use a CANVAS 1.1.0 wheel built from the current source. Start a fresh
output directory outside this example tree. From this directory, try:

```sh
base="$PWD"
work=$(mktemp -d ../../benchmark/analysis-demo.XXXXXX)
cd "$work"
name=shear_response
python "$base/run.py" "$name" > python.json
canvas --run "$base/$name/task.in" --result-file ini.json
canvas --run "$base/$name/task.json" --result-file json.json
payload=$(python -c 'import json,sys;print(json.dumps(json.load(open(sys.argv[1]))["payload"]))' "$base/$name/task.json")
canvas --task analyze --tool "$name" --payload "$payload" --result-file cli.json
```

The helper prints the numerical object. CLI receipts place it in
`data.result`. Change only `name` for the following controls. Read
the comparison ledger (local archive `benchmark/dynamics56-20261229-1921/CAPABILITIES.tsv`)
for the exact tested routes and known limits (local archive `benchmark/dynamics56-20261229-1921/UNPASSED.md`).

| Question | Runnable inputs |
| --- | --- |
| Can the integrator follow a collision? | [adaptive step](adaptive_lj/README.md), [directional PKA](irradiation_lj/README.md) |
| What crosses a moving front? | [piston](piston_lj/README.md), [shock](shock_balance/README.md), [projected endpoint](hugoniostat_lj/README.md) |
| Do incident atoms remain on the surface? | [deposition](deposit_lj/README.md), [residence and diffusion](surface_diffusion/README.md) |
| How do flow and transport vary in space? | [shear walls](shear_lj/README.md), [viscosity](shear_response/README.md), [joint fields](spatial_fields/README.md) |
| Does the interface fit survive a change of bins? | [heat balance](interface_windows/README.md), [size scaling](heat_size_scan/README.md) |
| Are motion and order correlated? | [hops](cooperative_hops/README.md), [defects](defect_evolution/README.md), [hysteresis](hysteresis/README.md), [replica sampling](replica_sampling/README.md) |
| What should run or be repeated? | [plan](scan_plan/README.md), [diagnose](diagnose_run/README.md), [batch](run_campaign/README.md) |
| How do I verify a batch across modules? | [Compare observables, replay and report](verify_campaign/README.md) |
| What evidence is available? | [query](campaign_report/README.md), [report](research_report/README.md), [verify](cross_verify/README.md) |

For MCP, use a dedicated writable workspace. Start
`python -m canvas.mcp --root "$PWD" --allow-execute --allow-operation analyze`.
Pass the contents of `task.json` as the `request` object to
`execute_request` with a fresh `request_id` and an existing relative
`workdir`. The OS sandbox must be available. See the actual
stdio requests (local archive `benchmark/dynamics56-20261229-1921/verified-wsl/revised/requests.jsonl`)
and workflow example (local archive `benchmark/dynamics56-20261229-1921/verified-wsl/revised/shear_response/workflow/case/workflow.json`).
For another example reuse the workflow node with the corresponding
`tool` and `payload`. The result port is `@task.result`.

