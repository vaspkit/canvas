# Additional cross-module checks

See [the first 15 rules](../README.md#check-a-batch) and
[the worked example](../../../examples/analysis_controls/verify_campaign/README.md).
Each row checks one named property on compatible data. Use absolute
limits in the returned unit. Units below describe the bundled controls.
A comparison error or an unavailable field cannot certify a result.

- same_input_independent_reduction recomputes a quantity from supplied data.
- result_identity uses one or more intermediate outputs from the calculation.
- discrete_check verifies a count, assignment or set relation exactly.
- contract checks reporting, provenance or bookkeeping exactly.

Replay stored campaign tools through archive mode. Requests cannot nest
batches. A contract pass on a report does not imply its jobs passed.
Explicit LJ image sums are limited to two million ordered pairs including
images. The free center-of-mass check requires equal masses and the
Fresnel check requires isotropic media. These are reference limitations.

| Analysis | Observable | Example unit | Evidence | Method |
| --- | --- | --- | --- | --- |
| acoustic_tcv | acoustic_tcv | 1/K | same_input_independent_reduction | Local quadratic interpolant derivative divided by speed |
| acoustic_waves | fixed_e_speed_m_s | m/s | same_input_independent_reduction | Square roots of eigenvalues of B(n)ᵀ C B(n) / density |
| acoustoelastic | speeds_m_s | m/s | same_input_independent_reduction | Material acoustic tensor including the pre-stress term |
| adaptive_lj | verlet_displacement | angstrom | result_identity | Free center of mass velocity times each elapsed time |
| adsorption_states | adsorption_ev | eV/molecule | same_input_independent_reduction | Energy relative to clean surface and isolated gas |
| allen_feldman | conductivity_w_mk | W/(m K) | result_identity | Sum of mode heat capacities times diffusivities per volume |
| assess_joint_scan | scan_mean | input units | same_input_independent_reduction | Arithmetic means of all metric replicates in scan order |
| audit_scf | source_sha256 | exact | contract | SHA-256 of the original UTF-8 SCF text |
| biaxial_expansion | volume_a3 | angstrom^3 | result_identity | Basal area times axial repeat |
| boundary_motion | migration_a | angstrom | same_input_independent_reduction | Cumulative minimum-image shift after removing mean grain drift |
| boundary_projection | layer_trace | modes | result_identity | Sum of layer projector traces equals degenerate rank |
| budget_fronts | force_calls | count | contract | Chronological prefix within force budget |
| campaign_report | matched_records | exact | contract | Filter archive keys by all metadata and requested conditions |
| centroid_stability | lowest_ev_a2 | eV/angstrom^2 | result_identity | Lowest symmetric Hessian eigenvalue at each temperature |
| chain_ensemble | mean_count | chains | result_identity | Time average of the retained chain counts |
| charged_levels | intercepts_ev | eV | same_input_independent_reduction | Formation intercept with charge alignment and image correction |
| chemical_expansion | relative_volume | 1 | same_input_independent_reduction | Fractional volume change from the lowest loading |
| chemical_order | antisite_fraction | 1 | same_input_independent_reduction | Fraction of mismatched species at assigned sites |
| compare_definitions | added_nodes | exact | contract | New node identities from graph set difference |
| compare_design | history_values | objective | result_identity | Incumbent scores from the blinded measurement table |
| compare_field_runs | scratch_delta | response units | same_input_independent_reduction | Difference of from-scratch and fine-tuned holdout RMSE |
| compare_physical_records | maximum_absolute | C/m2 | same_input_independent_reduction | Infinity norm of the flattened difference |
| compare_searches | excluded | count | discrete_check | All hits plus excluded searches must exhaust each run |
| compare_selections | selected | count | contract | Per-arm selection totals across disjoint strata |
| compare_settings | mixed_reference | exact | contract | Require two known matching reference and code fields |
| compare_switching | dissipation_ev | eV | same_input_independent_reduction | Half sum of mean forward and reverse work |
| composition_equilibrium | energy_ev | eV/atom | result_identity | Phase energies weighted by equilibrium formula units |
| conditional_shape | area_fraction | 1 | result_identity | Total exposed area fraction of a closed shape |
| configuration_spectrum | weight_trace | modes | same_input_independent_reduction | Sum unfolded band weights per configuration and wave vector |
| contact_angle | angle_deg | degree | same_input_independent_reduction | Intersect least-squares circle with the surface plane |
| crack_front | interval_velocity_m_s | m/s | result_identity | Finite tip advance in angstrom per ps times 100 |
| crack_onset | onset_step | index | discrete_check | First growth at least the required extension |
| cross_verify | comparison_verdict | exact | contract | Independent nested verdict including exact discrete checks |
| curvature_response | coefficient | C | same_input_independent_reduction | Antisymmetric polarization response after homogeneous subtraction |
| decorate_sqs | occupation | count | discrete_check | Number of second-species atoms on active sites |
| defect_chemistry | charge_terms | cm^-3 | result_identity | Signed defect concentrations from integer charge states |
| defect_cycles | cycle_counts | sites | discrete_check | Set differences and intersection at consecutive cycles |
| defect_evolution | speed_m_s | m/s | result_identity | Boundary travel in angstrom per fs times 100000 |
| degradation_series | relative_volume | 1 | same_input_independent_reduction | Isolate chemical expansion on the insertion sequence |
| deletion_influence | improvement | response units | result_identity | Baseline minus deletion holdout error |
| deposit_lj | incident_m2_s | 1/(m^2 s) | same_input_independent_reduction | Number of injections per surface area and production time |
| diagnose_run | undersampled | exact | contract | Detect insufficient effective sample count |
| dielectric_partition | reconstructed_ionic | relative | result_identity | Ionic tensor minus reconstruction residual |
| dielectric_spectrum | dielectric_total | relative | result_identity | Complex electronic baseline plus ionic response |
| directional_transport | haven | 1 | result_identity | Ratio of tracer to collective directional diffusivity |
| displacement_bounds | interval_ev | eV | same_input_independent_reduction | Neighboring trials before and at the first surviving pair |
| distill_lj_pair | student_energy_rmse | eV | result_identity | Independent shifted LJ sum on held-out structures |
| edit_sites | parent_mapping | exact | contract | Child mapping restores stable parent atom identifiers |
| electrostriction | q_m4_c2 | m^4/C^2 | same_input_independent_reduction | Quadratic design pseudoinverse in engineering order |
| epitaxial_lj | energy_ev | eV | result_identity | Explicit lattice-image LJ energy at the reported film geometry |
| event_transport | collision_ps_inv | ps^-1 | result_identity | Detailed balance in the symmetrized scattering operator |
| event_windows | mode_overlap_squared | 1 | same_input_independent_reduction | Squared adjacent normalized projections |
| extend_nep4 | species | exact | contract | Parent header species union newly mapped species |
| fatigue_series | excess_fraction | 1 | same_input_independent_reduction | Independent sample mean change in defect count per site |
| fit_cell_quartic | held_max_ev_a | eV/angstrom | result_identity | Differentiate quartic directional energy on held-out frames |
| fit_cubic_landau | residual_j_m3 | J/m^3 | result_identity | Rebuild six cubic invariants including the temperature correction |
| fit_lj_beads | delta_pressure_ev_a3 | eV/angstrom^3 | same_input_independent_reduction | Difference of mean coarse and reference pressures per state |
| fit_lj_levels | low_rmse | eV | result_identity | Independent shifted LJ energy error of low-level holdout |
| fit_lj_parameters | holdout_rmse | eV | result_identity | Independent shifted LJ energy error of fitted model |
| fit_lj_residual | restored_rmse | eV | result_identity | Restore the baseline and per-element offsets on the holdout |
| fit_size_dependence | intercept_cm2_s | cm^2/s | same_input_independent_reduction | Intercept of diffusivity versus reciprocal length |
| flexoelectric_tensor | mu_c_m | C/m | same_input_independent_reduction | Pseudoinverse fit after subtracting uniform and surface responses |
| friction_size_series | force_exponent | 1 | result_identity | Regression slope of log opposing force versus log area |
| gap_candidates | sampled_gap_thz | THz | same_input_independent_reduction | Adjacent sampled band spacing |
| glass_intersection | crossover_k | K | same_input_independent_reduction | Intersection of independently regressed low and high temperature lines |
| glide_mobility | speeds_m_s | m/s | same_input_independent_reduction | OLS drift on the inclusive time window in angstrom per ps |
| grain_motion | migration_a | angstrom | result_identity | Migration after subtracting drift using tracked grain IDs |
| heat_balance | heat_flux_w_m2 | W/m^2 | same_input_independent_reduction | Mean absolute heat slope per conducting path and area |
| heat_size_scan | rectification | 1 | same_input_independent_reduction | Relative hot-cold flux difference referenced to reverse flux |
| holdout_errors | rmse | property unit | same_input_independent_reduction | Pooled component error norm per head, domain, property and unit |
| hopping_channels | distinct_m2_s | m^2/s | result_identity | Collective displacement tensor minus tracer tensor |
| hugoniostat_lj | residual_ev | eV/atom | result_identity | Rankine-Hugoniot balance with reported pressure, volume and energy |
| hugoniot | residual_ev | eV/atom | same_input_independent_reduction | Rankine-Hugoniot energy change minus compression work |
| hysteresis | width_k | K | result_identity | Difference between heating and cooling transition temperatures |
| hysteresis_work | projected_p | polarization unit | same_input_independent_reduction | Polarization projection along normalized field direction |
| indentation | projected_area_a2 | angstrom^2 | same_input_independent_reduction | Spherical contact disk from cap height |
| insertion_campaign | orbit_coverage | configurations | discrete_check | Sum orbit sizes at each loading against the binomial coefficient |
| insertion_orbits | orbit_coverage | configurations | discrete_check | Sum of occupancy multiplicities |
| inspect_labels | available | exact | contract | Energy, forces and stress flags from supplied frame fields |
| internal_partition | total | C/m^2 | result_identity | Clamped and ionic tensor sum |
| ionic_terms | total_energy | eV | result_identity | Sum real, reciprocal, self and short-range energies |
| irradiation_lj | core_barrier_ev | eV | same_input_independent_reduction | LJ energy at core radius relative to the cutoff |
| isotope_fractionation | delta_a_ev | eV | same_input_independent_reduction | Integrate negative kinetic energy over log isotope mass |
| joint_pressure | pressure_residual_gpa | GPa | result_identity | Pressure from energy derivative minus input pressure |
| kinetic_friction | dissipation_w | W | result_identity | Work rate of the opposing tangential force |
| kmc_channels | distinct_m2_s | m^2/s | result_identity | Collective displacement tensor minus tracer tensor |
| layer_registry | binding_ev_a2 | eV/angstrom^2 | same_input_independent_reduction | Energy excess divided by in-plane area |
| layered_sh | substrate_speed_m_s | m/s | same_input_independent_reduction | Transverse wave speed from shear modulus and density |
| loaded_paths | distance_a | angstrom | same_input_independent_reduction | Arc length of the fractional shift path in the supplied lattice |
| loading_response | strain_rate_per_fs | fs^-1 | same_input_independent_reduction | Engineering strain increments per output interval |
| locate_nodes | gap_thz | THz | result_identity | Independently Fourier transform the blocks at reported nodes |
| map_sites | rotated_vectors | field unit | result_identity | Parent vectors selected by the reported map then rigidly rotated |
| master_curve | reduced_hz | Hz | result_identity | Master-curve frequency times horizontal shift factor |
| mechanical_caloric | delta_s | J/(kg K) | same_input_independent_reduction | Integrate the Maxwell derivative along the applied load |
| modal_expansion | alpha_v_per_k | 1/K | result_identity | Sum mode contributions over wave vectors and branches |
| mode_continuity | lowest | matrix unit | same_input_independent_reduction | Smallest Hermitian eigenvalue in each frame |
| nonlinear_dielectric | permittivity_relative | 1 | same_input_independent_reduction | Linear block of full quadratic fit in scaled fields |
| observed_rate_coverage | observed_rate_s_inv | 1/s | same_input_independent_reduction | Sum unique discovered reference rates without duplicate hits |
| octahedral_order | cage_rotation_matrix | 1 | same_input_independent_reduction | Orthogonal alignment of paired ligand axes, independent of rotation vector branch |
| optical_derivative | d_epsilon | dimensionless | same_input_independent_reduction | Centered complex dielectric difference |
| optical_series | signed_modes | THz | same_input_independent_reduction | Signed optical series preserves unstable modes in input order |
| ordered_crystal | free_energy_ev_atom | eV/atom | result_identity | Total absolute crystal free energy per atom |
| orientation_texture | weights | 1 | same_input_independent_reduction | Input orientation weights divided by their sum |
| paired_field_response | difference_pm_v | pm/V | result_identity | Converse pm/V minus direct pC/N in equivalent SI units |
| path_resistance | distance_a | angstrom | same_input_independent_reduction | Arc length of the in-plane path in Cartesian coordinates |
| periodic_components | connected_components | exact | discrete_check | Connected component partition ignoring lattice translations |
| periodic_modulus | loss_tangent | 1 | result_identity | Loss modulus divided by storage modulus |
| phase_candidates | equilibrium_indices | exact | discrete_check | Global energy minimum belongs to the reported equilibrium set |
| phase_field_parameters | missing | exact | contract | All absent properties have an explanation and no value |
| piston_lj | energy_error_ev | eV | result_identity | Total energy increment minus boundary work |
| planar_optics | reflectance_s | 1 | same_input_independent_reduction | Fresnel s-polarized intensity for isotropic media |
| plastic_order | grain_changes | sites | discrete_check | Count changed grain assignments after stable relabelling |
| polar_order | mean_c_m2 | C/m^2 | same_input_independent_reduction | Real-space average of local vector polarizations |
| pore_grid | void_fraction | 1 | result_identity | Fraction of grid points with positive probe clearance |
| precision_difference | forces_ev_a | eV/angstrom | same_input_independent_reduction | Largest absolute force component discrepancy |
| precursor_routes | delta_ev_formula | eV/formula | result_identity | Product energy minus stoichiometric reactant energies |
| pressure_stability | eigenvalues_gpa | GPa | same_input_independent_reduction | Pressure-corrected stiffness in orthonormal Kelvin basis |
| property_gradients | total | loss | result_identity | Sum of weighted loss contributions |
| pulling_work | increments_ev | eV | same_input_independent_reduction | Harmonic spring work at fixed coordinate during each center shift |
| pyroelectric | primary | C/(m^2 K) | same_input_independent_reduction | Local derivative of clamped polarization within each phase |
| reaction_chains | gibbs_kj_mol | kJ/mol | result_identity | Convert eV per formula unit using the molar charge |
| relax_core_lj | energy_ev | eV | result_identity | Independent shifted LJ image sum after core relaxation |
| relax_registry | delta_ev | eV | result_identity | Registry Fourier energy change plus elastic link penalty |
| relaxation_time_fit | tau_ps | ps | same_input_independent_reduction | First interpolated crossing of the self correlation at 1/e |
| replica_sampling | samples | count | discrete_check | Number of retained samples after equilibration |
| research_report | markdown | exact | contract | Decode each JSON field and check the full observation sequence |
| reverse_monte_carlo | profile_cost | chi squared | result_identity | Weighted profile chi-square for unpenalized reverse Monte Carlo |
| review_properties | reviewed_ports | exact | contract | Input atom count, cell and disjoint available or skipped port sets |
| review_updates | labels_total | count | contract | Cumulative label budget including rejected updates |
| rotated_response | permittivity_relative | 1 | same_input_independent_reduction | Rotate the Cartesian dielectric tensor on both indices |
| run_campaign | attempts | count | contract | Count executed jobs and distinct successful archive receipts |
| saddle_graph | max_error_mj_m2 | mJ/m^2 | result_identity | Maximum absolute interpolation error of each referenced path |
| scan_plan | budget_used | count | contract | Planned trial count matches consumed budget |
| screen_structures | screening_order | exact | contract | Preserve candidate identifiers under input-index permutation |
| second_order | residual_c_m2 | C/m^2 | result_identity | Rebuild linear and quadratic polarization in each strain window |
| seed_intervals | standard_error | THz | same_input_independent_reduction | Independent-seed standard error of minimum signed mode |
| separation_work | work_j_m2 | J/m^2 | result_identity | Cleaved minus joined potential per area |
| series_capacitance | stack_inverse_m2_f | m^2/F | result_identity | Inverse areal capacitances in series |
| shared_matches | area_a2 | angstrom^2 | result_identity | Absolute determinant of each matched in-plane cell |
| shear_lj | energy_error_ev | eV | result_identity | Total energy increment minus shear work |
| sheet_expansion | alpha_area_per_k | 1/K | result_identity | Local quadratic area derivative divided by fitted area |
| shock_balance | speed_m_s | m/s | result_identity | OLS front position slope in angstrom per ps times 100 |
| site_equilibrium | conserved_amount | sites | result_identity | Sum site occupancies weighted by each site capacity |
| spatial_fields | bin_counts | atoms | discrete_check | Count atom labels including empty spatial bins |
| spatial_heat_balance | heat_flux_w_m2 | W/m^2 | same_input_independent_reduction | Absolute fitted heat rate over width times effective thickness |
| stacking_texture | mean_pc_m | pC/m | same_input_independent_reduction | Mean of bilinear samples at the supplied periodic stacking shifts |
| strain_coupling | strain_slopes | coefficient per strain | result_identity | Opposite strain coefficient difference divided by twice the step |
| stress_release_formation | dipole_ev | eV | same_input_independent_reduction | Host minus defect stress in eV/angstrom^3 times volume |
| stressed_separation | work_j_m2 | J/m^2 | result_identity | Stressed potential difference divided by interface area |
| subspace_topology | minimum_gap_thz | THz | same_input_independent_reduction | Minimum distance to the complementary set of branches |
| surface_diffusion | resident_msd_a2 | angstrom^2 | same_input_independent_reduction | Squared lateral displacement over continuously resident atoms and all origins |
| surface_envelope | pair_lines_j_m2 | J/m^2 | same_input_independent_reduction | Intercept and slope of each two-face excess per area |
| surface_spectrum | excess_per_thz2 | THz^-2 | result_identity | Surface spectral density minus bulk density |
| switching_history | signed_work_gpa | GPa | same_input_independent_reduction | Oriented trapezoidal integral of stress along strain history |
| ternary_solution | lever_balance | fraction | result_identity | Weighted ternary phase compositions reproduce bulk composition |
| texture_average | hill_gpa | GPa | result_identity | Midpoint of Voigt and Reuss tensors |
| texture_charges | net_charge | 1 | result_identity | Sum signed texture charges across plaquettes |
| thermal_desorption | population | atoms | result_identity | Mobile, trapped and escaped populations conserve initial loading |
| thermal_emission | spectral_weight | 1 | result_identity | Thermal line intensities plus omitted and nonpositive probability |
| tracer_network | stationary_probabilities | 1 | result_identity | Boltzmann site probabilities on the retained network |
| track_groups | partition_per_frame | exact | discrete_check | Unique track per group and persistent IDs for unchanged membership |
| traction_work | work_xyz_j_m2 | J/m^2 | same_input_independent_reduction | Componentwise line integral, GPa angstrom equals 0.1 J/m^2 |
| unwrap_berry_path | unwrapped_c_m2 | C/m^2 | result_identity | Raw polarization plus integer branch shifts in each cell |
| vacancy_series | volume_a3 | angstrom^3 | same_input_independent_reduction | Cell volume from the scalar triple product |
| verify_campaign | verdict | exact | contract | Recount all statuses and verify the aggregate verdict |
| verify_reverse_event | reverse_barriers | exact | contract | Exchange forward and reverse barriers for the paired saddle |
| vibronic_emission | debye_waller | 1 | result_identity | Zero-phonon fraction from sum of mode Huang-Rhys factors |
| wall_endpoints | accepted_count | count | discrete_check | Count accepted endpoint perturbations |
| wall_gradient | gradient_j_m2 | J/m^2 | result_identity | Wall gradient penalty times profile integral |
| wall_kinetics | rates_hz | Hz | result_identity | Transition-state rate using each reported barrier |
| wall_mobility | slope_m_s_per_drive | (m/s)/drive | result_identity | Regression of steady velocities against applied drive |
| wall_pinning | residence_ps | ps | result_identity | Time integral of defect contact indicator |
| wetting_series | equilibrium_angle_deg | degree | result_identity | Average fitted angle after equilibration |
| wigner_conductivity | total_w_mk | W/(m K) | result_identity | Population and coherence tensor sum |
| window_coverage | directional_overlap | 1 | same_input_independent_reduction | Directional histogram intersection equals one minus total variation |
