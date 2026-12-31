# Mode-specific real-material comparisons

Run each deck from its own clean copy. An installed CANVAS is required.
Separate Python environments can run the CANVAS deck and the LAMMPS reference.

| Directory | Command and primary output |
| --- | --- |
| ifc_Si | python roundtrip.py and python dos.py → roundtrip.json and dos_comparison.json. Requires Phonopy, phono3py, h5py and SciPy. |
| relax_Ar | python run.py → comparison.json. Compares seven constrained relaxations with the exact shifted LJ minimum. |
| defect_vacancy_Al, defect_divacancy_Al | canvas task.in → sample_defects.json. See archived independent LAMMPS minimizations. |
| defect_families | Run all .in decks in Al and NiAl separately, then python reference.py from defect_families → comparison.json. The reference needs ASE and LAMMPS with EAM and MEAM. |
| surface_binding_C, surface_cleavage_C, surface_exfoliation_C | canvas task.in → sample_surface.json. Rigid AB graphitic stacks with matched pair LJ. |
| fracture_relaxed_Cu, fracture_adaptive_Cu | canvas task.in → sample_fracture.json. Compare traction at the same accepted displacement grid. |
| interface_relaxed_CuNi | canvas task.in → sample_interface.json. Compare adhesion at all four translations. |
| segregation_relaxed_CuNi | canvas task.in → sample_segregation.json. Site 31 defines zero. |
| battery_LixCoO2 | canvas --run task.json → sample_battery.json. Applies a hull analysis to five archived DFT energies. |
| sw_Si, tersoff_Si, meam_Cu, meam_SiC, meam_NiAl | canvas --run task.in --result-file result.json → JSON receipt and force/stress NPZ. |
| unfolding_C | python run.py → output/comparison.json. Requires phono3py with its Rust phonon solver. |
| toec_diamond, sscha_Al | python check.py → comparison.json. Independent postprocessing of archived states. |

[Worked manual chapter](../../manual/tutorials/mode_independent.md) ·
Unrounded results and reference provenance (local archive `benchmark/documentation/tutorials/mode-runs/followup/README.md`)
