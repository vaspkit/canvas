"""Discover task manifests while retaining historical default filenames."""

from pathlib import Path

TASK_FILENAMES = ("task.in", "task.json", "INPUT.in", "input.json")


def discover_task_file(directory=None):
    """Return the highest-priority existing default, or the new INI default.

    Explicit user paths must bypass this function. Selection is deterministic;
    parsing errors in the chosen file never trigger a fallback to another deck.
    """
    base = Path.cwd() if directory is None else Path(directory)
    for name in TASK_FILENAMES:
        path = base / name
        if path.is_file():
            return path
    return base / TASK_FILENAMES[0]


def check_output_path(output, inputs):
    """Reject paths that alias an input, including hard links."""
    output = Path(output).expanduser()
    if output.is_dir():
        raise ValueError(f"Expected a file output path: {output}")
    resolved = output.resolve()
    for name in inputs:
        if name is None:
            continue
        source = Path(name).expanduser()
        if resolved == source.resolve() or (
            output.exists() and source.exists() and output.samefile(source)
        ):
            raise ValueError(f"Output path would replace an input: {output}")
    return output


def overwrite_enabled(settings):
    """Read the result policy without allowing contradictory aliases."""
    values = [settings[key] for key in ("overwrite_results", "overwrite") if key in settings]
    if any(type(value) is not bool for value in values):
        raise ValueError("overwrite_results must be boolean")
    if len(set(values)) > 1:
        raise ValueError("Conflicting overwrite_results and overwrite")
    return values[0] if values else True


def check_results(settings, *, sources=(), resume=False, receipt=None):
    """Preflight declared artifacts before opening any output stream."""
    from canvas.io.logger import resolve_output_logfile, trajectory_interval

    replace = overwrite_enabled(settings)
    restart = resume or settings.get("resume_calc") or settings.get("resume")
    inputs = list(sources)
    for key in ("gpw_basis_file", "gpw_potential_file",
                "vasp_binary", "incar_file", "kpoints_file", "potcar_file",
                "vasp_mpi_launcher", "input_structure", "potential_file", "potential_path", "final_input",
                "initial_structure", "polar_reference", "born_file", "switch_start", "wall_start", "wall_final", "slide_surface", "polar_trajectory", "polar_grid_file", "reference_file", "plot_config_file", "training_file",
                "validation_file", "train_file", "valid_file", "pt_train_file",
                "pt_valid_file", "test_file", "input_file", "input_fc_file"):
        value = settings.get(key)
        if isinstance(value, (str, Path)) and value:
            inputs.append(value)
    if settings.get("potential_type") == "hyff" and settings.get("potential_file"):
        inputs.append(Path(settings["potential_file"]).with_suffix(".json"))
    task = settings.get("task_type")
    if isinstance(task, (tuple, list)):
        task = task[0] if len(task) == 1 else None
    if task == "train":
        for files in settings.get("additional_heads", {}).values():
            inputs.extend(files.values())
    if task == "neb" and isinstance(settings.get("final_structure"), (str, Path)):
        inputs.append(settings["final_structure"])
    checkpoint_tasks = {
        "md", "phonon", "neb", "eos", "soec", "toec", "gsfe", "tensile", "anharmonic",
    }
    default = "checkpoint.json" if task in checkpoint_tasks else None
    if task == "mc":
        default = f"{settings.get('output_prefix', 'mc')}_checkpoint.json"
    saved = settings.get("checkpoint_file", default)
    if task == "akmc":
        directory = Path(settings.get("output_dir", ".")).expanduser()
        saved = directory / (saved or "checkpoint.json")
        check_output_path(saved, inputs)
    if saved and isinstance(saved, (str, Path)):
        from canvas.io.checkpoint import resolve_checkpoint_read_path

        legacy = ("CHECKPOINT_TOEC.json", "CHECKPOINT.json") if task == "toec" else ("CHECKPOINT.json",)
        checkpoint = resolve_checkpoint_read_path(saved, legacy_names=legacy)
        inputs.extend((saved, checkpoint))
        if not restart and checkpoint.is_file():
            raise FileExistsError(f"Protected checkpoint: {checkpoint}. Use --resume")

    outputs = []
    if task == "single_point" and settings.get("all_frames"):
        outputs.append(f"{settings.get('output_prefix', 'canvas')}_frames.json")
    if task in {"acoustics", "vibronic", "diffraction", "mode_coupling",
                "hydrogen", "cluster_expansion", "dislocation", "markov", "microkinetics"}:
        prefix = settings.get("output_prefix", "canvas")
        outputs.append(f"{prefix}_{task}.json")
        if task == "diffraction":
            outputs.append(f"{prefix}_diffraction.dat")
    if task == "akmc":
        prefix = settings.get("output_prefix", "akmc")
        outputs.extend(directory / f"{prefix}_{name}" for name in (
            "report.json", "catalog.json", "events.dat", "trajectory.extxyz",
        ))
    if task == "piezoelectricity":
        from canvas.io.plot_config import load_plot_config
        from canvas.piezoelectricity.schema import plot_names

        prefix = settings.get("output_prefix", "canvas")
        outputs.extend(f"{prefix}_{name}" for name in (
            "reference.vasp", "piezoelectricity.json", "piezoelectricity_samples.dat",
        ))
        if settings.get("calculate_elastic", True):
            outputs.append(f"{prefix}_directions.dat")
        if settings.get("calculate_dielectric"):
            outputs.append(f"{prefix}_gamma_checkpoint.json")
        config = load_plot_config(settings, launch_dir=settings.get("__config_directory__"))
        if config["auto_plot"]:
            for name in plot_names(settings):
                path = config.output_path(f"{prefix}_piezoelectricity_{name}.pdf")
                outputs.append(path)
                if config["export_plot_data"] or receipt:
                    outputs.append(str(path) + ".plot.json")
    if task in ("polarization", "ferroelectricity"):
        prefix = settings.get("output_prefix", "canvas")
        outputs.append(f"{prefix}_{task}.json")
        mode = settings.get("fe_mode")
        if settings.get("export_born"):
            outputs.append(f"{prefix}_BORN")
        if mode in ("field_scan", "hysteresis"):
            outputs.append(f"{prefix}_field.extxyz")
        if mode in ("phase_transition", "electrocaloric") and not settings.get("polar_grid_file"):
            outputs.append(f"{prefix}_polar_grid.json")
        if mode == "temperature_scan" and not settings.get("polar_trajectory"):
            outputs.append(f"{prefix}_polar.extxyz")
            if not restart:
                outputs.append(f"{prefix}_polar_checkpoint.json")
        if mode == "hysteresis":
            outputs.append(f"{prefix}_loop.dat")
            if not restart:
                outputs.append(f"{prefix}_loop_checkpoint.json")
        if mode in ("domain_wall", "wall_migration"):
            outputs.extend(f"{prefix}_bulk_{tag}.vasp" for tag in ("a", "b"))
            stability = settings.get("wall_stability", "auto")
            if stability == "gamma" or (stability == "auto" and mode == "wall_migration"):
                outputs.append(f"{prefix}_wall_stability.json")
                tags = ["parent_a", "parent_b"]
                if mode == "wall_migration":
                    tags.extend(("start", "final"))
                outputs.extend(f"{prefix}_{tag}_gamma_checkpoint.json" for tag in tags)
            for n in settings.get("wall_periods", [4]):
                outputs.append(f"{prefix}_{n}_initial.vasp")
                if settings.get("wall_relax", True):
                    outputs.append(f"{prefix}_{n}_wall.vasp")
            if mode == "wall_migration":
                outputs.extend(f"{prefix}_{name}" for name in (
                    "final.vasp", "images.extxyz", "walls.dat", "ci_mep.dat",
                    "ci_report.txt", "ci_ts_poscar.vasp", "ci_trajectory.extxyz",
                    "ci_checkpoint.json",
                ))
        if mode == "sliding":
            for i in range(len(settings.get("field_values") or [0])):
                outputs.extend(
                    f"{prefix}_{i:03d}_ci_{name}" for name in (
                        "report.txt", "mep.dat", "trajectory.extxyz",
                        "ts_poscar.vasp", "checkpoint.json", "path.extxyz",
                    )
                )
        if mode in ("soft_mode", "switching"):
            outputs.extend([f"{prefix}_minus.vasp", f"{prefix}_plus.vasp"])
        if mode == "soft_mode" or settings.get("response_mode") in ("lattice", "full"):
            outputs.append(f"{prefix}_gamma_checkpoint.json")
        if mode == "switching":
            for end in ("minus", "plus"):
                outputs.extend(
                    f"{prefix}_{end}_{name}" for name in (
                        "trajectory.extxyz", "relaxed.vasp", "report.txt",
                        "relax_convergence.dat", "relax_report.txt", "checkpoint.json",
                    )
                )
            outputs.extend(
                f"{prefix}_ci_{name}" for name in (
                    "report.txt", "mep.dat", "trajectory.extxyz",
                    "ts_poscar.vasp", "checkpoint.json",
                )
            )
        from canvas.io.plot_config import load_plot_config

        config = load_plot_config(settings, launch_dir=settings.get("__config_directory__"))
        if config["auto_plot"]:
            if task == "polarization":
                plots = ["born", "polarization"]
                if settings.get("pbc_dimension", 3) == 3 and (
                    not settings.get("born_file")
                    or settings.get("response_mode") in ("lattice", "full")
                ):
                    plots.append("dielectric")
                if settings.get("response_mode") in ("lattice", "full"):
                    plots.append("gamma")
            else:
                plots = ["ferroelectricity_energy", "ferroelectricity_polarization"]
                if mode in ("field_scan", "hysteresis"):
                    plots.append("ferroelectricity_strain")
                if mode in ("domain_wall", "wall_migration"):
                    plots = ["ferroelectricity_wall_profile"]
                    if settings.get("wall_relax", True):
                        plots.append("ferroelectricity_wall_energy")
                    if mode == "wall_migration":
                        plots.extend(("ferroelectricity_wall_path",
                                      "ferroelectricity_wall_centers"))
                if mode == "phase_transition":
                    plots = ["ferroelectricity_" + key for key in (
                        "order", "lattice", "susceptibility", "electric_energy",
                        "distribution", "intervals",
                    )]
                if mode == "electrocaloric":
                    plots = ["ferroelectricity_" + key for key in (
                        "mass_dipole", "derivative", "heat_capacity", "entropy", "adiabatic",
                    )]
                    if settings.get("ec_ramp_steps"):
                        plots.append("ferroelectricity_switch_temperature")
                if mode == "temperature_scan":
                    plots = ["ferroelectricity_" + key for key in
                             ("polar_time", "polar_temperature", "pyroelectric")]
                if mode == "local_polarization":
                    plots = ["ferroelectricity_" + key for key in
                             ("vectors", "domains", "wall_profile")]
                if mode == "sliding":
                    plots.extend(f"ferroelectricity_{key}" for key in (
                        "spacing", "barriers", "registry_energy", "registry_pz",
                    ))
                if mode == "landau":
                    plots.append("ferroelectricity_landau")
            for name in plots:
                path = config.output_path(f"{prefix}_{name}.pdf")
                outputs.append(path)
                if config["export_plot_data"] or receipt:
                    outputs.append(str(path) + ".plot.json")
    interval = settings.get("print_interval", 2)
    stride = trajectory_interval(settings, interval)
    if not settings.get("quiet", False) and (interval > 0 or stride > 0):
        outputs.append(resolve_output_logfile(settings))
    if receipt:
        outputs.append(receipt)
    if task == "md":
        prefix = settings.get("output_prefix", "md")
        outputs.extend((f"{prefix}_summary.txt", f"{prefix}_trajectory.extxyz"))
    if task == "relax":
        from canvas.settings import DEFAULT_RELAXED_STRUCTURE

        prefix = settings.get("output_prefix", "relax")
        outputs.append(f"{prefix}_relax_convergence.dat")
        if not settings.get("output_report"):
            outputs.append(f"{prefix}_relax_report.txt")
        if settings.get("auto_plot", True) and not settings.get("output_plot"):
            outputs.append(f"{prefix}_relax.pdf")
        if settings.get("output_structure") is None and settings.get("print_interval", 1) > 0:
            outputs.append(DEFAULT_RELAXED_STRUCTURE)
    # Engines derive these artifacts even when no explicit path is supplied.
    prefix = str(settings.get("output_prefix", "CANVAS"))
    if task == "fracture":
        from canvas.io.plot_config import load_plot_config
        from canvas.io.plot_data import archive_enabled

        stem = str(settings.get("output_prefix", "canvas"))
        outputs.extend((f"{stem}_fracture.json", f"{stem}_fracture_report.txt"))
        labels = ("clean", "solute") if settings.get("solute_sites") else ("clean",)
        for label in labels:
            key = f"{stem}_{label}"
            outputs.extend((f"{key}.extxyz", f"{key}_fracture.dat"))
            if settings.get("relax_atoms"):
                outputs.extend((f"{key}_path.extxyz", f"{key}_relaxation.dat",
                                f"{key}_planes.dat"))
        config = load_plot_config(
            settings, launch_dir=settings.get("__config_directory__")
        )
        if config["auto_plot"]:
            for prop in ("energy", "traction"):
                path = config.output_path(f"{stem}_fracture_{prop}.pdf")
                outputs.append(path)
                if receipt or archive_enabled(config["export_plot_data"]):
                    outputs.append(str(path) + ".plot.json")
    if task in {"eos", "soec", "toec", "gsfe", "neb", "qha"}:
        suffixes = {
            "eos": ("eos_data.dat", "eos_report.txt", "eos_curve.pdf"),
            "soec": ("soec_tensors.dat", "soec_report.txt", "soec_fits.pdf"),
            "toec": ("toec_tensors.dat", "toec_report.txt", "toec_fits.pdf"),
            "gsfe": ("gsfe_grid.grd", "gsfe_report.txt", "gsfe.pdf"),
            "neb": ("mep.dat", "report.txt", "mep.pdf"),
            "qha": ("qha_fv_curves.dat", "qha_report.txt", "qha_summary.pdf"),
        }
        prefix = str(settings.get("output_prefix", {"neb": "neb", "qha": "qha"}.get(task, "CANVAS")))
        stem = "" if task == "qha" and not prefix else f"{prefix}_"
        data, report, plot = suffixes[task]
        outputs.append(stem + data)
        outputs.append(settings.get("output_report") or settings.get(f"output_{task}_file")
                       or stem + report)
        if task == "eos":
            from canvas.io.plot_config import load_plot_config
            from canvas.io.plot_export import EOS_PROPERTIES, property_paths

            config = load_plot_config(
                settings, launch_dir=settings.get("__config_directory__")
            )
            if config["auto_plot"]:
                path = Path(settings.get("output_plot") or settings.get("output_eos_plot")
                            or stem + plot)
                if not path.suffix or config.sources["figure_format"] != "builtin":
                    path = config.output_path(path)
                paths = property_paths(path, EOS_PROPERTIES, config)
                outputs.extend(paths)
                if config["export_plot_data"] or receipt or settings.get("result_json_file"):
                    outputs.extend(str(p) + ".plot.json" for p in paths)
        elif settings.get("auto_plot", True):
            outputs.append(settings.get("output_plot") or settings.get(f"output_{task}_plot")
                           or stem + plot)
        if task == "gsfe" and settings.get("calc_polarization"):
            from canvas.io.plot_config import load_plot_config

            outputs.append(stem + "gsfe_polarization.json")
            config = load_plot_config(
                settings, launch_dir=settings.get("__config_directory__")
            )
            if config["auto_plot"]:
                main = Path(settings.get("output_plot") or stem + plot)
                for axis in ("x", "y", "z", "_vector"):
                    name = main.with_name(f"{main.stem}_p{axis}.pdf")
                    outputs.append(config.output_path(name))
        if task == "neb":
            outputs.append(stem + "trajectory.extxyz")
        elif task == "qha":
            outputs.extend((stem + "qha_thermal_expansion.dat", stem + "qha_thermo_properties.dat"))
    if task == "atomistic" and saved:
        outputs.extend((f"{prefix}_atomistic.json", f"{prefix}_HILLS"))
    if task == "phonon":
        stem = "" if prefix.lower() in ("", "none", "false") else f"{prefix}_"
        outputs.extend(stem + name for name in (
            "phonon_band.dat", "phonon_modes.txt", "phonon_modes_irreps.txt",
        ))
        if not settings.get("input_fc_file") or settings.get("output_fc_file"):
            outputs.append(settings.get("output_fc_file") or stem + "force_constants.txt")
    if task == "unfolding" and settings.get("unfold_band", True):
        outputs.append(f"{prefix}_phonon_ebs.dat")
    for key, path in settings.items():
        if not isinstance(path, (str, Path)) or str(path).lower() in ("", "none", "null"):
            continue
        if key == "final_structure" and task == "neb":
            continue
        if key == "output_plot" and not settings.get("auto_plot", True):
            continue
        if key in {"output_dir", "output_directory"}:
            if not replace and not restart and Path(path).exists():
                raise FileExistsError(f"Output already exists: {path}")
        elif key in {"result_json_file", "final_structure", "output_report", "output_plot",
                     "output_structure", "output_trajectory", "output_traj", "output_fc_file", "output_file",
                     "output_data", "output_band", "output_dos"}:
            outputs.append(path)
    for path in outputs:
        target = check_output_path(path, inputs)
        if target.is_symlink():
            raise ValueError(f"Output is a symbolic link: {target}")
        if not replace and not restart and target.exists():
            raise FileExistsError(f"Output already exists: {target}")
