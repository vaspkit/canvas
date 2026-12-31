"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.md.__main__
Author: CANVAS Core Development Team

Standalone Command-Line Interface (CLI) for Molecular Dynamics.

Supported Workflows:
====================
1. Disk-level Trajectory Concatenation:
   - Streams and stitches multiple .extxyz files sequentially onto disk.
   - python -m canvas.md --traj run1.extxyz run2.extxyz --concat-out merged.extxyz

2. Offline Trajectory Post-Processing & Transport/Structural Analysis:
   - Computes Mean Squared Displacement (MSD), self-diffusion coefficient D, and R^2.
   - Computes partial pair distribution functions (RDF) and cumulative coordination numbers.
   - python -m canvas.md --traj merged.extxyz --dt 0.5 --msd H --rdf Fe H --plot
   - python -m canvas.md --analysis msd --plot-only --plot-data md_msd.json

3. Live Molecular Dynamics Simulation:
   - Loads POSCAR and MLIP checkpoint (e.g., MACE).
   - Executes NVE, NVT (Bussi, NHC, Langevin), or NPT (MTK, Berendsen) dynamics.
   - python -m canvas.md -p POSCAR -m mace.model -d cuda --ensemble nvt_bussi --steps 2000 --plot
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from pathlib import Path
import sys
from typing import Any, Dict

from canvas.cli.module import add_json_cli_options, handle_module_cli
from canvas.core.structure import read_poscar
from canvas.md.engine import MDEngine
from canvas.md.plotter import MDPlotter
from canvas.md.result import MDResult
from canvas.md.trajectory import concat_extxyz_files, read_pcdat
from canvas.md.analysis import _to_json, evaluate_analysis
from canvas.md.profiles import trajectory_quality
from canvas.md.schema import ANALYSIS_OUTPUT_NAMES
from canvas.md.transport import fit_msd_window, compute_arrhenius_analysis
from canvas.potentials.mlip.mace import MACEPotential


ANALYSIS_CHOICES = (*ANALYSIS_OUTPUT_NAMES, "pcdat", "transport_pool")


def build_cli_parser() -> argparse.ArgumentParser:
    """Constructs and configures the command-line argument parser for the MD module."""
    parser = argparse.ArgumentParser(
        prog="python -m canvas.md",
        description="CANVAS Molecular Dynamics CLI Suite for simulation and trajectory analysis.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Mode Dispatch & Trajectory File I/O
    mode_group = parser.add_argument_group("Workflow Mode & Trajectory Paths")
    mode_group.add_argument(
        "--traj",
        type=str,
        nargs="+",
        metavar="FILE",
        help="Saved CANVAS ExtXYZ trajectories; XDATCAR is also accepted.",
    )
    mode_group.add_argument(
        "--concat-out",
        type=str,
        default=None,
        metavar="OUTFILE",
        help="Target destination path for low-memory disk-level streaming concatenation.",
    )

    # Offline Post-Processing & Transport Parameters
    analysis_group = parser.add_argument_group("Offline Analysis Controls")
    analysis_group.add_argument(
        "--msd",
        type=str,
        default=None,
        metavar="ELEMENT",
        help="Target chemical element symbol (e.g., 'H', 'Li') to compute Mean Squared Displacement.",
    )
    analysis_group.add_argument(
        "--rdf",
        type=str,
        nargs=2,
        default=None,
        metavar=("CENTER", "NEIGHBOR"),
        help="Compute partial RDF g(r) between CENTER and NEIGHBOR species (e.g., --rdf Fe H).",
    )
    from canvas.core.parameters import EXECUTION_SPECS
    from canvas.md.request import TRAJECTORY_SPECS

    for spec in EXECUTION_SPECS:
        analysis_group.add_argument(
            "--" + spec.name.replace("_", "-"), type=spec.type,
            default=argparse.SUPPRESS, choices=spec.choices,
            help=spec.description,
        )
    for spec in TRAJECTORY_SPECS:
        analysis_group.add_argument(
            "--" + spec.name.replace("_", "-"),
            type=spec.type, default=spec.default, choices=spec.choices,
            help=spec.description,
        )

    # Live Molecular Dynamics Simulation Controls
    sim_group = parser.add_argument_group("Live Simulation Controls")
    sim_group.add_argument(
        "-p", "--poscar",
        type=str,
        default="POSCAR",
        help="Path to the initial crystal structure file (POSCAR format).",
    )
    sim_group.add_argument(
        "-m", "--model",
        type=str,
        default="mace.model",
        help="Path to the trained machine-learning interatomic potential checkpoint (.model / .pt).",
    )
    sim_group.add_argument(
        "-d", "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda", "mps"],
        help="Hardware acceleration backend for neural network potential evaluation.",
    )
    sim_group.add_argument(
        "--ensemble",
        type=str,
        default="nvt_bussi",
        help="Statistical mechanical ensemble (e.g., nve, nvt_bussi, nvt_nhc, nvt_langevin, npt_mtk).",
    )
    sim_group.add_argument(
        "--cell-mode", type=str, default="isotropic",
        help="MTK NPT/NPH cell dynamics: isotropic/iso, anisotropic/aniso, or flexible/tri.",
    )
    sim_group.add_argument(
        "--steps",
        type=int,
        default=1000,
        help="Total number of production MD integration steps.",
    )
    sim_group.add_argument(
        "--resume", action="store_true", help="Resume an existing full-state checkpoint.",
    )
    sim_group.add_argument(
        "--checkpoint-file", default="checkpoint.json", help="MD checkpoint path.",
    )
    sim_group.add_argument(
        "--checkpoint-interval", type=int, default=100,
        help="Integration steps between checkpoint writes.",
    )
    sim_group.add_argument(
        "--equil-steps",
        type=int,
        default=0,
        help="Number of initial preheating/equilibration steps before production recording.",
    )
    sim_group.add_argument(
        "--temp",
        type=float,
        default=300.0,
        help="Thermodynamic target temperature in Kelvin (K).",
    )
    sim_group.add_argument(
        "--press",
        type=float,
        default=0.0,
        help="Thermodynamic target external hydrostatic pressure in GPa.",
    )
    sim_group.add_argument(
        "--prefix",
        type=str,
        default="md",
        help="File prefix for simulation output artifacts.",
    )
    for option in ("species", "atoms", "x-range", "y-range", "z-range"):
        sim_group.add_argument(f"--select-{option}",default=None,help="Unified static atom selection; semicolons split groups.")
    sim_group.add_argument("--plot-config-file",default=None,help="Explicit INI/JSON plot file replacing automatic discovery.")
    sim_group.add_argument("--no-plots",action="store_true",help="Disable automatic PDF output for live MD.")
    sim_group.add_argument(
        "--plot",
        action="store_true",
        help="Render and export diagnostic plots upon completion.",
    )

    # Additive generic advanced-analysis CLI; does not change existing flags.
    replot_mode = analysis_group.add_mutually_exclusive_group()
    replot_mode.add_argument(
        "--plot-only", action="store_true",
        help="Render plots from a saved JSON result supplied with --plot-data.",
    )
    replot_mode.add_argument(
        "--plot-analysis-from", metavar="JSON",
        help="Render a saved analysis result without reading a trajectory.",
    )
    analysis_group.add_argument(
        "--plot-data", metavar="JSON",
        help="Saved CANVAS analysis result for --plot-only.",
    )
    analysis_group.add_argument(
        "--plot-output", metavar="FILE", help="Plot file or MD property filename prefix.",
    )
    analysis_group.add_argument(
        "--analysis", choices=ANALYSIS_CHOICES,
        help="Select an analysis to run or identify the type of saved plot data.",
    )
    analysis_group.add_argument('--analysis-params', default='{}', metavar='JSON',
                                help='JSON keyword object for --analysis; prefix a JSON filename with @.')
    analysis_group.add_argument('--analysis-out', default=None, metavar='FILE',
                                help='Output JSON filename for results; defaults to PREFIX_METHOD.json.')
    analysis_group.add_argument(
        "--result-envelope", action="store_true",
        help="Write the same property/result object as a JSON MD request.",
    )
    return parser


def _run_analysis(args, result=None, *, validate_only=False):
    """Resolve analysis from the same Python methods used by live MD results."""
    parameter_text = args.analysis_params
    parameter_file = parameter_text[1:] if parameter_text.startswith("@") else None
    if parameter_file is not None:
        parameter_text = Path(parameter_file).expanduser().read_text(encoding="utf-8")
    kwargs = json.loads(parameter_text)
    if not isinstance(kwargs,dict):
        raise ValueError("--analysis-params needs a JSON object.")
    if args.analysis == "arrhenius" and result is None:
        # The public analysis method accepts temperatures_k, while the
        # standalone numerical function uses temperature_k for the same vector.
        if "temperatures_k" in kwargs:
            if "temperature_k" in kwargs:
                raise ValueError("Specify only one temperature array.")
            kwargs["temperature_k"] = kwargs.pop("temperatures_k")
        if "filename" in kwargs and {"temperature_k", "diffusion_cm2_s"} & kwargs.keys():
            raise ValueError("Supply a table or explicit Arrhenius arrays, not both.")
    from canvas.io.config_paths import check_output_path
    from canvas.workflow.artifacts import atomic_write

    target = check_output_path(
        args.analysis_out or f"{args.prefix}_{args.analysis}.json",
        [*(args.traj or ()), args.velocity_file, args.plot_config_file,
         parameter_file, kwargs.get("filename"), kwargs.get("msd_file"),
         kwargs.get("output")],
    )
    # Resolve plot inputs before publishing a result. A missing explicit
    # preset must not leave an apparently successful analysis on disk.
    if args.plot or (validate_only and args.plot_config_file):
        from canvas.io.plot_config import load_plot_config

        plot_config = load_plot_config({"plot_config_file": args.plot_config_file})
    if validate_only:
        standalone = {"pcdat", "trajectory_quality", "msd_fit", "arrhenius"}
        if not args.traj and args.analysis not in standalone:
            raise ValueError("This analysis needs --traj.")
        if not args.traj and args.analysis == "msd_fit" and not kwargs.get("msd_file"):
            raise ValueError("Standalone msd_fit requires msd_file.")
        if (args.analysis == "pcdat" or (
                args.analysis == "trajectory_quality" and not args.traj
        )) and not kwargs.get("filename"):
            raise ValueError(f"{args.analysis} requires filename.")
        inputs = (
            *(args.traj or ()), args.velocity_file, kwargs.get("filename"),
            kwargs.get("msd_file"),
        )
        for name in inputs:
            if name is not None and not Path(name).expanduser().is_file():
                raise FileNotFoundError(f"Analysis input not found: {name}")
        print(f">>> [CANVAS] MD analysis request validated: {args.analysis}")
        return
    if args.analysis == "pcdat":
        computed = read_pcdat(**kwargs)
    elif args.analysis == "transport_pool":
        from canvas.md.transport_convergence import pool_transport

        if result is None:
            raise ValueError("Transport pooling needs independent ExtXYZ files via --traj.")
        computed = pool_transport(result, **kwargs)
    elif args.analysis == "trajectory_quality" and result is None:
        computed = trajectory_quality(**kwargs)
    elif args.analysis == "msd_fit" and result is None:
        data = np.loadtxt(kwargs.pop("msd_file"),ndmin=2)
        computed = fit_msd_window(data[:,0],data[:,1:4],**kwargs)
    elif args.analysis == "arrhenius" and result is None:
        if "filename" in kwargs:
            table = np.loadtxt(kwargs.pop("filename"),ndmin=2)
            computed = compute_arrhenius_analysis(table[:,0],table[:,1],**kwargs)
        else:
            computed = compute_arrhenius_analysis(**kwargs)
    elif result is None:
        raise ValueError("This analysis needs --traj.")
    else:
        computed = evaluate_analysis(result,args.analysis,kwargs)
    output = computed
    if getattr(args, "analysis_envelope", False):
        output = {"property": args.analysis, "result": computed}
    atomic_write(target, _to_json(output))
    print(f"[CANVAS MD CLI] Saved {args.analysis} results to {target}")
    if args.plot:
        plot_result = None if args.analysis == "transport_pool" else result
        plotter = MDPlotter(plot_result, plot_config)
        for path in plotter.plot_analysis(args.analysis,computed,target.with_suffix("")):
            print(f"[CANVAS MD CLI] Saved plot to {path}")


def main() -> None:
    """Main execution dispatcher for the CANVAS MD CLI tool."""
    return _run_cli()


def _run_cli(argv=None, *, analysis_envelope=False, validate_only=False):
    tokens = list(sys.argv[1:] if argv is None else argv)
    offline = any(
        token == flag or token.startswith(flag + "=")
        for flag in ("--analysis", "--plot-only", "--plot-analysis-from", "--concat-out")
        for token in tokens
    )
    if offline:
        validate_only = validate_only or any(
            flag in tokens for flag in ("--validate-only", "--check")
        )
        tokens = [token for token in tokens if token not in ("--validate-only", "--check")]
    handled = handle_module_cli('md', tokens)
    if handled is not None:
        raise SystemExit(handled)

    parser = build_cli_parser()
    add_json_cli_options(parser, 'md')
    args = parser.parse_args(tokens)
    args.analysis_envelope = analysis_envelope or args.result_envelope

    from canvas.core.execution import execution_context
    from canvas.core.parameters import EXECUTION_SPECS
    from canvas.md.request import analysis_resources

    requested = {
        spec.name: getattr(args, spec.name) for spec in EXECUTION_SPECS
        if hasattr(args, spec.name)
    }
    if requested and (not args.analysis or args.plot_only or args.plot_analysis_from
                      or args.concat_out):
        parser.error("Offline execution options require --analysis.")
    try:
        resources = analysis_resources(args.analysis, requested)
    except ValueError as exc:
        parser.error(str(exc))
    with execution_context(resources):
        return _dispatch_cli(args, parser, validate_only)


def _dispatch_cli(args, parser, validate_only):
    """Keep the selected resources active through loading and computation."""

    if args.plot_only and not args.plot_data:
        parser.error("--plot-only requires --plot-data JSON.")
    if args.plot_data and not args.plot_only:
        parser.error("--plot-data requires --plot-only.")
    plot_data = args.plot_data if args.plot_only else args.plot_analysis_from
    if args.plot_output and not plot_data:
        parser.error("--plot-output requires saved plot data.")
    if plot_data:
        if args.traj:
            parser.error("Saved-result plotting cannot be combined with --traj.")
        try:
            from canvas.io.replot import render_request

            outputs = render_request(dict(
                plot_request_version=1, plot_data=plot_data, analysis=args.analysis,
                plot_config_file=args.plot_config_file, plot_output=args.plot_output,
            ), validate_only=validate_only)
            for output in outputs:
                print(f"[CANVAS MD CLI] Saved plot to {output}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(str(exc))
        return

    # Branch 1: Disk Concatenation
    if args.traj and args.concat_out:
        if validate_only:
            from canvas.md.trajectory import inspect_extxyz_segments

            print(inspect_extxyz_segments(args.traj))
            return
        print(f"[CANVAS MD CLI] Concatenating {len(args.traj)} trajectory files into: '{args.concat_out}'...")
        try:
            concat_extxyz_files(
                input_files=args.traj,
                output_file=args.concat_out,
                drop_first_frame_on_continuation=None,
            )
            print("[CANVAS MD CLI] Trajectory concatenation completed successfully.")
        except Exception as exc:
            sys.stderr.write(f"[FATAL ERROR] Concatenation failed: {exc}\n")
            sys.exit(1)
        return

    if args.analysis and not args.traj:
        try:
            _run_analysis(args, validate_only=validate_only)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(str(exc))
        return

    # Branch 2: Offline Analysis
    if args.traj:
        try:
            xdatcar = args.traj_format == "xdatcar" or (
                args.traj_format == "auto" and Path(args.traj[0]).name.upper().startswith("XDATCAR"))
            interval = args.traj_interval
            if interval < 1 or args.skip_steps < 0 or args.stride < 1:
                raise ValueError("Trajectory interval and stride must be positive and skipped steps nonnegative.")
            if args.frame_start is not None and args.frame_start<1:
                raise ValueError("Frame start is one-based.")
            if args.frame_start is not None and args.skip_steps:
                raise ValueError("Choose either --frame-start or --skip-steps.")
            step = args.dt if args.frame_spacing is None else args.frame_spacing/interval
            if not np.isfinite(step) or step<=0:
                raise ValueError("Saved-frame spacing must be positive.")
            skip = args.skip_steps//interval if args.frame_start is None else args.frame_start-1
            if args.frame_end is not None and args.frame_end<=skip:
                raise ValueError("Frame end must include at least one frame.")
            if args.analysis == "transport_pool" and (xdatcar or len(args.traj) < 2):
                raise ValueError("Transport pooling requires at least two ExtXYZ files.")
            if validate_only:
                if xdatcar and len(args.traj) != 1:
                    raise ValueError("Provide one XDATCAR per analysis.")
                if not xdatcar and args.velocity_file:
                    raise ValueError("Indexed velocity files require XDATCAR input.")
                if (len(args.traj) > 1 and args.analysis != "transport_pool"
                        and (args.frame_start is not None or args.frame_end is not None)):
                    raise ValueError("Explicit frame bounds require a single trajectory file.")
                _run_analysis(args, validate_only=True)
                return
            if xdatcar:
                if len(args.traj)!=1:
                    raise ValueError("Provide one XDATCAR per analysis.")
                result = MDResult.from_xdatcar(args.traj[0],step*interval,skip_frames=skip,
                          stride=args.stride,velocity_file=args.velocity_file,end_frame=args.frame_end)
            elif args.velocity_file:
                raise ValueError("Indexed velocity files require XDATCAR input.")
            elif args.analysis == "transport_pool":
                paths = [Path(path).expanduser().resolve() for path in args.traj]
                if len(set(paths)) != len(paths):
                    raise ValueError("Provide a different trajectory file for each replica.")
                result = [MDResult.from_extxyz(
                    path, timestep_fs=step, trajectory_interval=interval,
                    skip_frames=skip, stride=args.stride, end_frame=args.frame_end,
                    unwrap_pbc=True,
                ) for path in paths]
            elif len(args.traj) == 1:
                print(f"[CANVAS MD CLI] Loading offline trajectory: '{args.traj[0]}'...")
                result = MDResult.from_extxyz(
                    filename=args.traj[0],
                    timestep_fs=step,
                    trajectory_interval=interval,
                    skip_frames=skip,
                    stride=args.stride,
                    unwrap_pbc=True,
                    end_frame=args.frame_end,
                )
            else:
                if args.frame_start is not None or args.frame_end is not None:
                    raise ValueError("Explicit frame bounds require a single trajectory file.")
                print(f"[CANVAS MD CLI] Loading and stitching {len(args.traj)} trajectory segments...")
                result = MDResult.from_multiple_extxyz(
                    filenames=args.traj,
                    timestep_fs=step,
                    trajectory_interval=interval,
                    skip_steps_initial=args.skip_steps,
                    stride=args.stride,
                    drop_overlap=True,
                    unwrap_pbc=True,
                )
        except Exception as exc:
            sys.stderr.write(f"[FATAL ERROR] Failed to parse trajectory files: {exc}\n")
            sys.exit(2 if validate_only else 1)

        if args.analysis == "transport_pool":
            try:
                _run_analysis(args, result)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                parser.error(str(exc))
            return

        print(result.summary())

        # MSD
        if args.msd:
            target_species = args.msd.strip()
            print(f"[CANVAS MD CLI] Computing transport kinetics for species: '{target_species}'...")
            try:
                diff_coeff, r2_score = result.calculate_diffusion_coefficient(target_species)
                print("=" * 60)
                print(f"  Target Species         : {target_species}")
                print(f"  Diffusion Coeff D      : {diff_coeff:12.6e} cm^2/s")
                print(f"  Linear Regression R^2  : {r2_score:12.4f}")
                print("=" * 60)

                output_dat = f"{args.prefix}_{target_species}_MSD.dat"
                result.save_dat(output_dat)
                if args.plot:
                    plotter = MDPlotter(result)
                    plotter.plot_msd(target_species, filename=f"{args.prefix}_{target_species}_msd.pdf")
            except Exception as exc:
                sys.stderr.write(f"[WARNING] Failed to evaluate MSD for '{target_species}': {exc}\n")

        # RDF
        if args.rdf:
            c_elem, n_elem = args.rdf[0].strip(), args.rdf[1].strip()
            print(f"[CANVAS MD CLI] Computing RDF and coordination for pair: {c_elem} - {n_elem}...")
            try:
                r_c, gr = result.calculate_rdf(c_elem, n_elem)
                print(f"  Computed g(r) up to r_max = {r_c[-1]:.2f} Å (max peak g(r) = {np.max(gr):.3f})")
                if args.plot:
                    plotter = MDPlotter(result)
                    plotter.plot_rdf(c_elem, n_elem, filename=f"{args.prefix}_{c_elem}_{n_elem}_rdf.pdf")
            except Exception as exc:
                sys.stderr.write(f"[WARNING] Failed to evaluate RDF for '{c_elem}-{n_elem}': {exc}\n")

        if args.analysis:
            try:
                _run_analysis(args,result)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                parser.error(str(exc))

        if args.plot and not args.analysis:
            selection={key:getattr(args,key) for key in ("select_species","select_atoms","select_x_range","select_y_range","select_z_range")}
            from canvas.io.plot_config import load_plot_config
            selection['plot_config_file']=args.plot_config_file
            MDPlotter(result,load_plot_config(selection)).plot_all(args.prefix,selection)
        return

    # Branch 3: Live Simulation
    poscar_path = Path(args.poscar).expanduser().resolve()
    if not poscar_path.is_file():
        sys.stderr.write(f"[FATAL ERROR] POSCAR not found: '{poscar_path}'\n")
        sys.exit(1)

    model_path = Path(args.model).expanduser().resolve()
    if not model_path.is_file():
        sys.stderr.write(f"[FATAL ERROR] Model checkpoint not found: '{model_path}'\n")
        sys.exit(1)

    struct = read_poscar(poscar_path)
    potential = MACEPotential(model_path=str(model_path), device=args.device, dtype="float64")

    md_parameters: Dict[str, Any] = {
        "ensemble": args.ensemble,
        "cell_mode": args.cell_mode,
        "steps": args.steps,
        "resume_calc": args.resume,
        "checkpoint_file": args.checkpoint_file,
        "checkpoint_interval": args.checkpoint_interval,
        "equil_steps": args.equil_steps,
        "timestep_fs": args.dt,
        "temperature_k": args.temp,
        "pressure_gpa": args.press,
        "output_prefix": args.prefix,
        "trajectory_interval": args.traj_interval,
        "plot_config_file": args.plot_config_file,
        **{key:getattr(args,key) for key in ("select_species","select_atoms","select_x_range","select_y_range","select_z_range")},
    }

    if args.no_plots:md_parameters["auto_plot"]=False
    elif args.plot:md_parameters["auto_plot"]=True
    engine = MDEngine(struct=struct, potential=potential, params=md_parameters)
    result = engine.run()



if __name__ == "__main__":
    main()
