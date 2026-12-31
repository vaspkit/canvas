"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Centralized simulation logging and ExtXYZ trajectory streaming manager.
Features unified ExtXYZ coordinate serialization, unwrapping delegation,
and seamless append-mode handling for resumed simulations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from canvas.io.checkpoint import resolve_checkpoint_read_path
from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.core.structure import Structure, ExtXYZWriter
from canvas.settings import (
    DEFAULT_OUTPUT_LOG,
    DEFAULT_OUTPUT_TRAJ,
    __date__,
    __url__,
    __version__,
)


def resolve_output_logfile(params: Dict[str, Any]) -> str:
    """Resolve the primary log from parameters before adding prefix defaults."""
    for key in ("output_logfile", "output_filename", "logfile"):
        value = params.get(key)
        if value and str(value).strip().lower() not in ("none", "null", ""):
            return str(Path(value).expanduser())

    prefix = params.get("output_prefix", params.get("prefix"))
    if prefix and str(prefix).strip().lower() not in ("none", "null", ""):
        return str(Path(f"{prefix}_{DEFAULT_OUTPUT_LOG}").expanduser())
    return DEFAULT_OUTPUT_LOG


def trajectory_interval(params, interval):
    """Keep explicit zero and use the log stride for an unset trajectory stride."""
    stride = params.get("traj_interval", params.get("ntraj"))
    return interval if stride is None else int(stride)


class OutputManager:
    """
    Function:
        Manages formatted diagnostic logs, thermodynamic frame streaming,
        and delegates atomic coordinate serialization to ExtXYZWriter.

    Args:
        params (Dict[str, Any]): Execution parameters dictionary containing
            logging interval, file destination, and resume configurations.
    """

    def __init__(self, params: Dict[str, Any]) -> None:
        self.params = params
        self.task_type = str(
            params.get("task_type", params.get("run_type", "opt"))
        ).lower()
        self.print_interval = int(
            params.get("print_interval", params.get("nprint", 2))
        )
        self.traj_interval = trajectory_interval(params, self.print_interval)
        self.unwrap_positions = bool(
            params.get("unwrap_positions", params.get("unwrap", False))
        )
        self.resume_calc = bool(
            params.get("resume_calc", params.get("resume", False))
        )

        self.f_out_path = resolve_output_logfile(params)
        raw_trajectory = params.get(
            "output_trajectory", params.get("output_traj", DEFAULT_OUTPUT_TRAJ)
        )
        self.f_traj_path = str(raw_trajectory)
        trajectory_enabled = raw_trajectory is not None and (
            str(raw_trajectory).strip().lower()
            not in ("none", "false", "off", "no", "")
        )

        self.quiet = bool(params.get("quiet", False)) or (
            self.print_interval <= 0 and self.traj_interval <= 0
        )

        # In resume mode, append to existing streams if checkpoint.json is present
        checkpoint_exists = (
            resolve_checkpoint_read_path(
                params.get("checkpoint_file", "checkpoint.json")
            ).is_file() if self.resume_calc else False
        )
        file_mode = "a" if (self.resume_calc and checkpoint_exists) else "w"

        if not self.quiet:
            Path(self.f_out_path).parent.mkdir(parents=True, exist_ok=True)
            self.f_out = open(self.f_out_path, file_mode, encoding="utf-8")
            # Disabled trajectories must not create literal "None"/"off"
            # files, even when final-step logging is forced on.
            self.traj_writer = (
                ExtXYZWriter(
                    filepath=self.f_traj_path,
                    unwrap_positions=self.unwrap_positions,
                    mode=file_mode,
                )
                if trajectory_enabled else None
            )
        else:
            self.f_out = None
            self.traj_writer = None

    def __enter__(self) -> OutputManager:
        """Enters runtime context, binding active file descriptors."""
        return self

    def __exit__(
        self,
        exc_type: Optional[type],
        exc_val: Optional[BaseException],
        exc_tb: Optional[Any],
    ) -> None:
        """Exits runtime context, safely flushing and closing open streams."""
        self.close()

    def write_banner(self) -> None:
        """Emits operational welcome header and active execution manifest."""
        inner = 78
        meta_line = f"Release Date : {__date__}       Official Web : {__url__}"

        banner = [
            "╔══════════════════════════════════════════════════════════════════════════════╗",
            "║                                                                              ║",
            "║             ____     _      _   _  __     __    _      ____              ║",
            r"║            / ___|   / \    | \ | | \ \   / /   / \    / ___|             ║",
            r"║           | |      / _ \   |  \| |  \ \ / /   / _ \   \___ \             ║",
            r"║           | |___  / ___ \  | |\  |   \ V /   / ___ \   ___) |            ║",
            r"║            \____|/_/   \_\ |_| \_|    \_/   /_/   \_\ |____/             ║",
            "║                                                                              ║",
            f"║   Computational Atomistic Neural-network Versatile Analysis Suite (v{__version__:<5})  ║",
            "║                                                                              ║",
            f"║{'Developed by VASPKIT Development'.center(inner)}║",
            "║                                                                              ║",
            f"║{meta_line.center(inner)}║",
            "╚══════════════════════════════════════════════════════════════════════════════╝",
        ]

        msg = "\n".join(banner) + "\n\n"
        print(msg, end="")
        if self.f_out:
            self.f_out.write(msg)
            self.f_out.flush()

    def record_step(
        self,
        step: int,
        struct: Structure,
        forces: np.ndarray,
        stress: np.ndarray,
        energy: float,
        is_final: bool = False,
    ) -> None:
        """
        Routes simulation state variables to text log and ExtXYZ trajectory
        streams according to configured output frequencies.
        """
        should_print = is_final or (
            self.print_interval > 0 and step % self.print_interval == 0
        )
        if should_print:
            self._write_log_frame(struct, forces, stress, step, energy)

        should_traj = is_final or (
            self.traj_interval > 0 and step % self.traj_interval == 0
        )
        if should_traj and self.traj_writer:
            self.traj_writer.write_frame(
                struct=struct,
                energy=energy,
                forces=forces,
                stress=stress,
                step=step,
            )

    def _write_log_frame(
        self,
        struct: Structure,
        f_c: np.ndarray,
        stress: np.ndarray,
        step: int,
        energy: float,
    ) -> None:
        """Renders a formatted thermodynamic state frame to the log stream."""
        if not self.f_out:
            return

        abc = np.linalg.norm(struct.lattice, axis=1)
        with np.errstate(invalid="ignore"):
            cos_alpha = np.dot(struct.lattice[1], struct.lattice[2]) / (abc[1] * abc[2])
            cos_beta = np.dot(struct.lattice[0], struct.lattice[2]) / (abc[0] * abc[2])
            cos_gamma = np.dot(struct.lattice[0], struct.lattice[1]) / (abc[0] * abc[1])
            angles = np.degrees(
                np.arccos(np.clip([cos_alpha, cos_beta, cos_gamma], -1.0, 1.0))
            )

        max_f = np.max(np.linalg.norm(f_c, axis=1)) if len(f_c) > 0 else 0.0
        sep, d_sep = "-" * 118, "=" * 118

        lines = [
            f"{d_sep}",
            f"STATE EVALUATION FRAME: STEP {step:06d}",
            f"  TOTAL ENTHALPY / ENERGY : {energy:25.10e} eV",
            f"  MAX CARTESIAN FORCE     : {max_f:25.10e} eV/Å",
            f"  CELL VOLUME             : {struct.volume:25.10e} Å³",
            f"{sep}",
            f"{'REAL-SPACE LATTICE VECTORS & GEOMETRIC PARAMETERS':^118}",
            f"  |a|: {abc[0]:12.6f} Å  |b|: {abc[1]:12.6f} Å  |c|: {abc[2]:12.6f} Å",
            f"  alpha: {angles[0]:10.4f}°     beta: {angles[1]:10.4f}°      gamma: {angles[2]:10.4f}°",
            f"{sep}",
        ]

        sg = stress * EV_PER_ANGSTROM_CUBED_TO_GPA
        lines.append(f"{'VIRIAL STRESS TENSOR (eV/Å³)':<50} | {'VIRIAL STRESS TENSOR (GPa)':<50}")
        for i in range(3):
            lines.append(
                f"  [ {stress[i,0]:12.5e} {stress[i,1]:12.5e} {stress[i,2]:12.5e} ]  |  "
                f"[ {sg[i,0]:12.5e} {sg[i,1]:12.5e} {sg[i,2]:12.5e} ]"
            )

        mean_p_gpa = -np.trace(sg) / 3.0
        lines.extend([
            f"\n  Hydrostatic Virial Pressure: {mean_p_gpa:20.6e} GPa",
            f"{sep}",
            f"{'ID':>6} {'Element':^8} |{'Fractional Coordinates':^42} |{'Cartesian Forces (eV/Å)':^50} |",
            f"{sep}",
        ])

        for i, el in enumerate(struct.elements):
            lines.append(
                f"{i+1:6d} {el:^8s} | "
                f"{struct.frac_coords[i,0]:13.8f} {struct.frac_coords[i,1]:13.8f} {struct.frac_coords[i,2]:13.8f}  | "
                f"{f_c[i,0]:15.6e} {f_c[i,1]:15.6e} {f_c[i,2]:15.6e}  |"
            )
        lines.extend([f"{d_sep}\n\n"])

        self.f_out.write("\n".join(lines))
        self.f_out.flush()

    def close(self) -> None:
        """Flushes and safely closes all active file descriptors."""
        if self.f_out and not self.f_out.closed:
            self.f_out.flush()
            self.f_out.close()
        if self.traj_writer:
            self.traj_writer.close()
