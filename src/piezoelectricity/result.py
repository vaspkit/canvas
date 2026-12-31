"""Results and output files for static electromechanical response."""

import numpy as np

from canvas.io.json_files import atomic_write
from canvas.io.plot_config import load_plot_config


class PiezoResult(dict):
    """Publish the actual reference minimum as the workflow structure port."""


def publish(result, prefix, p):
    """Serialize raw points once, preserving unprojected stress and polarization."""
    atomic_write(f"{prefix}_piezoelectricity.json", result)
    axes = result["voigt"]
    with open(f"{prefix}_piezoelectricity_samples.dat", "w", encoding="utf-8") as out:
        out.write(
            "# direction strain boundary E_eV Fmax_eV_A Px Py Pz "
            "P0x P0y P0z stress_" + " ".join(axes) + "\n"
        )
        out.write(f"# P, P0: {result['units']['e']} stress: {result['units']['c']}\n")
        for row in result["samples"]:
            for kind in ("reference", "clamped", "relaxed"):
                if kind in row:
                    a = row[kind]
                    print(
                        row["direction"],
                        row["strain"],
                        kind,
                        a["energy_ev"],
                        a["fmax_ev_a"],
                        *a["improper"],
                        *a["proper"],
                        *a["stress"],
                        file=out,
                    )
    if "directions" in result:
        axes = result["directions"]
        np.savetxt(
            f"{prefix}_directions.dat", axes["grid"], header=" ".join(axes["columns"])
        )
    config = load_plot_config(p, launch_dir=p.get("__config_directory__"))
    if config["auto_plot"]:
        from .plotter import plot_response

        plot_response(result, prefix, config)
