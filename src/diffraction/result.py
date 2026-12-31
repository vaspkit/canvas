"""Powder diffraction peak-table output."""

from pathlib import Path

from canvas.io.config_paths import check_output_path, overwrite_enabled
from canvas.io.json_files import atomic_write
from canvas.io.plot_config import load_plot_config


def publish(result, params):
    """Preserve signed Miller indices and leave missing intensities undefined."""
    prefix = str(params.get("output_prefix", "canvas")) + "_diffraction"
    config = load_plot_config(params, launch_dir=params.get("__config_directory__"))
    paths = [Path(prefix + ext) for ext in (".json", ".dat")]
    plot = config["auto_plot"] and result["peak_count"] and not result["geometry_only"]
    if plot:
        paths.append(config.output_path(prefix + ".pdf"))
    for path in paths:
        check_output_path(path, [params.get("scattering_file"), params.get("input_structure")])
        if not overwrite_enabled(params) and path.exists():
            raise FileExistsError(path)
    atomic_write(paths[0], result)
    with paths[1].open("w", encoding="utf-8") as out:
        print("# 2theta_deg d_A relative_intensity_percent signed_hkl", file=out)
        for row in result["peaks"]:
            value = row["relative_intensity"]
            print(row["two_theta_deg"], row["d_a"], value if value is not None else "NA",
                  *row["hkl"], file=out)
    if plot:
        from .plotter import plot_powder

        plot_powder(result, paths[2], config)
