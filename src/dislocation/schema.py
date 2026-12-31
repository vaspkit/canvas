"""Size checks for dislocation glide paths."""
import numpy as np

from canvas.io.schema import ParamSpec

TASK_NAME = "dislocation"
TASK_DESCRIPTION = "Size checks for dislocation glide paths"
TASK_ALIASES = ()
DISLOCATION_SPECS = [
    ParamSpec(key, default, kind, section="DISLOCATION", description=help_text,
              is_path=key == "output_prefix")
    for key, default, kind, help_text in [
        ("glide_path_a", [], list, "Monotone glide coordinate in Å for one lattice repeat."),
        ("glide_energies_ev", [], list, "One total energy row per transverse size in eV."),
        ("glide_sizes_a", [], list, "Increasing transverse cell sizes in Å."),
        ("glide_line_length_a", None, float, "Line length in Å, common to all cells."),
        ("glide_burgers_a", None, float, "Burgers magnitude in Å."),
        ("glide_lines", None, int, "Equivalent lines moving together, 1 for an isolated line or 2 for an opposite-sign dipole."),
        ("glide_tolerance_ev_a", None, float, "Required agreement of last two profiles and endpoint closure in eV/Å."),
        ("output_prefix", "canvas", str, "Output stem for the JSON report."),
    ]
]


def resolve_dislocation_params(params=None):
    """Validate the supplied data before evaluation."""
    p = {s.name: (params or {}).get(s.name, s.default) for s in DISLOCATION_SPECS}
    x, y, sizes = (np.asarray(p[k]) for k in ("glide_path_a", "glide_energies_ev", "glide_sizes_a"))
    if (x.ndim != 1 or len(x) < 5 or sizes.ndim != 1 or not sizes.size
            or y.shape != (len(sizes), len(x)) or
            any(a.dtype.kind not in "iuf" or not np.isfinite(a).all() for a in (x, y, sizes))
            or np.any(np.diff(x) <= 0) or sizes[0] <= 0 or np.any(np.diff(sizes) <= 0)):
        raise ValueError("Use finite energy rows and increasing path and size values")
    for k in ("glide_burgers_a", "glide_line_length_a", "glide_tolerance_ev_a"):
        if type(p[k]) not in (int, float) or not 0 < p[k] < np.inf:
            raise ValueError(f"Require finite positive {k}")
    if type(p["glide_lines"]) is not int or p["glide_lines"] not in (1, 2):
        raise ValueError("Provide 1 isolated line or 2 equivalent opposite lines")
    return p
