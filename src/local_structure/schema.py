"""Local environment analysis settings."""

import math

from canvas.io.schema import ParamSpec
from canvas.io.values import parse_bool as _parse_bool

TASK_NAME = "local_structure"
TASK_DESCRIPTION = "Local order, strain, nonaffine motion and grain orientations"
TASK_ALIASES = ()
LOCAL_STRUCTURE_SPECS = [
    ParamSpec(
        key,
        value,
        type(value),
        section="LOCAL_STRUCTURE",
        description=help_text,
        is_path=key == "output_prefix",
    )
    for key, value, help_text in (
        ("neighbor_cutoff", 4.0, "Search radius in Angstrom."),
        ("neighbor_count", 12, "Nearest neighbors for bond order and centrosymmetry."),
        ("adaptive_cna", True, "Use adaptive rather than fixed-radius CNA."),
        ("calculate_ptm", False, "Run OVITO template matching."),
        ("ptm_rmsd_cutoff", 0.1, "Dimensionless PTM fit threshold."),
        ("calculate_voronoi", False, "Compute periodic OVITO Voronoi cells."),
        ("neighbor_details", False, "Include sorted image bonds and species counts."),
        ("calculate_grains", False, "Segment grains with OVITO PTM orientations."),
        ("min_grain_size", 100, "Minimum crystalline sites in a grain."),
        ("calculate_clusters", False, "Find connected components at neighbor_cutoff."),
        ("cluster_element", "", "Restrict clusters to one element, e.g. Cu."),
        ("calculate_faults", False, "Classify FCC planar faults using OVITO PTM."),
        ("calculate_dxa", False, "Extract dislocation lines and network with OVITO."),
        ("dxa_frame_geometry", True, "Keep per-frame DXA vertices and connectivity."),
        ("dxa_lattice", "FCC", "DXA host crystal, e.g. FCC, BCC or HCP."),
        ("auto_plot", False, "Export separate local property plots."),
        ("output_prefix", "canvas", "Output path stem."),
    )
] + [
    ParamSpec(
        "dxa_trajectory",
        None,
        str,
        section="LOCAL_STRUCTURE",
        is_path=True,
        description="Optional ExtXYZ series for dislocation network evolution.",
    ),
    ParamSpec(
        "ws_reference",
        None,
        str,
        section="LOCAL_STRUCTURE",
        is_path=True,
        description="Aligned Wigner-Seitz reference POSCAR or ExtXYZ.",
    ),
    ParamSpec(
        "reference_structure",
        None,
        str,
        section="LOCAL_STRUCTURE",
        is_path=True,
        description="Reference POSCAR or ExtXYZ for local strain and D2min.",
    )
]


def resolve_local_structure_params(params=None):
    """Validate shell and fit settings."""
    p = {s.name: (params or {}).get(s.name, s.default) for s in LOCAL_STRUCTURE_SPECS}
    for key in (
        "adaptive_cna",
        "calculate_ptm",
        "calculate_voronoi",
        "neighbor_details",
        "calculate_grains",
        "calculate_clusters",
        "calculate_faults",
        "calculate_dxa",
        "dxa_frame_geometry",
        "auto_plot",
    ):
        p[key] = _parse_bool(p[key], key)
    for key in ("neighbor_cutoff", "ptm_rmsd_cutoff"):
        if not math.isfinite(p[key]) or p[key] <= 0:
            raise ValueError(f"{key} must be finite and positive.")
    n = p["neighbor_count"]
    if type(n) is not int or n < 2 or n % 2:
        raise ValueError("Use an even positive neighbor_count.")
    if type(p["min_grain_size"]) is not int or p["min_grain_size"] < 1:
        raise ValueError("min_grain_size must be a positive integer.")
    if p["dxa_trajectory"]:
        p["calculate_dxa"] = True
    lattices = ("FCC", "BCC", "HCP", "CubicDiamond", "HexagonalDiamond")
    hosts = {name.lower(): name for name in lattices}
    host = str(p["dxa_lattice"]).strip().lower()
    if host not in hosts:
        raise ValueError("Choose dxa_lattice from " + ", ".join(lattices))
    p["dxa_lattice"] = hosts[host]
    if p["cluster_element"]:
        p["calculate_clusters"] = True
    if p["calculate_grains"] or p["calculate_faults"]:
        p["calculate_ptm"] = True
    return p
