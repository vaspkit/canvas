"""Explicit trial ladders, without overriding tolerances or native task defaults."""

_LEVELS = ("fast", "standard", "accurate")
_LADDERS = {
    "supercell_matrix": (2, 3, 4, 5, 6),
    "qpoint_mesh": (4, 6, 8, 12, 16),
    "finite_disp": (0.02, 0.01, 0.005, 0.0025, 0.00125),
    "disp_step": (0.02, 0.01, 0.005, 0.0025, 0.00125),
    "strain_range": (0.02, 0.01, 0.005, 0.0025, 0.00125),
    "total_steps": (1000, 2000, 4000, 8000, 16000),
}


def expand_trials(task, key, values, replicas):
    """Expand a singleton preset only. Numbers remain in the native task units."""
    if not (isinstance(values, list) and len(values) == 1 and values[0] in _LEVELS):
        return values
    if key not in _LADDERS or (key == "strain_range" and task not in ("soec", "toec")):
        raise ValueError(f"No preset for {task}.{key}. Supply explicit values.")
    if task == "md" and replicas < 3:
        raise ValueError("MD presets require scan_replicas >= 3.")
    return list(_LADDERS[key][: 3 + _LEVELS.index(values[0])])


def trial_method(task, result, options, potential):
    """Prefer the branch reported by the engine, including auto fallback."""
    if task == "anharmonic":
        return getattr(result, "symmetry_statistics", {}).get("derivative_method")
    if task == "phonon" and str(options.get("phonon_method")).lower() == "tdep":
        return "tdep"
    if task == "qha":
        # Native QHA passes the same potential and selector to every IFC2 run.
        from canvas.potentials.derivatives import select_method

        return select_method(potential, options)
    return getattr(result, "derivative_method", None)


def inactive_axes(task, setting, observable, method):
    """Find parameters bypassed by the actual derivative or observable path."""
    unused = set()
    if method == "autodiff":
        unused.update(
            {
                "phonon": ("finite_disp", "displacement_symmetry"),
                "qha": ("finite_disp", "displacement_symmetry"),
                "anharmonic": ("disp_step",),
                "soec": ("strain_range", "num_points"),
                "toec": ("strain_range", "num_points"),
            }.get(task, ())
        )
    if method == "tdep":
        unused.update(("finite_disp", "displacement_symmetry"))
    if task == "phonon" and observable.split(".")[0] in (
        "bands",
        "q_coords_frac",
        "eigenvectors",
        "projections",
    ):
        unused.add("qpoint_mesh")
    return sorted(unused.intersection(setting))
