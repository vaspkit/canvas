"""Binary pair cluster expansion."""
import numpy as np

from canvas.io.schema import ParamSpec

TASK_NAME = "cluster_expansion"
TASK_DESCRIPTION = "Binary pair cluster expansion"
TASK_ALIASES = ()
CLUSTER_EXPANSION_SPECS = [
    ParamSpec(key, default, kind, section="CLUSTER_EXPANSION", description=help_text,
              is_path=key == "output_prefix")
    for key, default, kind, help_text in [
        ("ce_spins", [], list, "Rows of ordered binary occupations (-1 and +1)."),
        ("ce_pairs", [], list, "Pair orbits, each a nonempty list of zero-based index pairs."),
        ("ce_energies_ev_atom", [], list, "One consistently referenced energy per atom for each row."),
        ("ce_groups", [], list, "Independent material or parent group labels for leave-group-out fits."),
        ("output_prefix", "canvas", str, "Output stem for the JSON report."),
    ]
]


def resolve_cluster_expansion_params(params=None):
    """Validate the supplied data before evaluation."""
    p = {s.name: (params or {}).get(s.name, s.default) for s in CLUSTER_EXPANSION_SPECS}
    spins = np.asarray(p["ce_spins"])
    energies = np.asarray(p["ce_energies_ev_atom"])
    groups = p["ce_groups"]
    if (spins.ndim != 2 or not spins.size or spins.dtype.kind not in "iuf"
            or not np.isin(spins, [-1, 1]).all()
            or energies.shape != (len(spins),) or energies.dtype.kind not in "iuf"
            or not np.isfinite(energies).all() or len(groups) != len(spins)
            or not all(isinstance(g, str) and g for g in groups) or len(set(groups)) < 2):
        raise ValueError("Specify binary spin rows, energies and at least two independent groups")
    if not p["ce_pairs"]:
        raise ValueError("Supply pair orbits for the fixed lattice")
    for pairs in p["ce_pairs"]:
        ij = np.asarray(pairs)
        if (ij.ndim != 2 or ij.shape[1] != 2 or not len(ij) or ij.dtype.kind not in "iu"
                or np.any(ij < 0) or np.any(ij >= spins.shape[1]) or np.any(ij[:, 0] == ij[:, 1])):
            raise ValueError("Use non-self index pairs within the parent lattice")
    return p
