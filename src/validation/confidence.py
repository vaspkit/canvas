"""Species-resolved local coverage, separate from observed model accuracy."""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from canvas.active_learning.engine import _radial_angular_descriptor
from canvas.active_learning.labeling import structure_from_frame
from canvas.active_learning.reliability import positive
from canvas.core.structure import write_extxyz
from canvas.io.checkpoint import sanitize_for_json
from canvas.io.extxyz import read_frames
from canvas.io.json_files import digest_file
from canvas.md.neighborlist import neighbor_list
from canvas.potentials.ensemble import EnsemblePotential

from .domain import _key


def _latent(model, cells):
    """Collect the even scalar channels in each MACE interaction block.

    The last dimension of node_feats concatenates product outputs. Each
    (multiplicity, (l, parity)) spans multiplicity * (2*l + 1) columns.
    Only 0e channels are invariant under both rotations and inversion.
    Never guess a layout from the feature width of a compiled checkpoint.
    """
    import torch

    from canvas.potentials.mlip.graph import _inference_graphs
    from canvas.potentials.mlip.mace import MACEPotential
    from canvas.potentials.mlip.mace_loader import precision

    if not isinstance(model, MACEPotential):
        raise ValueError("features=mace requires a native MACE energy model")
    calc = model._calculator
    network = calc.models[0]
    head = calc.available_heads.index(calc.head)
    columns = []
    width = 0
    try:
        for layer in network.products.children():
            for copies, (degree, parity) in layer.linear.irreps_out:
                end = width + copies * (2 * degree + 1)
                if degree == 0 and parity == 1:
                    columns.extend(range(width, end))
                width = end
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("MACE checkpoint lacks product irrep metadata") from exc
    if not columns:
        raise ValueError("MACE checkpoint exposes no invariant scalar features")
    blocks = []
    with precision(getattr(torch, model.dtype)), torch.enable_grad():
        for graph in _inference_graphs(cells, network, head):
            out = network(
                graph, training=False, compute_force=False, compute_stress=False
            )
            x = out.get("node_feats")
            if x is None or x.ndim != 2 or x.shape[1] != width:
                raise ValueError("Incompatible MACE node_feats layout")
            blocks.append(x.detach()[:, columns].cpu().double().numpy())
            del x, out
    return np.concatenate(blocks)


def _features(model, cells, method, cutoff):
    if method == "mace":
        return _latent(model, cells)
    rows = []
    for cell in cells:
        pairs = neighbor_list("ijdD", cell, cutoff)
        local = _radial_angular_descriptor(cell, pairs, cutoff, 16, local=True)
        rows.extend(h for _, h in local)
    # Retain query-only channels as zero-variance directions of the bank.
    # Isolated atoms still have a zero-dimensional neighborhood descriptor.
    channels = sorted({key for row in rows for key in row})
    if not channels:
        return np.zeros((len(rows), 1))
    return np.array([[row.get(key, 0.0) for key in channels] for row in rows])


def _distances(reference, query, k, ridge):
    """Fit on N reference sites only. Both matrices have D feature columns.

    C = X.T X / s + ridge I, with X centered and s=max(1,N-1). Retain
    out-of-span displacements in Mahalanobis distance, even when D >> N.
    For an affine design with unpenalized intercept and slope penalty
    s*ridge, the new-row leverage is 1/N + d_M²/s. log(1+h) is the log
    determinant gain from that row by the matrix determinant lemma.
    """
    n = len(reference)
    center = reference.mean(0)
    scale = max(1, n - 1)
    _, singular, axes = np.linalg.svd(reference - center, full_matrices=False)
    variances = singular**2 / scale
    delta = query - center
    projected = delta @ axes.T
    outside = delta - projected @ axes
    d2 = np.sum(projected**2 / (variances + ridge), axis=1)
    d2 += np.sum(outside**2, axis=1) / ridge
    leverage = 1 / n + d2 / scale
    rank = np.count_nonzero(
        singular > singular[0] * max(reference.shape) * np.finfo(float).eps
    )
    # Eigenvector signs are arbitrary. Fix a sign for reproducible previews.
    top = axes[: min(2, rank)]
    sign = np.sign(top[np.arange(len(top)), np.abs(top).argmax(axis=1)])
    effective = min(k, n)
    distances, _ = cKDTree(reference).query(query, k=effective)
    return dict(
        reference_sites=n,
        effective_k=effective,
        rank=int(rank),
        pca_variances=variances[:rank],
        pca_scores=projected[:, : len(top)] * sign,
        knn=np.asarray(distances).reshape(len(query), effective).mean(axis=1),
        mahalanobis=np.sqrt(d2),
        leverage=leverage,
        log_det_gain=np.log1p(leverage),
    )


def _domains(cell, references, potential, features, k, ridge, cutoff, limit):
    matrix = _features(potential, [*references, cell], features, cutoff)
    elements = np.array([s for ref in references for s in ref.elements])
    if matrix.shape[0] != len(elements) + len(cell) or not np.isfinite(matrix).all():
        raise ValueError("Inconsistent per-site features")
    bank = matrix[: len(elements)]
    query = matrix[len(elements) :]
    atoms = [dict(index=i, element=el) for i, el in enumerate(cell.elements)]
    species = {}
    for symbol in sorted(set(cell.elements)):
        indices = np.flatnonzero(np.array(cell.elements) == symbol)
        subset = bank[elements == symbol]
        if not len(subset):
            for i in indices:
                atoms[i].update(domain="unknown_species")
            species[symbol] = dict(reference_sites=0)
            continue
        stats = _distances(subset, query[indices], k, ridge)
        for j, i in enumerate(indices):
            atoms[i].update(
                {
                    name: stats[name][j]
                    for name in (
                        "pca_scores",
                        "knn",
                        "mahalanobis",
                        "leverage",
                        "log_det_gain",
                    )
                }
            )
            atoms[i]["domain"] = (
                "unthresholded"
                if limit is None
                else "outside" if atoms[i]["mahalanobis"] >= limit else "inside"
            )
        species[symbol] = {
            name: stats[name]
            for name in ("reference_sites", "effective_k", "rank", "pca_variances")
        }
    return dict(atoms=atoms, species=species, feature_count=matrix.shape[1])


def run_confidence(cell, potential, settings, folder):
    """Score local coverage and optionally calibrate a force committee.

    The feature bank is unlabelled. Estimating actual force errors requires
    independent labels and at least two models. Distances alone cannot
    certify the accuracy of a model on a new material.
    """
    from .confidence_errors import assess_errors

    allowed = {"reference", "features", "cutoff", "k", "ridge", "mahalanobis_limit"}
    options = {k: v for k, v in settings.items() if k not in allowed}
    path = settings.get("reference")
    features = settings.get("features", "local")
    k = settings.get("k", 1)
    ridge = settings.get("ridge", 1e-6)
    cutoff = settings.get("cutoff", 4.0)
    limit = settings.get("mahalanobis_limit")
    if not isinstance(path, (str, Path)) or not str(path).strip():
        raise ValueError("Supply an ExtXYZ reference bank for confidence")
    if features not in ("local", "mace") or type(k) is not int or k < 1:
        raise ValueError("Use features=local or mace and positive integer k")
    if not positive(ridge) or (limit is not None and not positive(limit)):
        raise ValueError("Require positive ridge and Mahalanobis limit")
    if not positive(cutoff) or (features == "mace" and "cutoff" in settings):
        raise ValueError("A positive cutoff is configurable only for local features")
    destination = Path(folder) / "confidence.extxyz"
    if destination.resolve() == Path(path).resolve():
        raise ValueError("Confidence output must not overwrite its input")
    references = [structure_from_frame(row) for row in read_frames(path)]
    if not references:
        raise ValueError("Empty confidence reference bank")
    model = (
        potential.members[0] if isinstance(potential, EnsemblePotential) else potential
    )
    report = _domains(cell, references, model, features, k, ridge, cutoff, limit)
    report.update(
        features=features,
        reference_sha256=digest_file(path),
        k=k,
        ridge=ridge,
        mahalanobis_limit=limit,
        calibration=None,
    )
    if features == "mace":
        calc = model._calculator
        report.update(
            feature_model_sha256=digest_file(model.model_path),
            feature_head=calc.head,
            cutoff_angstrom=calc.r_max,
        )
    else:
        report.update(cutoff_angstrom=cutoff)
    if options:
        blocked = {_key(ref) for ref in references}
        report["calibration"] = assess_errors(
            cell,
            potential,
            options,
            report["atoms"],
            blocked,
            destination,
            lambda cells: _features(model, cells, features, cutoff),
            k,
            ridge,
        )
    annotated = cell.copy()
    for field in (
        "knn",
        "mahalanobis",
        "leverage",
        "log_det_gain",
        "force_std",
        "error_estimate",
        "error_bound",
    ):
        if any(field in a for a in report["atoms"]):
            values = [a.get(field, -1.0) for a in report["atoms"]]
            annotated.add_site_property(field, np.asarray(values, dtype=float))
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_extxyz(destination, [annotated])
    return sanitize_for_json(report)
