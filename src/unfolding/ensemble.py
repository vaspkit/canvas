"""Disorder statistics on one host q grid from unbroadened weights."""

import numpy as np

from .engine import PhononUnfoldingEngine
from .quality import evaluate


def configuration_spectrum(results, frequency_grid_thz, sigma_thz):
    """Average equally weighted configurations with one shared Gaussian kernel."""
    records = list(results)
    axis = np.asarray(frequency_grid_thz, float)
    if len(records) < 2 or len(set(map(id, records))) != len(records):
        raise ValueError("Supply at least two distinct configuration results.")
    if (axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all()
            or np.any(np.diff(axis) <= 0) or not np.isfinite(sigma_thz) or sigma_thz <= 0):
        raise ValueError("Use increasing THz and a positive numerical width.")
    q = np.asarray(records[0].q_coords_frac)
    host = records[0].host_primitive
    spectra, centers, traces, supports, inputs = [], [], [], [], []
    for r in records:
        if (not isinstance(r.gamma_only, (bool, np.bool_))
                or q.shape != np.shape(r.q_coords_frac) or not len(q)
                or not np.allclose(q, r.q_coords_frac, rtol=0, atol=1e-10)
                or not np.allclose(host.lattice, r.host_primitive.lattice, rtol=0, atol=1e-8)
                or sorted(host.elements) != sorted(r.host_primitive.elements)):
            raise ValueError("Supply matching hosts, q grids and explicit Gamma coverage.")
        w = np.asarray(r.weights, float)
        f = np.asarray(r.freqs, float)
        if w.shape != f.shape or not np.isfinite(f).all():
            raise ValueError("Require matched finite frequencies and unfolding weights.")
        checks = evaluate("unfolding", dict(
            weights=w, reference_primitive=r.host_primitive,
            unfolding_supercell=r.dynamic_supercell, gamma_only=r.gamma_only,
            q_coords_frac=q), {})
        for key in ("dimension", "bounds", "weight_trace", "finite_k"):
            if checks[key]["status"] != "PASS":
                raise ValueError(f"Rejected ensemble member for {key}.")
        active = w > 0
        low = np.where(active, f, np.inf).min(axis=1)
        high = np.where(active, f, -np.inf).max(axis=1)
        if low.min() < axis[0] or high.max() > axis[-1]:
            raise ValueError("Extend the common grid to cover all weighted frequencies.")
        supports.append(np.stack([low, high], axis=1))
        traces.append(w.sum(axis=1))
        centers.append((f*w).sum(axis=1) / traces[-1])
        inputs.append(r.numerical_smearing_thz)
        _, intensity = PhononUnfoldingEngine._gaussian_map(f, w, axis, sigma_thz)
        spectra.append(intensity)
    return dict(q_coords_frac=q, frequency_thz=axis, mean=np.mean(spectra, axis=0),
                sample_variance=np.var(spectra, axis=0, ddof=1),
                weight_trace=np.array(traces), support_thz=np.array(supports),
                configuration_centroid_std_thz=np.std(centers, axis=0, ddof=1),
                numerical_sigma_thz=sigma_thz, original_sigma_thz=inputs,
                dynamical_lifetime_ps=None, configurations=len(records))
