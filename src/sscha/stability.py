"""Free-energy stability from independently sampled SSCHA centroid scans."""

import numpy as np

from canvas.core.response_fit import finite_array, quadratic, temperature_grid


def _crossings(t, curvature):
    roots = list(t[curvature == 0])
    for i in np.flatnonzero(curvature[1:] * curvature[:-1] < 0):
        roots.append(t[i] - curvature[i] * (t[i+1]-t[i])
                     / (curvature[i+1]-curvature[i]))
    return sorted(roots)


def centroid_stability(temperatures_k, offsets_a, relaxed_free_energy_ev):
    """Fit reoptimized F[T,replica,probe] at common centroid offsets [probe,d].

    Coordinates span a fixed orthonormal internal subspace in angstrom.
    Curvature is not an auxiliary trial frequency. Delete one independent
    replica curve at a time, preserving its temperature covariance. A zero of
    the lowest eigenvalue diagnoses loss of local stability, not coexistence.
    """
    t = temperature_grid(temperatures_k)
    f = finite_array(relaxed_free_energy_ev, 3)
    if len(f) != len(t):
        raise ValueError("Free energy and temperature grid differ")
    g, h, rms = quadratic(offsets_a, f)
    count = f.shape[1]
    mean = h.mean(axis=1)
    lowest = np.linalg.eigvalsh(mean)[:, 0]
    roots = _crossings(t, lowest)
    data = dict(temperatures_k=t, replicas=count, hessian_ev_a2=mean,
                gradient_ev_a=g.mean(axis=1), rms_ev=rms,
                lowest_ev_a2=lowest, crossings_k=roots, crossing_se_k=None,
                lowest_se_ev_a2=None, sampling="single_replica")
    if count > 1:
        loo = np.linalg.eigvalsh((h.sum(axis=1, keepdims=True)-h)/(count-1))
        spectra = loo[:, :, 0]
        data["lowest_se_ev_a2"] = spectra.std(axis=1) * np.sqrt(count-1)
        samples = [_crossings(t, curve) for curve in spectra.T]
        data["sampling"] = "no_unique_crossing"
        if len(roots) == 1 and all(len(sample) == 1 for sample in samples):
            data.update(crossing_se_k=np.std(samples)*np.sqrt(count-1),
                        sampling="jackknife")
    return data
