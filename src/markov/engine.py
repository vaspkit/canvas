"""Independent discrete paths. Physical time in ps, no saddle assumptions."""
import numpy as np
from scipy.sparse.csgraph import connected_components

from canvas.io.plot_runtime import automatic_plot
from canvas.workflow.artifacts import atomic_write
from .schema import resolve_markov_params


def assign_states(features, centers):
    """Nearest supplied center in an already scaled feature space."""
    x, c = np.asarray(features, float), np.asarray(centers, float)
    if (x.ndim != 2 or c.ndim != 2 or x.shape[1] != c.shape[1] or len(c) < 2
            or not np.isfinite(x).all() or not np.isfinite(c).all()):
        raise ValueError("Require compatible feature vectors and fixed centers.")
    distances = np.linalg.norm(x[:, None]-c, axis=2)
    nearest = distances.min(axis=1, keepdims=True)
    if np.any(np.isclose(distances, nearest, rtol=1e-12, atol=1e-12).sum(1) != 1):
        raise ValueError("Ambiguous feature assignment.")
    return distances.argmin(axis=1).tolist()


def validate(p):
    train, held = p["msm_paths"], p["msm_holdout"]
    for samples in (train, held):
        if not samples or any(np.ndim(x) != 1 or len(x) < 2 or np.asarray(x).dtype.kind not in "iu"
                              for x in samples):
            raise ValueError("Supply separate training and held-out integer state trajectories.")
    labels = sorted(set(np.concatenate(train)))
    if len(labels) < 2 or labels != list(range(len(labels))) or not set(np.concatenate(held)) <= set(labels):
        raise ValueError("Use consecutive training states from zero and known held-out states.")
    lags, dt, minimum = p["msm_lags"], p["msm_dt_ps"], p["msm_min_origins"]
    if (len(lags) < 2 or any(type(x) is not int or x < 1 for x in lags)
            or sorted(set(lags)) != lags or not isinstance(dt, (int, float)) or not 0 < dt < np.inf
            or type(minimum) is not int or minimum < 2):
        raise ValueError("Require multiple increasing lags, positive spacing and at least two origins.")
    return len(labels)


def _empirical(paths, n, lag):
    counts = np.zeros((n,n), int)
    for path in paths:
        x = np.asarray(path)
        np.add.at(counts, (x[:-lag], x[lag:]), 1)
    totals = counts.sum(1)
    return counts, counts/np.maximum(totals[:, None], 1)


def analyze(paths, holdout, lags, dt_ps, min_origins):
    """Estimate a directed model at each lag, validating on independent data."""
    n = validate(dict(msm_paths=paths, msm_holdout=holdout, msm_lags=lags,
                      msm_dt_ps=dt_ps, msm_min_origins=min_origins))
    rows, base = [], None
    for lag in lags:
        counts, matrix = _empirical(paths, n, lag)
        check, empirical = _empirical(holdout, n, lag)
        row = dict(lag_ps=lag*dt_ps, lag_frames=lag, counts=counts.tolist(),
                   heldout_counts=check.tolist(), mfpt_ps=None, ck_max_error=None)
        rows.append(row)
        if counts.sum(1).min() < min_origins:
            row["status"] = "undersampled"
            continue
        if connected_components(counts, connection="strong", return_labels=False) != 1:
            row["status"] = "disconnected"
            continue
        if lag == lags[0]:
            base = matrix
        if check.sum(1).min() >= min_origins:
            row["heldout_max_error"] = float(np.max(abs(matrix-empirical)))
            if base is not None and lag > lags[0] and lag % lags[0] == 0:
                prediction = np.linalg.matrix_power(base, lag//lags[0])
                row["ck_max_error"] = float(np.max(abs(prediction-empirical)))
        # Fundamental matrix Z yields first arrival, with zero on the diagonal.
        system = np.eye(n)-matrix
        pi = np.linalg.solve(system.T+np.ones((n,n)), np.ones(n))
        z = np.linalg.inv(system+pi)
        passage = (np.diag(z)-z)/pi*lag*dt_ps
        eig, vectors = np.linalg.eig(matrix)
        modes = np.argsort(-abs(eig))[1:]
        times = [-lag*dt_ps/np.log(abs(eig[i])) if 0 < abs(eig[i]) < 1-1e-12 else None
                 for i in modes]
        slow = modes[0]
        split = None
        if np.isreal(eig[slow]) and eig[slow].real > 0 and times[0] is not None:
            split = (vectors[:,slow].real > 0).astype(int).tolist()
        row.update(status="estimated", transition=matrix.tolist(), stationary=pi.tolist(),
                   implied_times_ps=times, mfpt_ps=passage.tolist(), slow_partition=split)
    return dict(lags=rows, state_count=n, dt_ps=dt_ps)


def run_markov(params):
    p = resolve_markov_params(params)
    data = analyze(**{k[4:]: v for k,v in p.items() if k.startswith("msm_")})
    atomic_write(f"{p['output_prefix']}_markov.json", data)
    if automatic_plot(params):
        from .plotter import plot_markov

        plot_markov(data, **params)
    return data
