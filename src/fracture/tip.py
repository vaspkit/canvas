"""Track a propagating crack from a seeded set of possible failure sites."""

import numpy as np

from canvas.core.response_fit import finite_array


def crack_front(times_ps, sites_a, openings_a, bonds, seeds, threshold_a, direction):
    """Return the most advanced *connected* open site per frame.

    Sites are reference midpoints of candidate facets. Bonds are undirected
    adjacency edges between zero-based site IDs. Recompute connectivity
    every frame to distinguish closure from permanent bond destruction.
    No derivative is taken across a missing front.
    """
    t = finite_array(times_ps, 1)
    r = finite_array(sites_a, 2)
    opening = finite_array(openings_a, 2)
    axis = finite_array(direction, 1)
    if (len(t) < 2 or np.min(np.diff(t)) <= 0 or r.shape[1] != 3
            or opening.shape != (len(t), len(r)) or not 0 < threshold_a < np.inf
            or axis.shape != (3,) or not np.linalg.norm(axis) or not len(seeds)):
        raise ValueError("Check times, facet coordinates, openings and direction")
    edges = [set() for _ in r]
    for i, j in bonds:
        if any(type(k) is not int or not 0 <= k < len(r) for k in (i, j)) or i == j:
            raise ValueError("Invalid facet adjacency")
        edges[i].add(j)
        edges[j].add(i)
    if any(type(k) is not int or not 0 <= k < len(r) for k in seeds):
        raise ValueError("Invalid crack seeds")
    position = r @ (axis / np.linalg.norm(axis))
    tip, count, remote = [], [], []
    for row in opening:
        broken = set(np.flatnonzero(row >= threshold_a))
        cluster = broken.intersection(seeds)
        todo = list(cluster)
        while todo:
            new = (edges[todo.pop()] & broken) - cluster
            cluster.update(new)
            todo.extend(new)
        tip.append(max(position[i] for i in cluster) if cluster else None)
        count.append(len(cluster))
        remote.append(len(broken)-len(cluster))
    v = [None if a is None or b is None else (b-a)*100/dt
         for a, b, dt in zip(tip, tip[1:], np.diff(t))]
    return dict(times_ps=t, tip_a=tip, connected=count, isolated=remote,
                interval_velocity_m_s=v)
