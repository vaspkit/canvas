"""Scalar order and periodic cluster topology on fixed sites."""

import numpy as np

from canvas.constants import KB_EV_PER_KELVIN


def ordering(occupation, sublattice, positions, q, temperature):
    """Binary occupancy (frames, sites), r in Å, q in rad/Å, scalar domains."""
    x = np.asarray(occupation, float)
    a = np.asarray(sublattice, bool)
    r, q = np.asarray(positions, float), np.atleast_2d(q)
    if (x.ndim != 2 or not len(x) or a.shape != (x.shape[1],)
            or not np.isin(x, (0, 1)).all() or a.all() or not a.any()
            or r.shape != (len(a), 3) or q.shape[1] != 3 or not temperature > 0):
        raise ValueError("Invalid binary occupancy, sublattice, geometry or T")
    m = x[:, a].mean(1)-x[:, ~a].mean(1)
    second = np.mean(m**2)
    amp = (x-x.mean(axis=1, keepdims=True)) @ np.exp(1j*r@q.T)
    return dict(order=m, absolute_order=np.mean(abs(m)),
                binder=1-np.mean(m**4)/(3*second**2) if second else None,
                susceptibility_ev_inv=len(a)*m.var()/(KB_EV_PER_KELVIN*temperature),
                structure_factor=np.mean(abs(amp)**2, axis=0)/len(a))


def clusters(selected, bonds):
    """Bonds (i,j,integer image shift) use zero-based site IDs.

    A winding requires a nonzero shift sum on a closed walk. A single
    boundary-crossing bond is insufficient even in a nonorthogonal cell.
    """
    nodes = set(selected)
    graph = {i: [] for i in nodes}
    for i, j, shift in bonds:
        v = np.asarray(shift)
        if v.shape != (3,) or not np.issubdtype(v.dtype, np.integer):
            raise ValueError("Expected three integer image indices")
        if i in nodes and j in nodes:
            graph[i].append((j, v))
            graph[j].append((i, -v))
    result = []
    while nodes:
        start = min(nodes)
        nodes.remove(start)
        image = {start: np.zeros(3, int)}
        winding = np.zeros(3, bool)
        stack = [start]
        while stack:
            i = stack.pop()
            for j, shift in graph[i]:
                target = image[i]+shift
                if j in image:
                    winding |= image[j] != target
                else:
                    nodes.remove(j)
                    image[j] = target
                    stack.append(j)
        result.append(dict(sites=sorted(image), winding=winding.tolist()))
    return result


def chemical_order(actual, expected, bonds):
    """Occupancy and binary order on labelled sites. None denotes unmapped."""
    from collections import Counter

    labels = sorted(set(expected))
    if (len(labels) != 2 or len(actual) != len(expected)
            or not set(actual) <= set(labels+[None])):
        raise ValueError("Supply two parent species and one observation per site.")
    table = {a: Counter() for a in labels}
    missing = []
    environments = [Counter() for _ in actual]
    for i, (x,y) in enumerate(zip(actual,expected)):
        if x is None:
            missing.append(i)
        else:
            table[y][x] += 1
    for i,j in bonds:
        if i == j or min(i,j) < 0 or max(i,j) >= len(actual):
            raise ValueError("Use distinct zero-based site pairs.")
        if actual[i] is not None and actual[j] is not None:
            environments[i][actual[j]] += 1
            environments[j][actual[i]] += 1
    out = dict(occupancy=table, unmapped=missing, local_counts=environments,
               antisite_fraction=None, long_range=None, warren_cowley=None)
    if missing:
        return out
    if Counter(actual) != Counter(expected):
        raise ValueError("Composition changed from the ordered parent.")
    a,b = labels
    neighbors = sum((row for row,x in zip(environments, actual) if x == a), Counter())
    count = sum(neighbors.values())
    out.update(antisite_fraction=(table[a][b]+table[b][a])/len(actual),
               long_range=table[a][a]/expected.count(a)-table[b][a]/expected.count(b),
               warren_cowley=1-neighbors[b]/count*len(actual)/expected.count(b) if count else None)
    return out


def size_statistics(samples, bins):
    """Compare order distributions and scalar Binder cumulants at matched T."""
    edges = np.asarray(bins, float)
    if (len(samples) < 2 or edges.ndim != 1 or len(edges) < 2
            or not np.isfinite(edges).all() or min(np.diff(edges)) <= 0):
        raise ValueError("Require at least two sizes and common ordered bin edges.")
    rows = []
    for size, values in sorted(samples.items()):
        x = np.asarray(values, float)
        if (size <= 0 or x.ndim != 1 or not x.size or not np.isfinite(x).all()
                or min(x) < edges[0] or max(x) > edges[-1]):
            raise ValueError("Supply positive sizes and samples within common bins.")
        m2 = np.mean(x**2)
        rows.append(dict(size=size, probability=np.histogram(x,edges)[0]/len(x),
                         absolute_order=np.mean(abs(x)), binder=1-np.mean(x**4)/(3*m2**2) if m2 else None))
    return rows
