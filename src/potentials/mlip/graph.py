"""Build directed periodic graphs in checkpoint species order."""

import numpy as np
import torch
from scipy.spatial import cKDTree

from canvas.core.neighborlist import directed_neighbors


def atomic_graph(structures, model, head, *, sort_edges=False):
    """Batch disconnected cells, retaining opposite images and periodic loops."""
    pairs = (directed_neighbors(c, float(model.r_max))[:3] for c in structures)
    return _assemble(structures, model, head, pairs, sort_edges)


class _Skin:
    """One reference geometry and its Verlet half list in Cartesian Å."""

    def __init__(self, cell, xyz, cutoff):
        lattice = np.asarray(cell.lattice, dtype=float)
        flags = np.asarray(cell.pbc, dtype=bool)
        skin = 0.30
        self.dual = self.box = None
        if flags.any():
            # Keep the same search convention as half_neighbors. Expanding a
            # minimum-image box past L/2 would change its edge orientation.
            lengths = np.diag(lattice)
            if (flags.all() and np.array_equal(lattice, np.diag(lengths))
                    and 2 * cutoff < lengths.min()):
                self.box = lengths.copy()
                upper = np.nextafter(lengths.min() / 2, 0.)
                skin = min(skin, upper - cutoff)
            else:
                self.dual = np.linalg.pinv(lattice[flags])
                self.wrap = np.zeros_like(xyz, dtype=int)
                self.wrap[:, flags] = -np.floor(xyz @ self.dual).astype(int)
                self.flags = flags
                self.lattice = lattice.copy()
        self.origin = xyz.copy()
        self.limit2 = (skin / 2) ** 2
        src, dst, offsets, _ = directed_neighbors(cell, cutoff + skin)
        n = len(src) // 2
        self.i, self.j = src[:n].copy(), dst[:n].copy()
        self.images = offsets[:n].copy()
        self.translations = self.images @ lattice
        self.active = None
        self.order = None

    def _tree_order(self, xyz):
        # cKDTree visits leaf blocks in tree order. A new split can change
        # the summation order even when no pair crosses the radial cutoff.
        if self.box is not None:
            xyz = xyz % self.box
            xyz[xyz >= self.box] = 0.
        elif self.dual is not None:
            xyz = xyz + self.wrap @ self.lattice
        tree = cKDTree(xyz, boxsize=self.box)
        yield tree.size, tree.indices.tobytes()
        if self.dual is not None:
            # A translated tree may split ties differently due to rounding.
            for shift in self.image_vectors:
                other = cKDTree(xyz + shift)
                yield other.size, other.indices.tobytes()

    def accepts(self, xyz):
        # The sum of any two displacements must stay below the skin.
        # A change of wrapped representatives can reverse an image pair.
        delta = xyz - self.origin
        if not np.all(np.einsum("ij,ij->i", delta, delta) < self.limit2):
            return False
        if self.dual is not None and not np.array_equal(
            -np.floor(xyz @ self.dual), self.wrap[:, self.flags]
        ):
            return False
        # The shared neighbor search uses SciPy's 16-point leaves. A
        # one-leaf tree has no partition-dependent edge order.
        if len(xyz) <= 16 or np.array_equal(xyz, self.origin):
            return True
        if self.order is None:
            if self.dual is not None:
                images = self.images - self.wrap[self.j] + self.wrap[self.i]
                # Each image is a contiguous run in the half-list.
                start = np.any(np.diff(images, axis=0, prepend=[[0, 0, 0]]), axis=1)
                self.image_vectors = images[start] @ self.lattice
            self.order = tuple(self._tree_order(self.origin))
        return all(a == b for a, b in zip(self.order, self._tree_order(xyz)))

    def select(self, xyz, cutoff):
        # Reapply the exact open cutoff to every candidate, including self
        # images. A skin hit does not imply that the active edges are equal.
        dr = xyz[self.j] - xyz[self.i] + self.translations
        r2 = np.einsum("ij,ij->i", dr, dr)
        if np.any(r2 == 0):
            raise ValueError("Coincident sites in periodic graph")
        keep = r2 < cutoff**2
        if self.active is None or not np.array_equal(keep, self.active):
            i, j, shifts = self.i[keep], self.j[keep], self.images[keep]
            self.pair = (np.concatenate((i, j)), np.concatenate((j, i)),
                         np.concatenate((shifts, -shifts)))
            self.active = keep
        return self.pair


class _InferenceCache:
    """Bounded per-calculator image lists and static Torch batches.

    Called within the MACE precision lock. No force, position, strain,
    distance, model activation or gradient is cached.
    """

    def __init__(self):
        self.skins = []
        self.signature = None
        self.groups = []

    def neighbors(self, cell, cutoff):
        xyz = np.asarray(cell.cartesian_coords, dtype=float)
        signature = (tuple(cell.atomic_numbers), tuple(cell.pbc), cutoff,
                     np.asarray(cell.lattice, dtype=float).tobytes())
        if signature != self.signature:
            self.skins.clear()
            self.signature = signature
        for index, skin in enumerate(self.skins):
            if skin.accepts(xyz):
                if index:
                    self.skins.insert(0, self.skins.pop(index))
                return skin.select(xyz, cutoff)
        skin = _Skin(cell, xyz, cutoff)
        # Allow several NEB images, but keep only one large neighbor list.
        if len(xyz) > 16 or len(skin.i) > 8192:
            self.skins.clear()
        self.skins.insert(0, skin)
        del self.skins[8:]
        return skin.select(xyz, cutoff)

    def assemble(self, cells, model, head, pairs):
        param = next(model.parameters())
        key = (param.device, param.dtype, head, tuple(model.atomic_numbers.tolist()))
        # A pair tuple belongs to one immutable cell/species/active-mask
        # combination. Retain actual references, never recyclable integer ids.
        for old_key, refs, static, versions in self.groups:
            if (key != old_key or len(refs) != len(pairs)
                    or not all(a is b for a, b in zip(pairs, refs))):
                continue
            if any(t._version != v or t.requires_grad for t, v in versions):
                continue
            xyz = (cells[0].cartesian_coords if len(cells) == 1 else
                   np.vstack([c.cartesian_coords for c in cells]))
            positions = param.new_tensor(xyz).requires_grad_()
            return dict(static, positions=positions)

        graph = _assemble(cells, model, head, pairs, False)
        # prepare_graph assigns new, differentiable positions and shifts for
        # stress. Never pass the cached dictionary itself to the model.
        static = {k: t for k, t in graph.items() if k != "positions"}
        versions = [(t, t._version) for t in static.values()]
        # A full batch and its shorter final batch may alternate. Bound
        # storage independently of trajectory length or displacement count.
        if graph["edge_index"].shape[1] + len(graph["positions"]) > 8192:
            self.groups.clear()
        self.groups.insert(0, (key, tuple(pairs), static, versions))
        del self.groups[4:]
        return graph


def _inference_graphs(structures, model, head, cache=None):
    """Partition a requested batch into consecutive, whole, disconnected cells.

    Use graph sizes, not just frame counts. The budget is a scheduling
    heuristic, not an OOM guarantee: activations depend on the checkpoint.
    One float64 work unit per directed edge plus 1/4 per node bounds the
    sparse-chain workload without making an isolated atom free. A single
    larger cell must run intact; changing its images would change the PES.
    """
    cutoff = float(model.r_max)

    def neighbors(cell):
        if cache is None:
            return directed_neighbors(cell, cutoff)[:3]
        return cache.neighbors(cell, cutoff)

    def assemble(cells, pairs):
        if cache is None:
            return _assemble(cells, model, head, pairs, False)
        return cache.assemble(cells, model, head, pairs)

    if len(structures) == 1:
        yield assemble(structures, [neighbors(structures[0])])
        return
    # At float64, allow roughly two 128-atom chains or eight 16-atom
    # chains. Count *all* periodic edges, even when src == dst.
    budget = 576 * 4 * 8
    item_bytes = next(model.parameters()).element_size()
    cells, pairs, used = [], [], 0
    for cell in structures:
        pair = neighbors(cell)
        cost = item_bytes * (4 * len(pair[0]) + len(cell))
        if cells and used + cost > budget:
            yield assemble(cells, pairs)
            cells, pairs, used = [], [], 0
        cells.append(cell)
        pairs.append(pair)
        used += cost
    if cells:
        yield assemble(cells, pairs)


def _assemble(structures, model, head, pairs, sort_edges):
    """Assemble each neighbor list once, retaining input node order."""
    param = next(model.parameters())
    species = {int(z): i for i, z in enumerate(model.atomic_numbers.tolist())}
    ptr = [0]
    edges, offsets, shifts, types = [], [], [], []
    for cell, (src, dst, offset) in zip(structures, pairs):
        xyz = cell.cartesian_coords
        try:
            types.extend(species[int(z)] for z in cell.atomic_numbers)
        except KeyError as error:
            raise ValueError(f"Unsupported atomic number {error.args[0]}") from error
        if sort_edges:
            # Group each sender's periodic images in z, y, x order before
            # reduction to limit roundoff drift in foundation-model updates.
            order = np.lexsort((dst, *offset.T, src))
            src, dst, offset = src[order], dst[order], offset[order]
        edges.append(np.array([src, dst]) + ptr[-1])
        offsets.append(offset)
        shifts.append(offset @ cell.lattice)
        ptr.append(ptr[-1] + len(xyz))

    def indices(values):
        return torch.as_tensor(values, dtype=torch.long, device=param.device)

    return dict(
        positions=param.new_tensor(
            np.vstack([s.cartesian_coords for s in structures])
        ).requires_grad_(),
        node_attrs=torch.nn.functional.one_hot(indices(types), len(species)).to(
            param.dtype
        ),
        ptr=indices(ptr),
        batch=indices(np.repeat(np.arange(len(structures)), np.diff(ptr))),
        edge_index=indices(np.hstack(edges)),
        unit_shifts=param.new_tensor(np.vstack(offsets)),
        shifts=param.new_tensor(np.vstack(shifts)),
        cell=param.new_tensor(np.vstack([s.lattice for s in structures])),
        pbc=torch.as_tensor(
            np.array([s.pbc for s in structures]), device=param.device, dtype=torch.bool
        ),
        head=indices([head] * len(structures) if np.isscalar(head) else head),
    )
