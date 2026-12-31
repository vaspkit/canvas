"""CPU MEAM with image-resolved screening and differentiable site energies."""

import hashlib
import json
from pathlib import Path
import re

import numpy as np

from canvas.core.neighborlist import half_neighbors
from canvas.core.structure import Structure
from canvas.potentials.base import BasePotential
from canvas.potentials.empirical.manybody import _angles
from canvas.potentials.empirical.meam_tables import Tables


def meam_options(params):
    """Preserve explicit library indexing across input routes."""
    if str(params.get("potential_type", params.get("potential"))).lower() != "meam":
        return {}
    return {key: params.get(key) for key in ("library_file", "meam_elements")}


def _header_order(path, library):
    """Use an explicit pair_coeff comment only when both filenames match."""
    orders = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.lstrip().startswith("#"):
            continue
        match = re.search(r"\bpair_coeff\s+\*\s+\*\s+(\S+)\s+(.+)", line)
        if not match or Path(match[1]).stem != library.stem:
            continue
        fields = match[2].split()
        if path.name in fields:
            labels = tuple(fields[:fields.index(path.name)])
            if labels and all(x in Structure.ELEMENT_TO_Z for x in labels):
                orders.add(labels)
    if len(orders) != 1:
        raise ValueError("Set meam_elements in library index order, e.g. Si C")
    return orders.pop()


def _cut(x):
    return (1 - (1 - x.clamp(0, 1)) ** 4) ** 2


def _screen(table, center, a, b, v, r):
    """Product of smooth radial and elliptical three-body screening factors."""
    import torch

    weights = _cut((table.options["rc"] - r) / table.options["delr"])
    u, k = _angles(center)
    if len(u) == 0:
        return weights
    x = (r[k] / r[u]) ** 2
    y = (v[k] - v[u]).square().sum(1) / r[u].square()
    den = 1 - (x - y).square()
    mask = den.detach().numpy() > 1e-14
    index = (a[u[mask]], b[u[mask]], b[k[mask]])
    lo, hi = [
        torch.as_tensor(table.p[key][index], dtype=r.dtype)
        for key in ("Cmin", "Cmax")
    ]
    c = 1 + 2 * (x[mask] + y[mask] - 1) / den[mask]
    factors = _cut((c - lo) / (hi - lo))
    return weights.scatter_reduce(0, torch.as_tensor(u[mask]), factors, "prod")


def _embedding(table, types, center, b, unit, r, s):
    """Contract the first three Cartesian moments with their trace corrections."""
    import torch

    def reduce(values):
        shape = (len(types), *values.shape[1:])
        return values.new_zeros(shape).index_add(0, torch.as_tensor(center), values)

    beta = torch.as_tensor(table.beta[b], dtype=r.dtype)
    density = torch.as_tensor(table.rho[b], dtype=r.dtype) * s
    radial = density[:, None] * torch.exp(
        -beta * (r / torch.as_tensor(table.re[b], dtype=r.dtype) - 1)[:, None]
    )
    rho = reduce(radial[:, 0])
    t = torch.as_tensor(table.t[b], dtype=r.dtype)
    alloy = table.options["ialloy"]
    angular = radial[:, 1:]
    if alloy == 2:
        avg = torch.as_tensor(table.t[types], dtype=r.dtype)
    else:
        numerator = reduce(t * radial[:, :1])
        if alloy == 1:
            angular = angular * t
            avg = numerator / reduce(t.square() * radial[:, :1]).clamp_min(1e-30)
        else:
            avg = numerator / rho[:, None].clamp_min(1e-30)
    second = unit[:, :, None] * unit[:, None, :]
    third = second[:, :, :, None] * unit[:, None, None, :]

    def moment(order, basis):
        return reduce(angular[:, order, None] * basis.flatten(1)).square().sum(1)

    invariants = torch.stack(
        [
            moment(0, unit),
            moment(1, second) - reduce(angular[:, 1]).square() / 3,
            moment(2, third) - 0.6 * moment(2, unit),
        ],
        dim=1,
    )
    gamma = (avg * invariants).sum(1) / rho.square().clamp_min(1e-60)
    factor = torch.empty_like(gamma)
    for flag in set(table.ibar[types]):
        mask = table.ibar[types] == flag
        g = gamma[mask]
        if flag == 1:
            factor[mask] = torch.exp(g / 2)
        elif flag == 3:
            factor[mask] = 2 * torch.sigmoid(g)
        elif flag == -5:
            factor[mask] = (1 + g).sign() * (1 + g).abs().sqrt()
        else:
            factor[mask] = torch.where(
                g < -0.99,
                0.1 * (0.99 / (-g).clamp_min(0.99)) ** 49.5,
                (1 + g).clamp_min(0.01).sqrt(),
            )
    norm = rho * factor / torch.as_tensor(table.background[types], dtype=r.dtype)
    term = torch.where(
        norm > 0,
        norm * norm.clamp_min(1e-300).log(),
        -norm * table.options["emb_lin_neg"],
    )
    return torch.as_tensor((table.scale * table.ec)[types], dtype=r.dtype) * term


class MEAMPotential(BasePotential):
    """Read an ordered MEAM library subset and its alloy parameter file."""

    ifc3_space_group = True

    def __init__(self, model_path, library_file, meam_elements):
        library = self.require_potential_file(library_file, owner="MEAM library_file")
        digest = self._model_file_digest(library)
        with self._model_file_load(model_path) as path:
            if not meam_elements:
                meam_elements = _header_order(path, library)
            if isinstance(meam_elements, str):
                meam_elements = meam_elements.replace(",", " ").split()
            if not meam_elements or any(
                s.count(":") > 1 or not all(s.split(":")) for s in meam_elements
            ):
                raise ValueError("Expected meam_elements as symbols or symbol:label pairs")
            labels = [s.split(":")[-1] for s in meam_elements]
            self.elements = tuple(s.split(":")[0] for s in meam_elements)
            if len(set(self.elements)) != len(labels):
                raise ValueError("Duplicate MEAM chemical symbols")
            self.table = Tables(library, path, labels)
        if digest != self._model_file_digest(library):
            raise ValueError("MEAM library changed during loading")
        self.model_path = str(path)
        self.library_file = str(library)
        self.cutoff = self.table.options["rc"]
        # A screening atom can lie beyond the pair cutoff near either endpoint.
        # For Cmax <= 2 the farthest point is the opposite endpoint.
        upper = max(2.0, float(self.table.p["Cmax"].max()))
        self.screen_radius = self.cutoff * upper / (2 * np.sqrt(upper - 1))
        self.dtype = "float64"
        super().__init__(
            model_path=str(path),
            library_file=str(library),
            library_sha256=digest,
            meam_elements=tuple(meam_elements),
        )

        # Phonon restart keys must include both artifacts and the index order.
        self.checkpoint_fingerprint = hashlib.sha256(
            json.dumps([
                self._loaded_model_file_identity["sha256"], digest, meam_elements
            ]).encode()
        ).hexdigest()

    def _checkpoint_model_file(self):
        identity = super()._checkpoint_model_file()
        return {**identity, **self.config}

    def validate_elements(self, elements):
        missing = set(elements) - set(self.elements)
        if missing:
            raise ValueError(f"Missing meam_elements for {sorted(missing)}")
        self.table.prepare(sorted({self.elements.index(x) for x in elements}))

    def _energy(self, types, center, other, v):
        import torch

        table = self.table
        a, b = types[center], types[other]
        r = v.norm(dim=1)
        if torch.any(r <= 1e-12):
            raise ValueError("Overlapping MEAM atoms")
        screen = _screen(table, center, a, b, v, r)
        active = r < table.options["rc"]
        ids = active.detach().numpy()
        r, v, screen = r[active], v[active], screen[active]
        center, a, b = center[ids], a[ids], b[ids]
        if not len(center):
            return v.sum() * 0
        embedding = _embedding(table, types, center, b, v / r[:, None], r, screen)
        x = r / table.dr
        grid = x.long()
        u = x - grid
        pair = torch.zeros_like(x)
        for i, j in set(zip(a, b)):
            mask = (a == i) & (b == j)
            data = torch.as_tensor(table.tables[i, j], dtype=r.dtype)
            left, m = data[grid[mask]].T
            right, n = data[grid[mask] + 1].T
            t = u[mask]
            pair[mask] = left + t * (
                m
                + t
                * (3 * (right - left) - 2 * m - n + t * (m + n - 2 * (right - left)))
            )
        return embedding.sum() + 0.5 * (pair * screen).sum()

    def compute(self, struct, compute_forces=True, compute_stress=True):
        """Return eV, eV/Å and tension-positive eV/Å³ using bond gradients."""
        import torch

        if compute_stress and any(struct.pbc) and not struct.volume > 0:
            raise ValueError("MEAM stress requires positive volume")
        self.validate_elements(struct.elements)
        types = np.array([self.elements.index(s) for s in struct.elements])
        i, j, _, dr, _ = half_neighbors(
            struct.cartesian_coords,
            struct.lattice,
            tuple(struct.pbc),
            self.screen_radius,
        )
        center = np.r_[i, j]
        order = np.argsort(center)
        vectors = np.vstack([dr, -dr])[order].astype(self.dtype, copy=False)
        need_stress = compute_stress and any(struct.pbc)
        forces = np.zeros((len(types), 3), dtype=self.dtype) if compute_forces else None
        stress = np.zeros((3, 3), dtype=self.dtype) if need_stress else None
        if not len(i):
            return 0.0, forces, stress
        center, other = center[order], np.r_[j, i][order]
        with torch.enable_grad():
            v = torch.tensor(
                vectors,
                dtype=getattr(torch, self.dtype),
                requires_grad=bool(compute_forces or need_stress),
            )
            energy = self._energy(types, center, other, v)
            if not torch.isfinite(energy):
                raise ValueError("Nonfinite MEAM energy")
            if v.requires_grad:
                grad = torch.autograd.grad(energy, v)[0].numpy()
                if not np.isfinite(grad).all():
                    raise ValueError("Nonfinite MEAM derivative")
                if compute_forces:
                    np.add.at(forces, center, grad)
                    np.add.at(forces, other, -grad)
                if need_stress:
                    virial = vectors.T @ grad
                    stress = (virial + virial.T) / (2 * struct.volume)
        return float(energy.detach()), forces, stress
