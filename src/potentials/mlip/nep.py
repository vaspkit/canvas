"""Differentiable GPUMD NEP4 energy models using CANVAS neighbors and Torch."""

import math
from pathlib import Path

import numpy as np
import torch

from canvas.core.neighborlist import buffered_neighbors
from canvas.core.structure import Structure


def _read(path):
    """Read standard single-hidden-layer NEP4 or the equivalent v1 text layout."""
    return parse_model(Path(path).read_text().splitlines())


def parse_model(records):
    """Validate in-memory NEP records with the same rules as the file reader."""
    lines = [line.strip() for line in records if line.strip()]
    if len(lines) < 7:
        raise ValueError("Incomplete NEP header")
    kind, count, *species = lines[0].split()
    if len(species) != int(count) or not species or len(set(species)) != len(species):
        raise ValueError("Invalid NEP species count or duplicate species")
    if set(species) - Structure.ELEMENT_TO_Z.keys():
        raise ValueError("Unknown NEP element")
    if kind == "nep":
        if len(lines) < 11 or lines[1:3] != ["format_version 1", "model nep"]:
            raise ValueError("Only GPUMD format_version 1 energy models are supported")
        if lines[8].split()[0] != "energy_reference" or (
            len(lines[8].split()) != 1 + len(species)
            or any(float(x) != 0 for x in lines[8].split()[1:])
        ):
            raise ValueError("NEP requires zero explicit energy references")
        key, label, size = lines[9].split()
        index = 10 + int(size)
        if (key, label) != ("@", "parameters") or not 10 < index < len(lines):
            raise ValueError("Invalid NEP parameter block")
        if lines[index].split() != ["@", "q_scaler", str(len(lines) - index - 1)]:
            raise ValueError("Invalid NEP scaler block")
        lines = [
            f"nep4 {count} " + " ".join(species),
            *lines[3:8],
            *lines[10:index],
            *lines[index + 1 :],
        ]
    elif kind != "nep4":
        raise ValueError("Expected a standard NEP4 energy model without extra terms")
    fields = []
    for line, name, width in zip(
        lines[1:6], ("cutoff", "n_max", "basis_size", "l_max", "ann"), (4, 2, 2, 3, 2)
    ):
        label, *values = line.split()
        if label.lower() != name or len(values) != width:
            raise ValueError(f"Invalid or unsupported NEP {name} record")
        fields.append(values)
    cutoffs = tuple(map(float, fields[0][:2]))
    if (
        not np.isfinite(cutoffs).all()
        or min(cutoffs) <= 0
        or min(map(int, fields[0][2:])) < 1
    ):
        raise ValueError("Invalid NEP cutoffs or neighbor counts")
    orders, basis, angular, layers = [tuple(map(int, values)) for values in fields[1:]]
    degree, four, five = angular
    if not (
        1 <= degree <= 8
        and four in (0, 2)
        and five in (0, 1)
        and layers[0] > 0
        and layers[1] == 0
        and min(*orders, *basis) >= 0
    ):
        raise ValueError("Unsupported NEP angular terms or network dimensions")
    lines[5] = "ANN " + " ".join(fields[4])
    numbers = np.array([float(line) for line in lines[6:]])
    width = orders[0] + 1 + (orders[1] + 1) * (degree + bool(four) + five)
    ann = len(species) * layers[0] * (width + 2)
    size = (
        ann
        + 1
        + len(species) ** 2 * sum((n + 1) * (k + 1) for n, k in zip(orders, basis))
    )
    if len(numbers) != size + width or not np.isfinite(numbers).all():
        raise ValueError("NEP parameter count mismatch or nonfinite coefficients")
    if kind == "nep" and index != size + 10:
        raise ValueError("Incorrect NEP parameter block size")
    return (
        lines[:6],
        species,
        cutoffs,
        orders,
        basis,
        angular,
        layers[0],
        numbers,
        width,
    )


def _angular(unit, weights, center, natoms, angular):
    """Use real solid harmonics and Cartesian invariants of degrees 2, 3 and 4."""
    x, y, z = unit.unbind(1)
    degree, four, five = angular

    # Group weighted neighbor sums by center without forming an outer
    # product per bond. Avoid dense padding for highly uneven environments.
    counts = np.bincount(center, minlength=natoms)
    width = int(counts.max())
    if width and width * natoms <= 2 * len(center):
        order = np.argsort(center, kind="stable")
        slots = np.full((natoms, width), len(center), dtype=np.int64)
        slots[np.arange(width) < counts[:, None]] = order
        indices = torch.as_tensor(slots, device=unit.device)

        def gather(values):
            padded = torch.cat((values, values.new_zeros(1, values.shape[1])))
            return padded[indices]

        grouped = gather(weights).transpose(1, 2)

        def moments(values):
            return torch.bmm(grouped, gather(values))

    else:
        indices = torch.as_tensor(center, device=unit.device)

        def moments(values):
            terms = weights[:, :, None] * values[:, None, :]
            result = terms.new_zeros((natoms, *terms.shape[1:]))
            return result.index_add(0, indices, terms)

    # Associated Legendre recurrence without polar singularities. The real
    # and imaginary components carry the azimuthal factor (x + iy)^m.
    components = [[] for _ in range(degree)]
    factors = [[] for _ in range(degree)]
    real, imag = torch.ones_like(z), torch.zeros_like(z)
    for m in range(degree + 1):
        previous, current = torch.zeros_like(z), torch.ones_like(z)
        for ell in range(m, degree + 1):
            if ell:
                norm = (2 * ell + 1) / (4 * math.pi)
                if m:
                    norm *= 2 * math.factorial(ell - m) / math.factorial(ell + m)
                    components[ell - 1].append(imag * current)
                    factors[ell - 1].append(norm)
                components[ell - 1].append(real * current)
                factors[ell - 1].append(norm)
            previous, current = current, (
                (2 * ell + 1) * z * current - (ell + m) * previous
            ) / (ell - m + 1)
        real, imag = (
            (2 * m + 1) * (real * x - imag * y),
            (2 * m + 1) * (real * y + imag * x),
        )
    harmonics = torch.stack(sum(components, []), 1)
    spectrum = moments(harmonics).square() * torch.tensor(
        sum(factors, []), dtype=unit.dtype, device=unit.device
    )
    powers = [part.sum(2) for part in spectrum.split(list(map(len, components)), 2)]
    if four:
        # q222 is proportional to the cubic trace of the traceless quadrupole.
        identity = torch.eye(3, dtype=unit.dtype, device=unit.device)
        traceless = unit[:, :, None] * unit[:, None, :] - identity / 3
        quad = moments(traceless.flatten(1)).reshape(natoms, weights.shape[1], 3, 3)
        cubic = ((quad @ quad) * quad).sum((-1, -2))
        powers.append(-36 * 0.007499480826664 * cubic)
    if five:
        powers.append(0.026596810706114 * moments(unit).square().sum(2).square())
    return torch.cat(powers, dim=1)


class NEP(torch.nn.Module):
    """NEP4 model with a flat trainable parameter vector in GPUMD order."""

    def __init__(self, path, head=None):
        super().__init__()
        (
            self.header,
            species,
            self.radii,
            self.orders,
            self.basis,
            self.angular,
            self.hidden,
            numbers,
            self.width,
        ) = _read(path)
        self.types = {symbol: i for i, symbol in enumerate(species)}
        self.elements = set(species)
        self.cutoff = max(self.radii)
        self._cache = None
        self.parameters_flat = torch.nn.Parameter(
            torch.from_numpy(numbers[: -self.width])
        )
        self.register_buffer("scaler", torch.from_numpy(numbers[-self.width :]))

    @property
    def model(self):
        """Expose the optimizable module to the shared ML training engine."""
        return self

    def save(self, target):
        """Export the full parameter vector and unchanged descriptor scales."""
        numbers = torch.cat((self.parameters_flat.detach(), self.scaler))
        with Path(target).open("w") as stream:
            stream.write("\n".join(self.header) + "\n")
            np.savetxt(stream, numbers.cpu().numpy(), fmt="%.17g")

    def to_device(self, device):
        """Keep double precision except on explicitly requested Metal devices."""
        if device == "cpu":
            return self.cpu()
        if device == "cuda" and torch.cuda.is_available():
            return self.cuda()
        if device == "mps" and torch.backends.mps.is_available():
            return self.to(device=device, dtype=torch.float32)
        raise ValueError(f"Unavailable or unsupported NEP device: {device}")

    def _training_geometry(self, cells):
        """Cache immutable CPU training frames only, 64 MiB by default."""
        cache = {}
        budget = getattr(self, "_geometry_budget", 64 * 1024**2)
        for cell in cells:
            geometry = self._geometry(cell)
            budget -= sum(
                a.numel() * a.element_size() if torch.is_tensor(a) else a.nbytes
                for a in geometry
            )
            if budget < 0:
                break
            cache[id(cell)] = (cell, geometry)
        self._fixed_frames = cache

    def _geometry(self, cell):
        """Build the fixed geometry shared by all candidates in a population."""
        cached = getattr(self, "_fixed_frames", {}).get(id(cell))
        if cached is not None and cached[0] is cell:
            return cached[1]
        self._cache, i, j, vectors = buffered_neighbors(cell, self.cutoff, self._cache)
        distances = np.linalg.norm(vectors, axis=1)
        active = distances < self.cutoff
        i, j, vectors = i[active], j[active], vectors[active]
        device = self.parameters_flat.device
        if (
            np.any(distances < 1e-12)
            or not np.isfinite(cell.volume)
            or cell.volume <= 0
        ):
            raise ValueError("NEP requires distinct sites and a positive cell volume")
        centers = np.concatenate((i, j))
        center = torch.as_tensor(centers, device=device)
        neighbor = torch.as_tensor(np.concatenate((j, i)), device=device)
        bonds = torch.tensor(
            np.vstack((vectors, -vectors)),
            dtype=self.parameters_flat.dtype,
            device=device,
            requires_grad=True,
        )
        types = torch.tensor(
            [self.types[s] for s in cell.elements], dtype=torch.long, device=device
        )
        return bonds, center, neighbor, types, centers, distances[active]

    def _features(
        self, cell, params, bonds, center, neighbor, types, centers, distances
    ):
        """Compute unscaled descriptors using a single parameter vector."""
        device = params.device
        radii = bonds.norm(dim=1)
        count = len(self.types)
        size = self.hidden * (self.width + 2) * count
        offset = size + 1
        descriptors = []
        previous_basis = None
        for block, cutoff in enumerate(self.radii):
            n, k = self.orders[block] + 1, self.basis[block] + 1
            length = n * k * count**2
            coeff = params[offset : offset + length].reshape(n, k, count, count)
            offset += length
            if previous_basis != (cutoff, k):
                selected = np.tile(distances < cutoff, 2)
                mask = torch.as_tensor(selected, device=device)
                src, dst = center[mask], neighbor[mask]
                ratio = radii[mask] / cutoff
                xx = 2 * (ratio - 1).square() - 1
                terms = [torch.ones_like(xx), xx]
                for _ in range(2, k):
                    terms.append(2 * xx * terms[-1] - terms[-2])
                basis = (torch.stack(terms[:k], 1) + 1) * (
                    (torch.cos(math.pi * ratio) + 1) * 0.25
                )[:, None]
                previous_basis = (cutoff, k)
            if count == 1:
                weights = basis @ coeff[:, :, 0, 0].T
            elif count * count < k:
                # Avoid materializing an n x k coefficient matrix for every edge.
                projected = basis @ coeff.transpose(0, 1).reshape(k, -1)
                pairs = types[src] * count + types[dst]
                weights = projected.reshape(-1, n, count**2).gather(
                    2, pairs[:, None, None].expand(-1, n, 1)
                ).squeeze(2)
            else:
                weights = torch.einsum(
                    "nke,ek->en", coeff[:, :, types[src], types[dst]], basis
                )
            if block == 0:
                descriptors.append(
                    weights.new_zeros((len(cell), n)).index_add(0, src, weights)
                )
            else:
                unit = bonds[mask] / radii[mask, None]
                descriptors.append(
                    _angular(unit, weights, centers[selected], len(cell), self.angular)
                )
        return torch.cat(descriptors, 1)

    def _descriptors(self, cell):
        """Expose unscaled descriptors and geometry during initialization."""
        geometry = self._geometry(cell)
        features = self._features(cell, self.parameters_flat, *geometry)
        return features, *geometry[:4]

    def _energy(self, cell, params, bonds, geometry):
        """Evaluate total energy with explicit parameters for vectorized SNES."""
        types = geometry[2]
        features = self._features(cell, params, bonds, *geometry) * self.scaler
        count = len(self.types)
        size = self.hidden * (self.width + 2) * count
        ann = params[:size].reshape(count, -1)
        matrix = ann[:, : -2 * self.hidden].reshape(count, self.hidden, self.width)
        bias, output = ann[:, -2 * self.hidden :].chunk(2, dim=1)
        if count == 1:
            activation = features @ matrix[0].T - bias[0]
        else:
            activation = (
                torch.einsum("nhd,nd->nh", matrix[types], features) - bias[types]
            )
        return (activation.tanh() * output[types]).sum() - len(cell) * params[size]

    def forward(self, cell):
        """Return energy, forces and symmetric strain derivative per input volume."""
        bonds, *geometry = self._geometry(cell)
        center, neighbor = geometry[:2]
        energy = self._energy(cell, self.parameters_flat, bonds, geometry)
        (gradient,) = torch.autograd.grad(energy, bonds, create_graph=self.training)
        forces = bonds.new_zeros((len(cell), 3)).index_add(0, center, gradient)
        forces = forces.index_add(0, neighbor, -gradient)
        derivative = bonds.T @ gradient
        return energy, forces, (derivative + derivative.T) / (2 * cell.volume)

    def population(self, cell, candidates):
        """Evaluate independent candidate gradients in one bounded batch."""
        bonds, *geometry = self._geometry(cell)
        center, neighbor = geometry[:2]
        vectors = bonds.detach().expand(len(candidates), -1, -1).requires_grad_()

        def energy(params, edges):
            return self._energy(cell, params, edges, geometry)

        energies = torch.vmap(energy)(candidates, vectors)
        (gradient,) = torch.autograd.grad(energies.sum(), vectors)
        forces = vectors.new_zeros(len(candidates), len(cell), 3)
        forces.index_add_(1, center, gradient)
        forces.index_add_(1, neighbor, -gradient)
        derivative = vectors.detach().transpose(1, 2) @ gradient
        stress = (derivative + derivative.transpose(1, 2)) / (2 * cell.volume)
        return energies.detach(), forces, stress

    def evaluate(self, cell):
        """Enable Cartesian gradients even under an outer no_grad context."""
        with torch.enable_grad():
            energy, forces, stress = self(cell)
        return (
            energy.item(),
            forces.detach().cpu().numpy(),
            stress.detach().cpu().numpy(),
        )
