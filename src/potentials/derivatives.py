"""Energy derivatives at fixed neighbour topology, in eV and angstroms.

Only NumPy arrays leave this module. Torch is imported on demand. No method
switch is permitted once the backend has started evaluating an energy.
"""

from contextlib import contextmanager, nullcontext
from importlib.util import find_spec

import numpy as np

METHODS = ("finite_difference", "autodiff", "auto")


def derivative_spec(section):
    """Share the three method names and the historical sampling default."""
    from canvas.io.schema import ParamSpec

    return ParamSpec(
        name="derivative_method",
        section=section.upper(),
        type=str,
        default=METHODS[0],
        choices=METHODS,
        description="Target derivatives: existing sampling, autodiff or auto.",
    )


def derivative_capabilities(potential):
    """Describe native graph support without importing torch or probing forces."""
    from .empirical.lennard_jones import LennardJonesPotential
    from .mlip.mace import MACEPotential
    from .mlip.mace_field import MACEFieldPotential

    backend = type(potential)
    supported = (MACEPotential, MACEFieldPotential, LennardJonesPotential)
    reason = ""
    if backend not in supported:
        reason = f"{backend.__name__} has no differentiable energy adapter"
    elif find_spec("torch") is None:
        reason = "autodiff requires PyTorch"
    elif getattr(getattr(potential, "_calculator", None), "length_units_to_A", 1) != 1:
        reason = "non-Angstrom length scaling is unsupported"
    return dict(
        backend=backend.__name__,
        dtype=str(getattr(potential, "dtype", "unknown")),
        device=str(getattr(potential, "device", "cpu")),
        reason=reason,
        max_order=0 if reason else 3,
        electric=not reason and backend is MACEFieldPotential,
    )


def requested_method(params):
    """Normalize and validate Python and file-based parameters identically."""
    choice = str(params.get("derivative_method", METHODS[0])).strip().lower()
    if choice not in METHODS:
        raise ValueError(f"derivative_method must be one of {METHODS}")
    return choice


def select_method(potential, params, *, unsupported="", electric=False):
    """Resolve once before sampling. Explicit requests never fall back."""
    choice = requested_method(params)
    if choice == METHODS[0]:
        return choice
    info = derivative_capabilities(potential)
    reason = unsupported or info["reason"]
    if electric and not info["electric"]:
        reason = reason or "electric enthalpy derivatives require MACE-Field"
    if reason and choice == "autodiff":
        raise ValueError(f"Cannot use autodiff: {reason}")
    actual = METHODS[0] if reason else "autodiff"
    print(
        f"[derivative_method] {choice} -> {actual}" + (f" ({reason})" if reason else "")
    )
    return actual


def _lj_energy(model, struct, u, deformation):
    """Each pair/image occurs once. The shifted LJ cutoff has no derivative."""
    from canvas.core.neighborlist import half_neighbors

    i, j, _, dr, r = half_neighbors(
        struct.cartesian_coords,
        struct.lattice,
        struct.pbc,
        model.cutoff * (1 + 1e-12),
    )
    if (r <= 0).any() or (abs(r - model.cutoff) <= 1e-12 * model.cutoff).any():
        raise ValueError("LJ derivative undefined at coincidence or cutoff")
    vectors = u.new_tensor(dr) @ deformation.T + (u[j] - u[i])
    six = (model.sigma**2 / vectors.square().sum(1)) ** 3
    return (4 * model.epsilon * (six.square() - six) - model.v_shift).sum()


def _third_order_ops():
    """Keep LayerNorm statistics on the graph for third derivatives only.

    Torch 2.2 fused LayerNorm saves detached statistics for double backward.
    Use the identical biased variance and epsilon with differentiable
    primitives during this thread's energy evaluation.
    """
    import torch
    from torch.overrides import TorchFunctionMode

    def normalize(input, normalized_shape, weight=None, bias=None, eps=1e-5):
        axes = tuple(range(-len(normalized_shape), 0))
        centered = input - input.mean(dim=axes, keepdim=True)
        variance = centered.square().mean(dim=axes, keepdim=True)
        value = centered * torch.rsqrt(variance + eps)
        if weight is not None:
            value = value * weight
        return value if bias is None else value + bias

    class ThirdOrder(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.nn.functional.layer_norm:
                func = normalize
            return func(*args, **(kwargs or {}))

    return ThirdOrder()


@contextmanager
def _energy(potential, struct, *, green=False, third=False, cartesian=False):
    """Differentiate at zero nonaffine u[N,3] and engineering strain eta[6].

    Rows x, lattice and periodic offsets all transform by F.T. Independent
    Cartesian u is added *after* deformation. The cubic Taylor polynomial
    of sqrt(I + 2 eta) is exact through order three at zero Green strain.
    """
    info = derivative_capabilities(potential)
    if info["reason"]:
        raise ValueError(info["reason"])
    import torch

    from .mlip.mace_loader import precision

    observe = getattr(potential, "_screen_derivative", None)
    if observe is not None:
        observe(struct)
    dtype = getattr(torch, np.dtype(potential.dtype).name)
    calc = getattr(potential, "_calculator", None)
    device = next(calc.models[0].parameters()).device if calc else "cpu"
    with torch.enable_grad(), precision(dtype):
        u = torch.zeros(
            (struct.num_atoms, 3), dtype=dtype, device=device, requires_grad=True
        )
        eta = u.new_zeros(6, requires_grad=True)
        xx, yy, zz, yz, xz, xy = eta
        eps = torch.stack((xx, xy / 2, xz / 2, xy / 2, yy, yz / 2, xz / 2, yz / 2, zz))
        eps = eps.reshape(3, 3)
        deformation = torch.eye(3, dtype=dtype, device=device) + eps
        if green:
            deformation = deformation + 0.5 * (eps @ eps @ eps - eps @ eps)
        field = None
        if calc is None:
            energy = _lj_energy(potential, struct, u, deformation)
        else:
            from .mlip.graph import atomic_graph

            model = calc.models[0]
            head = potential.dataset_type if info["electric"] else calc.head
            graph = atomic_graph([struct], model, calc.available_heads.index(head))
            graph["positions"] = graph["positions"].detach() @ deformation.T + u
            graph["cell"] = graph["cell"] @ deformation.T
            graph["shifts"] = graph["unit_shifts"] @ graph["cell"]
            if info["electric"]:
                if not any(struct.pbc) or not struct.volume > 0:
                    raise ValueError("MACE-Field requires a periodic cell")
                field = u.new_tensor(potential.electric_field, requires_grad=True)
                graph["electric_field"] = field
            context = _third_order_ops() if green or third else nullcontext()
            if cartesian and not (green or third or info["electric"]):
                from .mlip._fused import _inference

                context = _inference(model, None, curvature=True)
            with context:
                out = model(
                    graph, training=False, compute_force=False, compute_stress=False
                )
            energy = out["energy"].sum() * getattr(calc, "energy_units_to_eV", 1)
        if not torch.isfinite(energy):
            raise FloatingPointError("Nonfinite reference energy")
        yield energy, u, eta, field, deformation


def _grad(value, arg, *, higher=False):
    import torch

    return torch.autograd.grad(
        value,
        arg,
        create_graph=higher,
        retain_graph=True,
    )[0]


def _array(value):
    array = value.detach().cpu().numpy()
    if not np.isfinite(array).all():
        raise FloatingPointError("Nonfinite automatic derivative")
    return array


def _jacobian(values, arg):
    return np.stack([_array(_grad(x, arg)).ravel() for x in values.flatten()])


def _indices(values, size):
    idx = np.asarray(values)
    if (
        idx.ndim != 1
        or not idx.size
        or idx.dtype.kind not in "iu"
        or idx.min() < 0
        or idx.max() >= size
    ):
        raise ValueError(f"Expected nonempty zero-based indices below {size}")
    return idx.astype(int)


def _products(potential, gradient, u, vectors):
    """Batched reverse products [batch, 3*N] with no full Hessian."""
    import torch

    v = u.new_tensor(vectors).reshape(-1, *u.shape)
    if getattr(potential, "_calculator", None) is not None:
        # Serialized e3nn kernels read tensor storage directly. Torch 2.2
        # vmap tensors have no such storage. Reuse one MACE forward graph,
        # differentiating each direction separately without changing methods.
        return np.stack([_array(_grad((gradient * x).sum(), u)).ravel() for x in v])
    value = torch.autograd.grad(
        gradient,
        u,
        grad_outputs=v,
        is_grads_batched=True,
        retain_graph=True,
    )[0]
    return _array(value).reshape(len(v), -1)


def compute_hvp_batch(potential, structure, vectors):
    """Apply K to Cartesian directions [B,3*N] in a single energy graph."""
    v = np.asarray(vectors, float)
    if (
        v.ndim != 2
        or not len(v)
        or v.shape[1] != 3 * structure.num_atoms
        or not np.isfinite(v).all()
    ):
        raise ValueError("Expected finite Cartesian directions [B,3*N]")
    with _energy(potential, structure, cartesian=True) as (energy, u, *_):
        return _products(potential, _grad(energy, u, higher=True), u, v)


def hessian_rows(potential, structure, rows, *, batch_size=1):
    """Stream selected Cartesian rows of -dF/du [eV/Å²] in input order."""
    indices = _indices(rows, 3 * structure.num_atoms)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    with _energy(potential, structure, cartesian=True) as (energy, u, *_):
        gradient = _grad(energy, u, higher=True)
        # MACE uses serial VJPs even for batches. Indexing the seed is
        # equivalent to a one-hot product and needs no [batch, 3*N] array.
        if batch_size == 1 or getattr(potential, "_calculator", None) is not None:
            for index in indices:
                yield _array(_grad(gradient.flatten()[index], u)).ravel()
        else:
            for start in range(0, len(indices), batch_size):
                block = indices[start : start + batch_size]
                directions = np.zeros((len(block), u.numel()))
                directions[np.arange(len(block)), block] = 1
                yield from _products(potential, gradient, u, directions)


def _site_products(potential, structure, seeds):
    """Stream K v [eV/Å²] for unit vectors supported on one site.

    Each (site, xyz) seed contracts only three entries of grad E. The
    remaining derivative spans the entire supercell, in atom-major order.
    No dense direction matrix or extra forward pass is needed.
    """
    with _energy(potential, structure, cartesian=True) as (energy, u, *_):
        gradient = _grad(energy, u, higher=True)
        for site, xyz in seeds:
            slope = gradient[site] @ u.new_tensor(xyz)
            yield _array(_grad(slope, u)).ravel()


def compute_hessian(potential, structure, *, atoms=None):
    """Return a (3*n_selected, 3*N) Hessian with atom-major xyz indexing."""
    info = derivative_capabilities(potential)
    if info["reason"]:
        raise ValueError(info["reason"])
    count = structure.num_atoms
    ids = np.arange(count) if atoms is None else _indices(atoms, count)
    rows = (3 * ids[:, None] + np.arange(3)).ravel()
    result = np.empty((len(rows), 3 * count), dtype=np.dtype(potential.dtype))
    for i, row in enumerate(hessian_rows(potential, structure, rows)):
        result[i] = row
    return result


def compute_hvp(potential, structure, vector):
    """Return d(grad E dot v)/du with v shaped (N,3) or (3*N,)."""
    v = np.asarray(vector, float)
    n = structure.num_atoms
    if v.shape not in ((n, 3), (3 * n,)) or not np.isfinite(v).all():
        raise ValueError("Expected a finite Cartesian vector of length 3*N")
    with _energy(potential, structure, cartesian=True) as (energy, u, *_):
        product = (_grad(energy, u, higher=True) * u.new_tensor(v.reshape(n, 3))).sum()
        return _array(_grad(product, u)).reshape(v.shape)


def third_rows(potential, structure, pairs):
    """Stream K[i,j,:] in eV/Å³. Retain only one second derivative graph."""
    with _energy(potential, structure, third=True) as (energy, u, *_):
        gradient = _grad(energy, u, higher=True).flatten()
        previous = None
        for pair in pairs:
            i, j = _indices(pair, gradient.numel())
            if i != previous:
                row = _grad(gradient[i], u, higher=True).flatten()
                previous = i
            yield _array(_grad(row[j], u)).ravel()


def compute_third_derivatives(potential, structure, pairs):
    """Return (len(pairs), 3*N) for specified Cartesian index pairs only."""
    return np.stack(list(third_rows(potential, structure, pairs)))


def compute_strain_hessian(potential, structure):
    """Return clamped d²E/deta² [6,6] in eV, before volume normalization."""
    with _energy(potential, structure) as (energy, _, eta, *_):
        return _jacobian(_grad(energy, eta, higher=True), eta)


def compute_internal_strain(potential, structure):
    """Return Lambda = d²E/(du deta) [3*N,6], in eV/Å."""
    with _energy(potential, structure) as (energy, u, eta, *_):
        return _jacobian(_grad(energy, eta, higher=True), u).T


def _internal(struct, energy, u, mixed, tol):
    """Solve K du/deta = -Lambda only in the mobile optical subspace."""
    free = struct.selective_mask
    free = np.ones(tuple(u.shape), bool) if free is None else np.asarray(free, bool)
    g = _grad(energy, u, higher=True)
    if np.linalg.norm(_array(g) * free, axis=1).max() > tol:
        raise ValueError("Relaxed-ion response requires an equilibrated reference")
    mask = free.ravel()
    shifts = np.tile(np.eye(3), (len(free), 1))[mask][:, free.all(axis=0)]
    basis = np.linalg.qr(shifts, mode="complete")[0][:, shifts.shape[1] :]
    du = np.zeros_like(mixed)
    if basis.shape[1]:
        k = _jacobian(g, u)[np.ix_(mask, mask)]
        reduced = basis.T @ k @ basis
        eig = np.linalg.eigvalsh(reduced)
        if eig.min() <= max(1.0, eig.max()) * np.finfo(k.dtype).eps * len(k):
            raise ValueError("Unstable or singular internal Hessian")
        du[mask] = -basis @ np.linalg.solve(reduced, basis.T @ mixed[mask])
    return du


def _cauchy(tangent, stress):
    """Convert d²E/deta² to V0*d(sigma)/deta including prestress.

    sigma = P F.T / det F. At F=I, sym(dP) is the energy Hessian and
    sym(P dF.T) - tr(dF) P is the purely geometric contribution.
    """
    from canvas.soec.deformations import voigt_to_strain_tensor

    s = voigt_to_strain_tensor(stress * np.array([1, 1, 1, 2, 2, 2]))
    out = tangent.copy()
    for col, axis in enumerate(np.eye(6)):
        eps = voigt_to_strain_tensor(axis)
        extra = (s @ eps + eps @ s) / 2 - np.trace(eps) * s
        out[:, col] += extra[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
    return out


def strain_response(
    potential,
    structure,
    *,
    relaxed=False,
    force_tol=1e-5,
    stress=False,
    third=False,
    electric=False,
):
    """Return cell derivatives in eV and nonaffine response in Å per strain.

    Third order uses Green strain. Along u = du/deta @ eta the cubic
    coefficient is exact at equilibrium: all u'' terms multiply either the
    force or K du/deta + Lambda, both zero in the mobile subspace.
    """
    if third and (stress or electric):
        raise ValueError("Third-order response requires Green energy derivatives")
    with _energy(potential, structure, green=third) as (energy, u, eta, field, f):
        g = _grad(energy, eta, higher=True)
        mixed = _jacobian(g, u).T if relaxed else None
        du = (
            _internal(structure, energy, u, mixed, force_tol)
            if relaxed
            else np.zeros((u.numel(), 6))
        )
        result = dict(du=du, reference_gradient=_array(g))
        if third:

            def along(value):
                slope = _grad(value, eta, higher=True)
                if relaxed and du.any():
                    slope = slope + _grad(value, u, higher=True).ravel() @ u.new_tensor(
                        du
                    )
                return slope

            first = along(energy)
            c2 = np.empty((6, 6))
            c3 = np.empty((6, 6, 6))
            for i in range(6):
                row = along(first[i])
                c2[i] = _array(row)
                for j in range(i, 6):
                    c3[i, j] = c3[j, i] = _array(along(row[j]))
            return dict(result, stiffness=c2, third=c3)
        c = _jacobian(g, eta)
        if relaxed:
            c += mixed.T @ du
        result["stiffness"] = _cauchy(c, _array(g)) if stress else c
        if electric:
            if field is None:
                raise ValueError("A field-dependent energy is required")
            import torch

            from canvas.polarization.normalization import SI_FACTORS, periodic_measure

            dim, measure = periodic_measure(structure)
            dipole = -_grad(energy, field, higher=True)
            # P = p/(J V0), and the proper pullback is J F^-1 P.
            # For a sheet only in-plane strains are used, so J is area ratio.
            scale = SI_FACTORS[dim] / measure
            result["proper"] = scale * _jacobian(torch.linalg.solve(f, dipole), eta)
            result["improper"] = scale * _jacobian(dipole / torch.det(f), eta)
            result["ionic"] = scale * (_jacobian(dipole, u) @ du)
        return result


def compute_piezoelectric_response(
    potential, structure, *, relaxed=False, force_tol=1e-5
):
    """Clamped proper/improper and additive ionic terms in C/m² or C/m."""
    from canvas.piezoelectricity.tensors import components

    ids = components(structure)
    result = strain_response(
        potential,
        structure,
        relaxed=relaxed,
        force_tol=force_tol,
        stress=True,
        electric=True,
    )
    return {key: result[key][:, ids] for key in ("proper", "improper", "ionic")}
