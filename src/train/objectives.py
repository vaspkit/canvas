"""Dimensionless losses on matched, differentiable physical observables."""

import math


UNITS = {
    "gsfe": "mJ/m^2",
    "phase": "eV/atom",
    "surface": "J/m^2",
    "tensile_3d": "GPa",
    "tensile_2d": "N/m",
    "tensile_1d": "nN",
    "elastic_2d": "N/m",
    "elastic_1d": "nN",
    "energy": "eV/cell",
    "forces": "eV/angstrom",
    "stress": "GPa",
    "energy_difference": "eV",
    "elastic": "GPa",
    "elastic_tensor": "GPa",
    "eos": "eV/atom",
    "defect": "eV",
    "migration": "eV",
    "polarization": "C/m^2",
    "dynamical_matrix": "THz^2",
}


def property_loss(predictions, labels):
    """Return a differentiable total and weighted terms, preserving the graph.

    For each property k, L_k = w_k mean[((prediction - target)/scale_k)^2].
    Inputs are matched in the same frame, units and polarization branch.
    A Hermitian mass-weighted D[..., n, n] in THz² is compared through
    its sorted eigenvalues (negative for imaginary modes). A split target
    in an unresolved eigenspace has no basis-independent gradient.
    """
    import torch

    if not labels or predictions.keys() != labels.keys():
        raise ValueError("Supply one label record per predicted property")
    terms = {}
    for key, x in predictions.items():
        row = labels[key]
        if key not in UNITS or row["unit"] != UNITS[key]:
            raise ValueError(f"Unexpected property or unit for {key}")
        matrix = key == "dynamical_matrix"
        if not (x.is_floating_point() or matrix and x.is_complex()):
            raise ValueError(f"Unexpected prediction type for {key}")
        if not x.numel() or not torch.isfinite(x).all():
            raise ValueError(f"Expected finite real predictions for {key}")
        y = torch.as_tensor(row["target"], dtype=x.real.dtype, device=x.device)
        weight, scale = row["weight"], row["scale"]
        if (not all(math.isfinite(a) and a > 0 for a in (weight, scale))
                or not torch.isfinite(y).all()):
            raise ValueError("Need finite labels and positive weights and scales")
        if matrix:
            if (x.ndim < 2 or x.shape[-1] != x.shape[-2]
                    or not torch.allclose(x, x.mH, rtol=0., atol=1.e-12)):
                raise ValueError("Use Hermitian dynamical matrices")
            x = torch.linalg.eigvalsh(x)
            if y.shape != x.shape or (y.diff(dim=-1) < 0).any():
                raise ValueError("Supply a sorted target spectrum for each matrix")
            tolerance = 16*torch.finfo(x.dtype).eps*x.abs().amax(dim=-1, keepdim=True)
            if ((x.diff(dim=-1) <= tolerance) & (y.diff(dim=-1) != 0)).any():
                raise ValueError("Split target at unresolved mode degeneracy")
        if x.shape != y.shape:
            raise ValueError(f"Mismatched label shape for {key}")
        terms[key] = weight*((x-y)/scale).square().mean()
    return sum(terms.values()), terms


def property_gradients(predictions, labels):
    """Report CPU float64 gradients w.r.t. observations, before backpropagation."""
    import torch

    with torch.enable_grad():
        inputs = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True)
                  for k, v in predictions.items()}
        total, terms = property_loss(inputs, labels)
        grads = torch.autograd.grad(total, tuple(inputs.values()))
    return dict(total=total.item(), terms={
        k: dict(loss=terms[k].item(), gradient=g.tolist(), unit=UNITS[k],
                weight=labels[k]["weight"], scale=labels[k]["scale"])
        for k, g in zip(inputs, grads)
    })
