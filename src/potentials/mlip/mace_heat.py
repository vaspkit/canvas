"""Hardy heat-current tensors for finite-depth MACE message passing.

The image-resolved energy moment follows Langer et al., arXiv:2303.14434.
The stress partition from a cell deformation alone does not fix this tensor.
"""

import torch

from .graph import atomic_graph
from .mace_loader import precision


def supports_heat(calculator):
    """Limit the construction to local site-energy heads in native lengths."""
    if len(getattr(calculator, "models", ())) != 1:
        return False
    model = calculator.models[0]
    return (
        getattr(model, "original_name", type(model).__name__)
        in ("MACE", "ScaleShiftMACE")
        and not hasattr(model, "field_feats")
        and getattr(model, "embedding_specs", None) is None
        and getattr(calculator, "length_units_to_A", None) == 1.0
    )


def _unfold(graph, depth):
    """Build the incoming dependency graph of all primary sites.

    A folded edge s -> d has vector r_d - r_s + shift @ cell. For receiver
    image h the sender therefore belongs to h - shift. Preserve self images
    and visit each distinct receiver only once, even on cyclic graphs.
    """
    xyz = graph["positions"]
    incoming = [[] for _ in range(len(xyz))]
    edges = graph["edge_index"].T.tolist()
    for (s, d), shift in zip(edges, graph["unit_shifts"].long().tolist()):
        incoming[d].append((s, *shift))
    nodes = [(j, 0, 0, 0) for j in range(len(xyz))]
    indices = {key: i for i, key in enumerate(nodes)}
    src, dst = [], []
    start = 0
    for _ in range(depth):
        end = len(nodes)
        for j in range(start, end):
            d, x, y, z = nodes[j]
            for s, a, b, c in incoming[d]:
                key = (s, x - a, y - b, z - c)
                if key not in indices:
                    indices[key] = len(nodes)
                    nodes.append(key)
                src.append(indices[key])
                dst.append(j)
        start = end
        if end == len(nodes):
            break
    images = graph["batch"].new_tensor(nodes)
    owner = images[:, 0]
    pos = xyz.detach()[owner] + images[:, 1:].to(xyz) @ graph["cell"]
    graph.update(
        positions=pos.requires_grad_(),
        node_attrs=graph["node_attrs"][owner],
        batch=torch.zeros_like(owner),
        ptr=owner.new_tensor([0, len(nodes)]),
        edge_index=owner.new_tensor([src, dst]),
        shifts=xyz.new_zeros((len(src), 3)),
        unit_shifts=xyz.new_zeros((len(src), 3)),
    )
    return owner


def _two_layer(model, graph, head, scale):
    """Contract periodic energy moments on the original graph in eV.

    This specialization uses two local interaction blocks and one site
    readout per layer. Only first-layer hidden features need an image
    index at the second hop. Keep edge vectors independent for the VJP.
    """
    sender, receiver = graph["edge_index"]
    xyz = graph["positions"].detach()
    n = len(xyz)
    vector = (xyz[receiver] - xyz[sender] + graph["shifts"]).requires_grad_()
    attrs = graph["node_attrs"]
    angles = model.spherical_harmonics(vector)
    distances = vector.norm(dim=1, keepdim=True)
    radial, cutoff = model.radial_embedding(
        distances, attrs, graph["edge_index"], model.atomic_numbers
    )
    # A sender on an edge with shift h represents the site R_s - h.
    # Primary sites must be the first N rows, including isolated atoms.
    keys = {(j, 0, 0, 0): j for j in range(n)}
    images = []
    for j, shift in zip(sender.tolist(), graph["unit_shifts"].long().tolist()):
        images.append(keys.setdefault((j, *shift), len(keys)))
    labels = sender.new_tensor(list(keys))
    owner = labels[:, 0]
    heads = sender.new_full((n,), head)
    atoms = torch.arange(n, device=sender.device)
    features = model.node_embedding(attrs)
    values = []
    layers = zip(
        model.interactions.children(),
        model.products.children(),
        model.readouts.children(),
    )
    for i, (interaction, product, readout) in enumerate(layers):
        edges = graph["edge_index"]
        if i == 1:
            edges = torch.stack([sender.new_tensor(images), receiver])
            attrs = attrs[owner]
            expanded = features[owner]
            features = expanded
        features, skip = interaction(
            attrs, features, angles, radial, edges, cutoff, None, (0, 0), i == 0
        )
        features = product(features, skip, attrs)
        values.append(readout(features[:n], heads)[atoms, heads].reshape(n))

    attrs = graph["node_attrs"]
    if hasattr(model, "pair_repulsion"):
        pair = model.pair_repulsion_fn(
            distances, attrs, graph["edge_index"], model.atomic_numbers
        )
        values.insert(0, pair)
    energy = model.atomic_energies_fn(attrs)[atoms, heads]
    local = torch.stack(values).sum(0)
    energy = (energy.double() + model.scale_shift(local, heads).double()) * scale

    # For r = R_d - R_s + h, the sender derivative is -dU/dr.
    # The direct term is -r (x) dU/dr. Hidden paths carry the extra
    # displacement from the first receiver image to the final energy site.
    grad, adjoint = torch.autograd.grad(
        energy.sum(), (vector, expanded), retain_graph=True
    )
    tensor = vector.new_zeros((n, 3, 3))
    tensor.index_add_(0, sender, -vector.detach()[:, :, None] * grad[:, None])
    arms = xyz[owner] - xyz.mean(0) - labels[:, 1:].to(xyz) @ graph["cell"]
    for axis in range(3):
        weighted = torch.autograd.grad(
            energy, expanded, arms[:n, axis].to(energy), retain_graph=True
        )[0]
        # Subtract the image origin before propagating the hidden adjoint.
        delta = weighted - adjoint * arms[:, axis, None].to(adjoint)
        moment = torch.autograd.grad(expanded, vector, delta, retain_graph=axis < 2)[0]
        tensor[:, axis].index_add_(0, receiver, moment)
        tensor[:, axis].index_add_(0, sender, -moment)
    return energy, tensor


def atomic_energy_virial(potential, structure):
    """Return U[N] and W[N,3,3] in eV in the original atom order.

    W[j,a,b] = sum_{i,k owned by j} (R[i,a]-R[k,a]) dU[i]/dR[k,b],
    where i runs over primary sites and k over all images of j. Thus
    sum_j W_j = -V sigma and the interaction current is sum_j W_j @ v_j.
    Use four vector-Jacobian products with detached moment arms. Neither
    symmetrizing W_j nor wrapping an arm by the minimum image is valid.
    """
    calc = potential._calculator
    if not supports_heat(calc):
        raise ValueError("Heat current requires local site energies in angstrom")
    model = calc.models[0]
    n = structure.num_atoms
    head = calc.available_heads.index(calc.head)
    with precision(getattr(torch, potential.dtype)), torch.enable_grad():
        graph = atomic_graph([structure], model, head)
        depth = len(list(model.interactions.children()))
        if not depth:
            raise ValueError("Cannot determine message-passing depth")
        # Preserve the general image construction for other architectures.
        if (
            depth == 2
            and len(list(model.readouts.children())) == 2
            and hasattr(model, "scale_shift")
            and not hasattr(model, "joint_embedding")
            and graph["edge_index"].shape[1]
        ):
            energy, virial = _two_layer(model, graph, head, calc.energy_units_to_eV)
            return _checked(energy, virial)
        owner = _unfold(graph, depth)
        pos = graph["positions"]
        out = model(graph, training=False, compute_force=False, compute_stress=False)
        energy = out["node_energy"][:n].reshape(n) * calc.energy_units_to_eV
        arms = pos.detach() - pos.detach()[:n].mean(0)
        gradient = torch.autograd.grad(energy.sum(), pos, retain_graph=True)[0]
        moment = torch.stack(
            [
                torch.autograd.grad(
                    energy, pos, arms[:n, a].to(energy), retain_graph=a < 2
                )[0]
                for a in range(3)
            ],
            dim=1,
        )
        virial = pos.new_zeros((n, 3, 3))
        virial.index_add_(0, owner, moment - arms[:, :, None] * gradient[:, None])
        return _checked(energy, virial)


def _checked(energy, virial):
    if not (torch.isfinite(energy).all() and torch.isfinite(virial).all()):
        raise ValueError("Non-finite MACE site energies or heat tensors")
    return energy.detach().cpu().numpy(), virial.detach().cpu().numpy()
