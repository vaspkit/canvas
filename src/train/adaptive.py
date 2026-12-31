"""Opt-in gradient balancing and validation-based selection for single-head MACE."""

import math
import random

import torch


def _balanced_step(losses, norms, weights, initial, alpha, rate):
    """Perform one projected GradNorm step using detached L1 targets.

    Inputs have shape (T,), one scalar per nonzero task. For G_i = w_i ||g_i||
    and relative training rate r_i, the target is mean(G) r_i**alpha.
    The target is constant while differentiating sum |G_i - target_i|.
    Keep positive multipliers summing to T. Terms starting at a minimum
    use the first positive loss as their baseline.
    """
    target = initial.clone()
    fresh = (initial == 0) & (losses > 0)
    target[fresh] = losses[fresh]
    active = (target > 0) & (norms > 0) & (losses > 0)
    if active.sum() < 2:
        return weights, target
    relative = losses[active] / target[active]
    lengths = weights[active] * norms[active]
    goal = lengths.mean() * (relative / relative.mean()).pow(alpha)
    updated = weights.clone()
    step = rate * norms[active] * torch.sign(lengths - goal)
    updated[active] = (weights[active] - step).clamp_min(torch.finfo(weights.dtype).eps)
    updated[active] *= weights[active].sum() / updated[active].sum()
    if not torch.isfinite(updated).all() or torch.any(updated <= 0):
        raise ValueError("Nonfinite GradNorm update")
    return updated, target


def _project(gradients, orders):
    """PCGrad on dense task gradients (T, P), P trainable scalar parameters.

    Each task walks a separate permutation of *original* gradients. For a
    conflict g_i · g_j < 0, subtract its component along g_j. Sum projected
    gradients to preserve the original objective scale when no tasks conflict.
    """
    projected = gradients.clone()
    squared = gradients.square().sum(1)
    for i, order in enumerate(orders):
        for j in order:
            if i != j and squared[j] > 0:
                dot = projected[i] @ gradients[j]
                projected[i] -= dot.clamp_max(0) / squared[j] * gradients[j]
    return projected.sum(0)


def _teacher_labels(model, head, frames, stress):
    """Freeze the initial E (eV), Cartesian F (eV/Å) and stress (eV/Å³).

    Compute in chunks of one to avoid keeping another model in memory.
    Position gradients must remain enabled for forces and stress.
    """
    from canvas.potentials.mlip.graph import atomic_graph

    model.eval()
    records = []
    for cell, *_ in frames:
        out = model(
            atomic_graph([cell], model, head),
            training=False,
            compute_force=True,
            compute_stress=stress,
        )
        records.append(
            (
                cell,
                out["energy"].item(),
                out["forces"].detach().cpu().numpy(),
                out["stress"][0].detach().cpu().numpy() if stress else None,
            )
        )
    return records


def _pareto(history):
    """Return validation epochs not strictly dominated in E/F/S and property loss."""
    fields = ("validation", "property")
    return [
        row["epoch"]
        for row in history
        if not any(
            all(other[k] <= row[k] for k in fields)
            and any(other[k] < row[k] for k in fields)
            for other in history
        )
    ]


class AdaptiveFit:
    """Keep the balancing, retention and checkpoint decisions synchronized."""

    def __init__(self, model, head, params, frames, valid):
        self.options = opt = params["adaptive_training"]
        self.seed = params["random_seed"]
        self.monitor = opt.get("monitor", "validation")
        self.state = dict(steps=[], history=[], weights=None, initial=None)
        self.frozen = []
        for prefix in opt.get("freeze", []):
            matches = [
                v
                for k, v in model.named_parameters()
                if k == prefix or k.startswith(prefix + ".")
            ]
            if not matches:
                raise ValueError(f"Unknown parameter prefix to freeze: {prefix}")
            for tensor in matches:
                if tensor.requires_grad:
                    tensor.requires_grad_(False)
                    self.frozen.append(tensor)
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        if not self.parameters:
            raise ValueError("No trainable parameters after freezing")
        self.origin = []
        if opt.get("anchor_weight"):
            self.origin = [p.detach().clone() for p in self.parameters]
        self.sampling = None
        indices = opt.get("replay_frames", [])
        if "history_size" in opt:
            n = opt["history_size"]
            if n >= len(frames):
                raise ValueError("history_size must leave new training frames")
            ratio = opt.get("replay_ratio", "auto")
            if ratio == "auto":
                # Square-root allocation softens the impact of an imbalanced
                # archive. The ratio budgets extra frames per full batch.
                ratio = math.sqrt(n) / (math.sqrt(n) + math.sqrt(len(frames) - n))
            count = min(n, math.ceil(ratio * params["batch_size"]))
            self.sampling = dict(ratio=ratio, count=count)
            self.order = random.Random(self.seed).sample(range(n), n)
            self.archive = frames
            indices = range(n)
        if any(i >= len(frames) for i in indices):
            raise ValueError("Replay frame index outside the training set")
        self.replay = [] if self.sampling else [frames[i] for i in indices]
        self.teacher = []
        if opt.get("distill_weight"):
            self.teacher = _teacher_labels(
                model, head, (frames[i] for i in indices), params["compute_stress"]
            )
        self.evaluate = None
        if opt.get("validation_targets"):
            from .dataset import geometry_key

            keys = {geometry_key(row[0]) for row in frames}
            if any(geometry_key(row[0]) in keys for row in valid):
                raise ValueError("Overlapping training and property validation frames")

    def add_retention(self, loss):
        """Return penalties separately, outside the adaptive weighting scheme."""
        extra = {}
        if self.origin:
            total = sum(
                (p - initial).square().sum()
                for p, initial in zip(self.parameters, self.origin)
            )
            count = sum(p.numel() for p in self.parameters)
            extra["anchor"] = self.options["anchor_weight"] * total / count
        replay, teacher = self.replay, self.teacher
        if self.sampling:
            # Cycle through one seeded permutation, covering the entire
            # archive before any repeat. The saved update count is the cursor.
            count = self.sampling["count"]
            start = len(self.state["steps"]) * count
            self.selected = [
                self.order[i % len(self.order)] for i in range(start, start + count)
            ]
            replay = [self.archive[i] for i in self.selected]
            if self.teacher:
                teacher = [self.teacher[i] for i in self.selected]
        if self.options.get("replay_weight"):
            extra["replay"] = self.options["replay_weight"] * loss(*replay)
        if teacher:
            extra["distill"] = self.options["distill_weight"] * loss(*teacher)
        return extra

    def backward(self, terms, penalties):
        """Deposit the gradient in .grad before the usual clipping and optimizer."""
        names = list(terms)
        values = torch.stack(list(terms.values())).detach()
        if not torch.isfinite(values).all() or (values < 0).any():
            raise ValueError("Invalid adaptive training losses")
        rows = []
        params = self.parameters
        received = set()
        for i, value in enumerate(terms.values()):
            parts = torch.autograd.grad(
                value, params, retain_graph=i + 1 < len(names), allow_unused=True
            )
            received.update(j for j, part in enumerate(parts) if part is not None)
            rows.append(
                torch.cat(
                    [
                        (p.new_zeros(p.numel()) if g is None else g.reshape(-1))
                        for p, g in zip(params, parts)
                    ]
                )
            )
        gradients = torch.stack(rows)
        del rows
        norms = gradients.norm(dim=1)
        if not torch.isfinite(norms).all():
            raise ValueError("Nonfinite task gradient norms")
        if self.state["weights"] is None:
            self.state.update(weights=torch.ones_like(values), initial=values)
        weights = self.state["weights"].to(values)
        matrix = gradients @ gradients.T
        conflicts = [
            [names[i], names[j]]
            for i, j in torch.triu(matrix < 0, diagonal=1).nonzero().tolist()
        ]
        combined = gradients * weights[:, None]
        index = len(self.state["steps"])
        if self.options.get("pcgrad"):
            rng = torch.Generator().manual_seed(self.seed + index)
            order = [torch.randperm(len(names), generator=rng).tolist() for _ in names]
            total = _project(combined, order)
        else:
            total = combined.sum(0)
        for i, (param, part) in enumerate(
            zip(params, total.split([p.numel() for p in params]))
        ):
            if i in received:
                param.grad = part.reshape_as(param)
        if penalties:
            sum(penalties.values()).backward()
        if self.options.get("balance") == "gradnorm":
            self.state["weights"], self.state["initial"] = _balanced_step(
                values,
                norms,
                weights,
                self.state["initial"].to(values),
                self.options.get("alpha", 1.5),
                self.options.get("rate", 0.001),
            )
        self.state["steps"].append(
            dict(
                losses=dict(zip(names, values.tolist())),
                weights=dict(zip(names, weights.tolist())),
                norms=dict(zip(names, norms.tolist())),
                conflicts=conflicts,
                **({"replay_indices": self.selected} if self.sampling else {}),
                retention={name: term.item() for name, term in penalties.items()},
            )
        )
        return (weights @ values).item() + sum(v.item() for v in penalties.values())

    def record(self, epoch, validation):
        """Monitor an unmodified validation metric, never the adaptive training loss."""
        row = dict(epoch=epoch, step=len(self.state["steps"]), validation=validation)
        if self.evaluate:
            row["property"] = self.evaluate().item()
        score = row[self.monitor]
        if not all(math.isfinite(v) for v in row.values()):
            raise ValueError("Nonfinite adaptive validation loss")
        self.state["history"].append(row)
        return score

    def report(self, best_epoch):
        """Return reversible diagnostics without serializing full parameter tensors."""
        for tensor in self.frozen:
            tensor.requires_grad_(True)
        history = self.state["history"]
        return dict(
            settings=self.options,
            **({"replay_sampling": self.sampling} if self.sampling else {}),
            monitor=self.monitor,
            best_epoch=best_epoch,
            history=history,
            steps=self.state["steps"],
            pareto_epochs=_pareto(history) if self.evaluate else None,
            next_weights=self.state["weights"].tolist(),
        )
