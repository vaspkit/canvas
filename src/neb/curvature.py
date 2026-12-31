"""Directional derivatives for a projected stationary-point Hessian."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from canvas.io.checkpoint import atomic_dump_json, load_checkpoint
from canvas.io.checkpoint import validate_checkpoint_identity


def columns(engine, q, basis, step):
    """Compute B.T H B in eV/Å². Cache only completed columns."""
    from canvas.potentials.derivatives import compute_hvp_batch, select_method

    cfg = getattr(engine, "params", {})
    reason = "SSNEB requires generalized cell derivatives" if engine.cell else ""
    method = select_method(engine.potential, cfg, unsupported=reason)
    engine.hessian_method = method
    width = getattr(engine, "_batch_size", 1)
    workers = cfg.get("vibration_workers", 1)
    image_workers = getattr(engine, "_resources", {}).get("num_workers", 1)
    target = None
    n = basis.shape[1]
    matrix = np.empty((n, n))
    start = 0
    if cfg.get("cache_hessian"):
        digest = sha256(engine._run_identity.encode())
        if method == "autodiff":
            digest.update(b"autodiff")
        for array in (q, basis, [step]):
            digest.update(str(np.shape(array)).encode())
            digest.update(np.ascontiguousarray(array, dtype="<f8").tobytes())
        identity = digest.hexdigest()
        folder = Path(str(engine.checkpoint_file)+".hessians")
        folder.mkdir(parents=True, exist_ok=True)
        target = folder/(identity+".json")
        if engine.resume_calc and target.is_file():
            saved = load_checkpoint(target)
            validate_checkpoint_identity(saved, identity)
            block = np.asarray(saved["columns"], float)
            if (block.ndim != 2 or block.shape[0] != n or block.shape[1] > n
                    or not np.isfinite(block).all()):
                raise ValueError("Malformed Hessian cache")
            start = block.shape[1]
            matrix[:, :start] = block
    if start == n:
        return matrix

    def probes():
        for direction in basis.T[start:]:
            delta = step*direction.reshape(q.shape)
            for displaced in (q+delta, q-delta):
                if engine.cell:
                    yield engine.cell.image(engine.initial_structure, displaced)
                else:
                    image = engine.initial_structure.copy()
                    image.cartesian_coords = displaced
                    yield image

    def image_columns(evaluate):
        from itertools import tee

        from canvas.relax.gradients import _normalize_stress_tensor

        # Reuse the band evaluator for the +/- probes. At most one bounded
        # submission window of cells is retained for the force transformation.
        cells, inputs = tee(probes())
        for result, image in zip(evaluate(inputs), cells):
            force = result.forces if hasattr(result, "forces") else result[1]
            if engine.cell:
                stress = result.stress if hasattr(result, "stress") else result[2]
                force = engine.cell.force(
                    image, force, _normalize_stress_tensor(stress)
                )
            yield force

    def consume(stream):
        for j in range(start, n):
            pair = np.asarray([next(stream), next(stream)])
            if pair.shape != (2, *q.shape) or not np.isfinite(pair).all():
                raise ValueError("Invalid displaced force or stress")
            matrix[:, j] = -basis.T @ (pair[0]-pair[1]).ravel() / (2*step)
            save(j)

    def save(j):
        if target and ((j+1) % 8 == 0 or j == n-1 or j == 0):
            atomic_dump_json(dict(calculation_identity=identity,
                                  columns=matrix[:, :j+1].tolist()), target)
    if method == "autodiff":
        image = engine.initial_structure.copy()
        image.cartesian_coords = q
        for j in range(start, n, width):
            products = compute_hvp_batch(
                engine.potential, image, basis[:, j:j + width].T
            )
            for k, product in enumerate(products, start=j):
                matrix[:, k] = basis.T @ product
                save(k)
    elif image_workers > 1 or (width > 1 and workers == 1):
        if getattr(engine, "_image_map", None) is None:
            from canvas.core.execution import property_evaluator

            resources = dict(getattr(engine, "_resources", {}), inference_batch=width)
            with property_evaluator(
                engine.potential, resources, compute_stress=bool(engine.cell)
            ) as evaluate:
                consume(image_columns(evaluate))
        else:
            consume(image_columns(engine._image_map))
    elif workers > 1:
        from canvas.core.execution import force_evaluator

        with force_evaluator(engine.potential, dict(num_workers=workers,
                                                   inference_batch=width)) as evaluate:
            consume(iter(evaluate(probes())))
    elif engine.cell:
        from .validation import _force

        consume((_force(engine, coords) for b in basis.T[start:]
                 for coords in (q+step*b.reshape(q.shape), q-step*b.reshape(q.shape))))
    else:
        consume((engine._evaluate_structure(image)[1] for image in probes()))
    return matrix
