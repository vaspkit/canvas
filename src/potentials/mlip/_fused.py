"""CPU tensor products for frozen MACE inference and Cartesian Hessian products."""

from contextlib import contextmanager
from contextvars import ContextVar
import ctypes as ct
from functools import lru_cache
import hashlib
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import torch

from canvas.core import _native

_ACTIVE = ContextVar("mace_inference_plans", default=None)


@lru_cache(maxsize=4)
def _library(cc, cache):
    """Build a serial kernel without loading a second OpenMP runtime."""
    compiler = shutil.which(cc)
    if compiler is None or os.name != "posix":
        return None
    try:
        source = Path(__file__).with_name("_mace.c")
        flags = [
            "-O3",
            "-std=c11",
            "-fPIC",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-dynamiclib" if sys.platform == "darwin" else "-shared",
        ]
        identity = _native.compiler_identity(compiler)
        if sys.platform.startswith("linux") and (
            "icx" in compiler or "Intel" in identity[1]
        ):
            # An absolute icx path need not imply an activated oneAPI runtime.
            flags.append("-static-intel")
        key = hashlib.sha256(source.read_bytes() + repr((identity, flags)).encode())
        target = cache / f"canvas_mace_{key.hexdigest()[:24]}.so"
        if not target.exists():
            cache.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                path = Path(tmp) / target.name
                _native._run([compiler, *flags, str(source), "-o", str(path)])
                os.replace(path, target)
        lib = ct.CDLL(str(target))
        lib.canvas_product.argtypes = [ct.c_int64] * 5 + [ct.c_void_p] * 5
        lib.canvas_product.restype = None
        lib.canvas_product_second.argtypes = [ct.c_int64] * 5 + [ct.c_void_p] * 7
        lib.canvas_product_second.restype = None
        lib.canvas_message.argtypes = [ct.c_int64] * 8 + [ct.c_void_p] * 10
        lib.canvas_message.restype = ct.c_int
        return lib
    except (OSError, AttributeError, subprocess.SubprocessError) as error:
        logging.getLogger(__name__).info("Using Torch MACE contractions: %s", error)
        return None


@contextmanager
def _inference(model, cache, *, curvature=False):
    """Scope the native contractions to first or second derivatives only."""
    native = type(model).__module__ == __package__ + ".mace_core.modules.models"
    active = None
    if native and not model.training and (cache is not None or curvature):
        param = next(model.parameters())
        if param.device.type == "cpu" and param.dtype == torch.float64:
            base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
            root = os.environ.get("CANVAS_LJ_CACHE_DIR") or base / "canvas/native"
            lib = _library(os.environ.get("CC") or "cc", Path(root).expanduser())
            if lib is not None:
                # One Hessian graph may outlive the potential's next call.
                plans = {} if curvature else vars(cache).setdefault("_products", {})
                active = (lib, plans, curvature)
    token = _ACTIVE.set(active)
    try:
        # Keep the same TorchScript execution mode across energy and stress
        # calls. Switching grad mode changes spherical harmonic rounding.
        yield
    finally:
        _ACTIVE.reset(token)


class _Product(torch.autograd.Function):
    """Fuse the packed sum and its VJP. No weight gradient is requested."""

    @staticmethod
    def forward(ctx, x, rows, weights, outputs, lib):
        n, d, channels = x.shape
        y = x.new_zeros(n, outputs, channels)
        lib.canvas_product(
            n,
            d,
            channels,
            outputs,
            len(rows),
            rows.data_ptr(),
            weights.data_ptr(),
            x.data_ptr(),
            None,
            y.data_ptr(),
        )
        ctx.save_for_backward(x, rows, weights)
        ctx.lib = lib
        return y

    @staticmethod
    def backward(ctx, grad):
        x, rows, weights = ctx.saved_tensors
        grad = grad.resolve_neg().contiguous()
        dx = _ProductGradient.apply(x, rows, weights, grad, ctx.lib)
        return dx, None, None, None, None


class _ProductGradient(torch.autograd.Function):
    """VJP of a frozen contraction, with a differentiable upstream adjoint."""

    @staticmethod
    def forward(ctx, x, rows, weights, grad, lib):
        n, d, channels = x.shape
        ctx.lib = lib
        ctx.save_for_backward(x, rows, weights, grad)
        dx = torch.zeros_like(x)
        lib.canvas_product(
            n,
            d,
            channels,
            grad.size(1),
            len(rows),
            rows.data_ptr(),
            weights.data_ptr(),
            x.data_ptr(),
            grad.data_ptr(),
            dx.data_ptr(),
        )
        return dx

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, tangent):
        x, rows, weights, grad = ctx.saved_tensors
        tangent = tangent.resolve_neg().contiguous()
        dx, dg = torch.zeros_like(x), torch.zeros_like(grad)
        ctx.lib.canvas_product_second(
            *x.shape,
            grad.size(1),
            len(rows),
            rows.data_ptr(),
            weights.data_ptr(),
            x.data_ptr(),
            grad.data_ptr(),
            tangent.data_ptr(),
            dx.data_ptr(),
            dg.data_ptr(),
        )
        return dx, None, None, dg, None


def _pack(tensors, d):
    """Contract Clebsch-Gordan coefficients with frozen channel weights.

    U[o, i_1, ..., i_p, k] W[0, k, c] gives the coefficient for one ordered
    p-tuple. The scalar case omits o. Only identically zero U rows are
    omitted. The single element channel is selected by an all-ones input.
    """
    rows, coeffs = [], []
    outputs = tensors[0].numel() // (d * tensors[0].size(-1))
    if not 0 < outputs <= 7:
        return None
    for degree, (u, w) in enumerate(zip(tensors[:3], tensors[3:]), 1):
        shape = (d,) * degree + (w.size(1),)
        if u.shape != ((outputs,) + shape if outputs > 1 else shape):
            return None
        active = u.reshape(-1, w.size(1)).ne(0).any(dim=1)
        indices = active.reshape((outputs,) + (d,) * degree).nonzero()
        row = indices.new_full((len(indices), 4), -1)
        row[:, : degree + 1] = indices
        rows.append(row)
        coeffs.append(u.reshape(-1, w.size(1))[active] @ w[0])
    packed = torch.cat(coeffs)
    if packed.dtype != torch.float64 or not bool(torch.isfinite(packed).all()):
        return None
    return torch.cat(rows).contiguous(), packed.contiguous(), outputs


def _product(layer, x, y):
    active = _ACTIVE.get()
    if (
        active is None
        or layer.training
        or layer.correlation != 3
        or len(layer.weights) != 2
        or y.device != x.device
        or y.dtype != x.dtype
        or x.ndim != 3
        or x.device.type != "cpu"
        or x.dtype != torch.float64
        or y.shape != (len(x), 1)
        or y.requires_grad
        or not bool((y == 1).all())
    ):
        return None
    lib, plans, _ = active
    _, channels, d = x.shape
    tensors = (
        layer.U_matrix_1,
        layer.U_matrix_2,
        layer.U_matrix_3,
        layer.weights[1],
        layer.weights[0],
        layer.weights_max,
    )
    if (
        not 0 < d <= 16
        or not 0 < channels <= 512
        or any(
            t.is_inference()
            or t.ndim < 2
            or t.size(-1) == 0
            or t.dtype != x.dtype
            or t.device != x.device
            or t.requires_grad
            for t in tensors
        )
        or any(
            t.ndim != 3 or t.size(0) != 1 or t.size(2) != channels for t in tensors[3:]
        )
    ):
        return None
    prev = plans.get(layer)
    if (
        prev is None
        or prev[0] != (d, channels)
        or any(
            t is not ref or t._version != version
            for t, (ref, version) in zip(tensors, prev[1])
        )
    ):
        plan = _pack(tensors, d)
        plans[layer] = ((d, channels), [(t, t._version) for t in tensors], plan)
    else:
        plan = prev[2]
    if plan is None:
        return None
    out = _Product.apply(x.transpose(1, 2).resolve_neg().contiguous(), *plan, lib)
    return out.transpose(1, 2).flatten(1)


def _routes(tp):
    """Read a frozen e3nn channel-preserving map in its exact checkpoint basis.

    Probe the first equivalent channel with unit basis inputs. For a uvu path
    there is a single radial coefficient per channel and no channel mixing.
    This keeps the serialized Clebsch-Gordan phases and path normalization,
    even if the stored constants were originally trained in another dtype.
    """
    from e3nn import o3

    if (
        type(tp) is not o3.TensorProduct
        or tp.shared_weights
        or tp.internal_weights
        or not tp.instructions
        or len(tp.irreps_out) != len(tp.instructions)
    ):
        return None
    left, right, out = tp.irreps_in1, tp.irreps_in2, tp.irreps_out
    c = out[0].mul
    if (
        not 0 < c <= 512
        or any(m != c for m, _ in left)
        or any(m != 1 for m, _ in right)
        or out.dim > 8192
        or left.dim > 4 * c
        or right.dim > 16
        or tp.weight_numel != len(out) * c
    ):
        return None
    for k, rule in enumerate(tp.instructions):
        if (
            rule.connection_mode != "uvu"
            or not rule.has_weight
            or rule.i_out != k
            or out[k].mul != c
            or rule.path_shape != (c, 1)
        ):
            return None

    a, b = left.dim // c, right.dim
    basis = torch.zeros((a, left.dim), dtype=torch.float64, device="cpu")
    offset = 0
    for part in left.slices():
        dim = (part.stop - part.start) // c
        basis[offset : offset + dim, part.start : part.start + dim] = torch.eye(
            dim, dtype=basis.dtype, device="cpu"
        )
        offset += dim
    angular = torch.eye(b, dtype=basis.dtype, device="cpu").repeat(a, 1)
    with torch.no_grad():
        values = tp(
            basis.repeat_interleave(b, dim=0),
            angular,
            basis.new_ones(a * b, tp.weight_numel),
        ).view(a, b, out.dim)
    routes, scales = [], []
    for k, rule in enumerate(tp.instructions):
        u = left.slices()[rule.i_in1]
        v = right.slices()[rule.i_in2]
        z = out.slices()[k]
        da, dz = (u.stop - u.start) // c, (z.stop - z.start) // c
        i = u.start // c
        block = values[i : i + da, v, z.start : z.start + dz]
        for component, m, h in block.nonzero().tolist():
            routes.append(
                (u.start + component, da, v.start + m, k * c, z.start + h, dz)
            )
            scales.append(block[component, m, h].item())
    if not routes or not bool(torch.isfinite(values).all()):
        return None
    return (
        torch.tensor(routes, dtype=torch.int64, device="cpu"),
        basis.new_tensor(scales),
        c,
        out.dim,
    )


class _Message(torch.autograd.Function):
    """Fused sender gather, tensor product and receiver scatter with VJP."""

    @staticmethod
    def forward(ctx, x, y, w, ends, routes, scales, channels, outputs, lib):
        args = (
            len(x),
            len(y),
            channels,
            x.size(1),
            y.size(1),
            w.size(1),
            outputs,
            len(routes),
        )
        out = x.new_zeros(len(x), outputs)
        ctx.args, ctx.lib = args, lib
        ctx.save_for_backward(routes, scales, ends, x, y, w)
        status = lib.canvas_message(
            *args,
            routes.data_ptr(),
            scales.data_ptr(),
            ends.data_ptr(),
            x.data_ptr(),
            y.data_ptr(),
            w.data_ptr(),
            None,
            out.data_ptr(),
            None,
            None,
        )
        if status:
            raise IndexError("MACE edge endpoint outside the node array")
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        routes, scales, ends, x, y, w = ctx.saved_tensors
        grad = grad.resolve_neg().contiguous()
        dx, dy, dw = map(torch.zeros_like, (x, y, w))
        status = ctx.lib.canvas_message(
            *ctx.args,
            routes.data_ptr(),
            scales.data_ptr(),
            ends.data_ptr(),
            x.data_ptr(),
            y.data_ptr(),
            w.data_ptr(),
            grad.data_ptr(),
            dx.data_ptr(),
            dy.data_ptr(),
            dw.data_ptr(),
        )
        if status:
            raise IndexError("MACE edge endpoint outside the node array")
        return dx, dy, dw, None, None, None, None, None, None


def _message(tp, x, y, w, ends):
    active = _ACTIVE.get()
    if (
        active is None
        or active[2]  # A Hessian needs the full Torch edge derivative graph.
        or tp.training
        or tp._forward_hooks
        or tp._forward_pre_hooks
        or tp._backward_hooks
        or tp._backward_pre_hooks
        or not len(y)
        or ends.shape != (2, len(y))
        or ends.dtype != torch.int64
        or ends.device.type != "cpu"
        or len(y) != len(w)
        or any(
            t.device.type != "cpu" or t.dtype != torch.float64 or t.ndim != 2
            for t in (x, y, w)
        )
    ):
        return None
    lib, plans, _ = active
    buffers = tuple(tp.buffers())
    prev = plans.get(tp)
    if any(t.requires_grad or t.is_inference() for t in buffers):
        return None
    if (
        prev is None
        or len(buffers) != len(prev[0])
        or any(
            b is not ref or b._version != version
            for b, (ref, version) in zip(buffers, prev[0])
        )
    ):
        plan = _routes(tp)
        plans[tp] = ([(b, b._version) for b in buffers], plan)
    else:
        plan = prev[1]
    if (
        plan is None
        or x.size(1) != tp.irreps_in1.dim
        or y.size(1) != tp.irreps_in2.dim
        or w.size(1) != tp.weight_numel
    ):
        return None
    inputs = [t.resolve_neg().contiguous() for t in (x, y, w, ends)]
    return _Message.apply(*inputs, *plan, lib)
