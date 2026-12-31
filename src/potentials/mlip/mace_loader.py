"""Load trusted MACE energy checkpoints without importing training packages."""

import io
import pickle
import sys
from contextlib import contextmanager
from threading import RLock
from zipfile import ZipFile, is_zipfile

import torch

_lock = RLock()


class Unpickler(pickle._Unpickler):
    """Resolve legacy Python class names locally without global module aliases."""

    # Adapt the old e3nn serialization at BUILD time. The serialized
    # TorchScript kernels retain the checkpoint's original tensor products.
    dispatch = pickle._Unpickler.dispatch.copy()

    def load_build(self):
        state = self.stack[-1]
        if isinstance(state, dict) and isinstance(state.get("__codegen__"), dict):
            import e3nn

            if getattr(self, "_field_checkpoint", False):
                # Embedded e3nn kernels can carry CUDA device tags even
                # when the outer checkpoint was explicitly mapped to CPU.
                kernels = state["__codegen__"]
                if kernels and all(isinstance(v, bytes) for v in kernels.values()):
                    self.stack[-1] = dict(state, __codegen__={})
                    super().load_build()
                    layer = self.stack[-1]
                    for key, raw in kernels.items():
                        code = torch.jit.load(io.BytesIO(raw), map_location="cpu")
                        setattr(layer, key, code)
                    layer.__codegen__ = list(kernels)
                    return
            if e3nn.__version__.startswith("0.5."):
                kernels = state["__codegen__"]
                self.stack[-1] = dict(
                    state,
                    __codegen__={
                        key: (
                            ("torchscript", value)
                            if isinstance(value, bytes)
                            else value
                        )
                        for key, value in kernels.items()
                    },
                )
        super().load_build()

    dispatch[pickle.BUILD[0]] = load_build

    def find_class(self, module, name):
        if module == "mace.modules.extensions" and name == "MACEField":
            self._field_checkpoint = True
        if module.startswith(("mace.modules.", "mace.tools.")):
            module = "canvas.potentials.mlip.mace_core." + module[5:]
        return super().find_class(module, name)


load = pickle.load


def load_model(path):
    """Load TorchScript or trusted full-object pickle on CPU."""
    if is_zipfile(path):
        with ZipFile(path) as archive:
            if any(key.endswith("/constants.pkl") for key in archive.namelist()):
                return torch.jit.load(str(path), map_location="cpu")
    model = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
        pickle_module=sys.modules[__name__],
    )
    import e3nn
    from e3nn import nn, o3

    if not e3nn.__version__.startswith("0.5."):
        return model

    for layer in model.modules():
        if isinstance(layer, o3.TensorProduct) and not hasattr(
            layer, "_did_compile_right"
        ):
            # Legacy checkpoints use a throwing stub for an unused right kernel.
            right = getattr(layer, "_compiled_main_right", None)
            layer._did_compile_right = (
                right is not None and "RaiseException" not in getattr(right, "code", "")
            )
        if isinstance(layer, nn.Activation) and not hasattr(layer, "paths"):
            layer.paths = [
                (mul, (ir.l, ir.p), act)
                for (mul, ir), act in zip(layer.irreps_in, layer.acts)
            ]
        if isinstance(layer, o3.SphericalHarmonics) and not hasattr(layer, "sph_func"):
            from e3nn.o3._spherical_harmonics import _spherical_harmonics

            layer.sph_func = _spherical_harmonics
    return model


@contextmanager
def precision(dtype):
    """Restore the caller's dtype even when e3nn initialization fails."""
    with _lock:
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dtype)
            yield
        finally:
            torch.set_default_dtype(previous)
