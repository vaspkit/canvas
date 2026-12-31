"""Resolve explicit model precision while retaining backend defaults."""


def resolve_dtype(value="auto", default="auto"):
    """Validate a floating-point request without importing a tensor runtime."""
    name = str(value).strip().lower()
    if name not in ("auto", "float32", "float64"):
        raise ValueError("tensor_dtype must be auto, float32 or float64")
    return default if name == "auto" else name


def configure_precision(model, request):
    """Select numerical kernels on a freshly constructed built-in potential."""
    from .mlip.ml import MLCalculatorPotential

    dtype = resolve_dtype(request)
    if isinstance(model, MLCalculatorPotential):
        backend = model._native
        if model.kind == "deepmd":
            wrapper = getattr(getattr(backend.dp, "deep_eval", None), "dp", None)
            wrapper = getattr(wrapper, "model", wrapper)
            if hasattr(wrapper, "state_dict"):
                types = {
                    str(x.dtype).split(".")[-1]
                    for x in wrapper.state_dict().values()
                    if hasattr(x, "is_floating_point") and x.is_floating_point()
                }
                if types:
                    model.dtype = next(iter(types)) if len(types) == 1 else "mixed"
            if dtype != "auto" and dtype != model.dtype:
                raise ValueError(
                    f"DeepMD checkpoint precision is {model.dtype}, requested "
                    f"{dtype}. Use tensor_dtype=auto or a compatible checkpoint."
                )
        elif dtype != "auto":
            import torch

            if model.device == "mps" and dtype == "float64":
                raise ValueError("MPS requires tensor_dtype=float32 or auto")
            backend.model.to(dtype=getattr(torch, dtype))
            model.dtype = dtype
        return model

    model.dtype = resolve_dtype(dtype, "float64")
    if model.dtype == "float32":
        model.config["tensor_dtype"] = model.dtype
        if hasattr(model, "checkpoint_fingerprint"):
            model.checkpoint_fingerprint += ":float32"
        if hasattr(model, "_table"):
            model._table = model._table.astype(model.dtype)
        if hasattr(model, "_embedding"):
            for spline in (model._embedding, model._density, model._pair):
                for name in ("values", "linear", "quadratic", "cubic"):
                    setattr(spline, name, getattr(spline, name).astype(model.dtype))
    return model


def match_checkpoint_dtype(model, state):
    """Avoid rounding double weights during the initial state copy."""
    import torch

    types = {
        state[name].dtype
        for name, _ in model.named_parameters()
        if name in state and state[name].is_floating_point()
    }
    model.checkpoint_dtype = (
        str(next(iter(types))).split(".")[-1]
        if len(types) == 1
        else "mixed" if types else "unknown"
    )
    if types == {torch.float64}:
        model.double()


def precision_info(model):
    """Separate checkpoint storage from selected arithmetic for each member."""
    from .capabilities import _members

    rows = []
    for item in _members(model):
        kind = getattr(item, "kind", type(item).__name__)
        dtype = getattr(item, "dtype", "unknown")
        if kind == "deepmd":
            source = dtype
        elif kind == "nep":
            source = "text"
        elif hasattr(item, "_native"):
            network = item._native.model
            if kind == "mattersim":
                network = network.model
            source = getattr(network, "checkpoint_dtype", "unknown")
        else:
            source = getattr(item, "checkpoint_dtype", "not_applicable")
        rows.append(dict(backend=kind, checkpoint=source, inference=str(dtype)))
    return rows


def precision_pair(model, cell):
    """Reuse the selected model and reload its counterpart from checked inputs."""
    from . import check_potential, get_potential
    from .capabilities import _members
    from .ensemble import EnsemblePotential
    from .mlip.ml import MLCalculatorPotential
    from .empirical.zbl import ZBLPotential

    def load(item, dtype):
        if isinstance(item, EnsemblePotential):
            return EnsemblePotential([load(m, dtype) for m in item.members])
        if isinstance(item, ZBLPotential):
            return ZBLPotential(load(item.base, dtype), item.inner, item.outer)
        if isinstance(item, MLCalculatorPotential):
            return get_potential(
                item.kind,
                model_path=item.model_path,
                device=item.device,
                dataset_type=item.dataset_type,
                tensor_dtype=dtype,
            )
        names = {
            "LennardJonesPotential": "lj",
            "EAMPotential": "eam",
            "SWPotential": "sw",
            "TersoffPotential": "tersoff",
            "MEAMPotential": "meam",
            "MACEPotential": "mace",
            "HyFFPotential": "hyff",
        }
        kind = names.get(type(item).__name__)
        if kind is None:
            raise ValueError("compare_precision requires a built-in potential")
        options = dict(item.config)
        for key in ("dtype", "tensor_dtype", "library_sha256"):
            options.pop(key, None)
        return get_potential(kind, tensor_dtype=dtype, **options)

    check_potential(model, cell)
    items = list(_members(model))
    if any(getattr(m, "kind", None) == "deepmd" for m in items):
        raise ValueError(
            "Frozen DeepMD precision cannot be switched. Disable compare_precision."
        )
    if any(getattr(m, "device", None) == "mps" for m in items):
        raise ValueError("FP64 comparison requires a device other than MPS")
    return {
        dtype: (
            model
            if all(getattr(m, "dtype", None) == dtype for m in items)
            else load(model, dtype)
        )
        for dtype in ("float32", "float64")
    }
