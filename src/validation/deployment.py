"""Inspect, export and independently reload trusted CANVAS MACE checkpoints."""

import hashlib
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import numpy as np
from canvas.io.config_paths import check_output_path
from canvas.io.json_files import atomic_write, digest_file, read_json
from canvas.potentials import check_potential
from canvas.potentials.mlip.mace import MACEPotential
from canvas.potentials.mlip.mace_field import MACEFieldPotential


def _manifest(model, cell):
    import torch

    if not isinstance(model, (MACEPotential, MACEFieldPotential)):
        raise ValueError("Model actions require a trusted MACE or MACE-Field file")
    card = check_potential(model, cell, forces=True, stress=any(cell.pbc))
    calc = model._calculator
    if any(
        getattr(calc, k, 1.0) != 1.0
        for k in ("energy_units_to_eV", "length_units_to_A")
    ):
        raise ValueError("Model exports require native eV and Å units")
    net = calc.models[0]
    state = {}
    for key, value in net.state_dict().items():
        data = value.detach().cpu().numpy()
        state[key] = [
            str(data.dtype),
            list(data.shape),
            hashlib.sha256(data.tobytes()).hexdigest(),
        ]
    from canvas.io.checkpoint import calculation_identity

    return dict(
        structure_sha256=calculation_identity([cell], None, {}, "model_probe"),
        model=card,
        state=state,
        atomic_numbers=list(calc.z_table.zs),
        heads=list(calc.available_heads),
        scripted=isinstance(net, torch.jit.ScriptModule),
        process=os.getpid(),
        python=platform.python_version(),
        torch=torch.__version__,
        e3nn=version("e3nn"),
        threads=torch.get_num_threads(),
        host_id=hashlib.sha256(platform.node().encode()).hexdigest(),
        hardware=[platform.system(), platform.machine(), platform.processor()],
        origin=str(Path(__file__).resolve()),
    )


def _evaluate(model, cell):
    e, f, s = model.compute(cell)
    values = dict(energy_ev=e, forces_ev_a=f)
    if any(cell.pbc):
        values["stress_ev_a3"] = s
    if isinstance(model, MACEFieldPotential):
        values.update(model.electric_response(cell))
    return {key: np.asarray(value, float) for key, value in values.items()}


def _errors(reference, candidate, atol, rtol):
    """Compare every component, using absolute error near zero."""
    if set(reference) != set(candidate):
        raise ValueError("Model outputs differ in fields")
    differences = {}
    for name, ref in reference.items():
        value = candidate[name]
        if ref.shape != value.shape or not np.isfinite([ref, value]).all():
            raise ValueError(f"Invalid model output: {name}")
        delta = abs(value - ref)
        index = tuple(map(int, np.unravel_index(delta.argmax(), delta.shape)))
        mask = abs(ref) > atol
        relative = (delta[mask] / abs(ref[mask])).max() if mask.any() else None
        differences[name] = dict(
            shape=list(ref.shape),
            max_abs=float(delta.max()),
            max_relative=relative,
            worst_index=list(index),
            reference=float(ref[index]),
            candidate=float(value[index]),
            within_tolerance=bool(np.all(delta <= atol + rtol * abs(ref))),
        )
    return differences


def _reload(directory):
    """Worker entry. Only the parent chooses the package and callable."""
    from canvas.core.structure import Structure

    folder = Path(directory)
    req = read_json(folder / "probe.json")
    opts = req["options"]
    cls = MACEFieldPotential if "electric_field" in opts else MACEPotential
    model = cls(req["path"], **opts)
    cell = Structure(
        np.array(req["lattice"]), req["elements"], np.array(req["frac"]), pbc=req["pbc"]
    )
    atomic_write(folder / "worker.json", _manifest(model, cell))
    np.savez(folder / "worker.npz", **_evaluate(model, cell))


def _verify(path, model, cell, original, p, folder):
    opts = dict(
        device=model.device, dtype=model.dtype, dataset_type=model._calculator.head
    )
    if isinstance(model, MACEFieldPotential):
        opts["electric_field"] = list(model.electric_field)
    request = dict(
        path=str(path.resolve()),
        options=opts,
        elements=list(cell.elements),
        lattice=cell.lattice.tolist(),
        frac=cell.frac_coords.tolist(),
        pbc=list(map(bool, cell.pbc)),
    )
    atomic_write(folder / "probe.json", request)
    reference = _evaluate(model, cell)
    np.savez(folder / "reference.npz", **reference)
    # -I excludes the launch directory, PYTHONPATH and user site-packages.
    # Keep the parent's exact import root for both source and wheel runs.
    import canvas

    root = str(Path(canvas.__file__).absolute().parents[1])
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from canvas.validation.deployment import _reload; _reload(sys.argv[2])"
    )
    with (folder / "reload.log").open("w") as log:
        subprocess.run(
            [sys.executable, "-I", "-B", "-c", code, root, str(folder.resolve())],
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    worker = read_json(folder / "worker.json")
    identity = {
        key: original[key] == worker[key]
        for key in ("state", "atomic_numbers", "heads", "torch", "e3nn", "origin")
    }
    identity["scripted"] = worker["scripted"]
    for key in ("head", "cutoff_a", "precision", "units", "device"):
        identity[key] = original["model"][key] == worker["model"][key]
    with np.load(folder / "worker.npz", allow_pickle=False) as candidate:
        errors = _errors(reference, candidate, p["model_atol"], p["model_rtol"])
    passed = all(identity.values()) and all(
        row["within_tolerance"] for row in errors.values()
    )
    return dict(
        status="passed" if passed else "failed",
        checks=identity,
        errors=errors,
        worker_pid=worker["process"],
        atol=p["model_atol"],
        rtol=p["model_rtol"],
        sha256=worker["model"]["files"]["model"]["sha256"],
    )


def _benchmark(model, cell, repeats):
    """First forward of the loaded model, followed by separately timed repeats."""
    import torch
    from canvas.potentials.mlip.graph import atomic_graph

    def sync():
        if model.device.startswith("cuda"):
            torch.cuda.synchronize(model.device)
        elif model.device.startswith("mps"):
            torch.mps.synchronize()

    samples = []
    for _ in range(repeats + 1):
        sync()
        start = perf_counter()
        e, f, s = model.compute(cell)
        sync()
        samples.append(perf_counter() - start)
        if not all(np.isfinite(x).all() for x in (e, f, s) if x is not None):
            raise ValueError("Non-finite benchmark result")
    calc = model._calculator
    graph = atomic_graph([cell], calc.models[0], calc.available_heads.index(calc.head))
    rss = None
    if sys.platform in ("linux", "darwin"):
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss *= 1024 if sys.platform == "linux" else 1
    return dict(
        first_forward_s=samples[0],
        warm_s=samples[1:],
        frames_per_s=repeats / sum(samples[1:]),
        atoms=len(cell),
        directed_edges=graph["edge_index"].shape[1],
        process_peak_rss_bytes=rss,
        forwards=len(samples),
        task="energy_forces_stress" if any(cell.pbc) else "energy_forces",
    )


def model_action(cell, model, p, comparisons):
    """Publish a new, immutable deployment only after independent verification."""
    from canvas.validation.domain import assess_domain

    folder = Path(p["output_dir"])
    action = p["model_action"]
    inputs = [
        model.model_path,
        p["domain_reference"],
        p["domain_holdout"],
        p["reference_file"],
        *comparisons,
    ]
    check_output_path(folder / f"model_{action}.json", inputs)
    report = dict(action=action, manifest=_manifest(model, cell), status="measured")
    labels_hash = digest_file(p["reference_file"]) if p["reference_file"] else None
    report["scope"] = _scope(model, p, cell)
    if p["domain_reference"]:
        report["domain"] = assess_domain(cell, p)
    archive = folder / "model.pt"
    if action in ("export", "verify"):
        if action == "verify" and not archive.is_file():
            raise FileNotFoundError(archive)
        if action == "export" and archive.exists():
            raise FileExistsError(f"Choose a new output_dir. Existing {archive}")
        run = folder / f"{action}-{uuid4().hex}"
        run.mkdir()
        atomic_write(run / "source.json", report["manifest"])
        with TemporaryDirectory(dir=folder) as temporary:
            target = archive
            if action == "export":
                import torch
                from canvas.potentials.mlip.mace_loader import precision
                from e3nn.util.jit import compile as compile_model

                target = Path(temporary) / "candidate.pt"
                # e3nn compilation rewrites submodules. Never mutate the live model.
                net = model._calculator.models[0]
                with precision(getattr(torch, model.dtype)):
                    if not isinstance(net, torch.jit.ScriptModule):
                        net = compile_model(net, in_place=False)
                    torch.jit.save(net, str(target))
            result = _verify(target, model, cell, report["manifest"], p, run)
            report.update(result, evidence=run.name, archive=archive.name)
            atomic_write(run / "checks.json", report)
            if result["status"] != "passed" or digest_file(target) != result["sha256"]:
                raise ValueError(f"Deployment verification failed. See {run}")
            if action == "export":
                os.link(target, archive)
                probe = read_json(run / "probe.json")
                probe["path"] = str(archive.resolve())
                atomic_write(run / "probe.json", probe)
    elif action == "benchmark":
        report["benchmark"] = _benchmark(model, cell, p["model_repeats"])
    elif action == "compare":
        ref = _evaluate(model, cell)
        report["models"] = []
        for i, path in enumerate(comparisons):
            kind = "mace_field" if isinstance(model, MACEFieldPotential) else "mace"
            if p["compare_types"][i] != kind:
                raise ValueError("Compare like physical targets and field conventions")
            head = (
                p["compare_heads"][i] if p["compare_heads"] else model._calculator.head
            )
            opts = dict(device=model.device, dtype=model.dtype, dataset_type=head)
            if kind == "mace_field":
                opts["electric_field"] = model.electric_field
            other = type(model)(path, **opts)
            diff = _errors(
                ref, _evaluate(other, cell), p["model_atol"], p["model_rtol"]
            )
            report["models"].append(dict(manifest=_manifest(other, cell), errors=diff))
    if (p["reference_file"] and p["check_accuracy"]
            and action not in ("recommend", "report")):
        from .accuracy import evaluate

        labels = folder / f"labels-{uuid4().hex}"
        labels.mkdir()
        report["label_errors"] = evaluate(model, p, labels)
        report["label_evidence"] = labels.name
    if action in ("register", "benchmark", "report", "recommend"):
        from .registry import markdown, register, summarize

        if labels_hash and (
            labels_hash != report["scope"]["reference_sha256"]
            or digest_file(p["reference_file"]) != labels_hash
        ):
            raise ValueError("Reference labels changed during model evaluation")
        if action in ("register", "benchmark"):
            register(folder, report)
        else:
            summary = folder / f"model_{action}.md"
            check_output_path(summary, inputs)
            summarize(folder, report, p["model_limits"])
            summary.write_text(markdown(report), encoding="utf-8")
    atomic_write(folder / f"model_{action}.json", report)
    return report


def _scope(model, p, cell):
    """Compare requested conditions with documented label ranges, not a fit."""
    from .accuracy import _samples

    request = dict(p["model_conditions"])
    if isinstance(model, MACEFieldPotential):
        request["field_norm_v_a"] = float(np.linalg.norm(model.electric_field))
    widths = p.get("model_condition_widths", {})
    joint_rows = []
    if widths:
        from canvas.active_learning.reliability import joint_domain
        from canvas.md.neighborlist import neighbor_list

        def features(structure):
            values = {}
            if "density_g_cm3" in widths and all(structure.pbc):
                # N atomic masses in u, row lattice in Angstrom. Exclude
                # arbitrary vacuum volumes of slabs, wires and molecules.
                mass = float(np.sum(structure.masses))
                volume = float(abs(np.linalg.det(structure.lattice)))
                values["density_g_cm3"] = mass * 1.66053906660 / volume
            if "coordination" in widths:
                # Directed periodic neighbor count per atom inside r_cut.
                indices, _ = neighbor_list("ij", structure, p["environment_cutoff"])
                values["coordination"] = len(indices) / len(structure)
            return values

        request.update(features(cell))
        if set(request) != set(widths):
            raise ValueError("Missing joint query values or undefined bulk density")
    ranges = {name: [] for name in request}
    species = set()
    count = 0
    if p["reference_file"]:
        for _, (sample, *_) in _samples(p):
            count += 1
            species.update(sample.elements)
            info = sample.info
            if widths:
                # Match the chemical system, composition and periodic axes
                # before comparing conditions. Allow different supercell sizes.
                from collections import Counter

                left, right = Counter(cell.elements), Counter(sample.elements)
                match = tuple(cell.pbc) == tuple(sample.pbc) and all(
                    left[k] * len(sample) == right[k] * len(cell)
                    for k in set(left) | set(right)
                )
                info = {**info, **features(sample)}
                joint_rows.append({})
            for key in request:
                if key in info:
                    value = float(info[key])
                    if not np.isfinite(value):
                        raise ValueError(f"Nonfinite {key} in reference")
                    ranges[key].append(value)
                    if widths and match:
                        joint_rows[-1][key] = value
    conditions = {}
    for key, value in request.items():
        x = ranges[key]
        state = "unverified"
        if x:
            state = "in_range" if min(x) <= value <= max(x) else "outside"
        conditions[key] = dict(
            requested=value,
            status=state,
            labelled=len(x),
            bounds=[min(x), max(x)] if x else None,
        )
    result = dict(
        label_frames=count,
        conditions=conditions,
        reference_sha256=digest_file(p["reference_file"]) if count else None,
        absent_from_labels=sorted(set(cell.elements) - species),
        interpretation="Marginal ranges only. No transferability claim.",
    )
    if widths:
        joint = (joint_domain(joint_rows, request, widths) if joint_rows
                 else {"status": "unverified"})
        result.update(joint=dict(joint, widths=widths, query=request),
                      interpretation="Joint support does not guarantee prediction accuracy.")
    return result


def verify_member(record, cell, options, folder):
    """Compare a trained eager member to its exact candidate before promotion."""
    from canvas.active_learning.engine import _load_model

    if not record.get("trainable_model_path"):
        raise ValueError("Verification requires the eager training checkpoint")
    model = _load_model(record["trainable_model_path"], **options)
    folder.mkdir(parents=True, exist_ok=True)
    original = _manifest(model, cell)
    atomic_write(folder / "source.json", original)
    report = _verify(
        Path(record["model_path"]),
        model,
        cell,
        original,
        dict(model_atol=1e-8, model_rtol=1e-8),
        folder,
    )
    if report["sha256"] != record["sha256"] or (
        original["model"]["files"]["model"]["sha256"] != record["trainable_sha256"]
    ):
        raise ValueError("Committee changed during deployment verification")
    atomic_write(folder / "checks.json", report)
    return report
