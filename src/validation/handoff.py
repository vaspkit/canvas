"""Promote reviewed, immutable training splits without altering source labels."""

from collections import Counter
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from canvas.active_learning.labeling import read_reference, verify_dataset
from canvas.io.json_files import atomic_write, digest_file, read_json

from .registry import _digest


def publish(folder, report, options):
    """Commit a training-ready snapshot only after source and role checks."""
    if not isinstance(options, dict) or options.keys() - {
        "protocol",
        "minimum_per_stratum",
        "plot",
        "dft",
    }:
        raise ValueError("Unknown dataset publication option")
    if "curated" not in report:
        raise ValueError("Publishing requires a curated snapshot")
    method = report["protocol"]
    if options.get("protocol") != method:
        raise ValueError("Approve the exact audited method before publication")
    for key in ("dft", "plot"):
        if type(options.get(key, False)) != bool:
            raise ValueError(f"Expected boolean {key}")
    minimum = options.get("minimum_per_stratum", 1)
    if type(minimum) != int or minimum < 1:
        raise ValueError("Use a positive stratum minimum")
    audit = report["version"]
    curated = report["curated"]
    src = Path(folder) / curated["directory"]
    selected = curated["selection"]["selected"]
    reasons = []
    if options.get("dft"):
        checksum = method.get("potcar_sha256", "")
        cutoff = method.get("encut_ev")
        if (
            not isinstance(checksum, str)
            or len(checksum) != 64
            or set(checksum.lower()) - set("0123456789abcdef")
            or type(cutoff) not in (int, float)
            or not 0 < cutoff < float("inf")
        ):
            reasons.append("invalid DFT cutoff or POTCAR checksum")
        for k in (
            "xc",
            "potcar_sha256",
            "encut_ev",
            "kpoints",
            "spin",
            "hubbard_u",
            "vdw",
            "energy_field",
        ):
            if k not in method or method[k] in (None, "", [], {}):
                reasons.append("missing DFT setting " + k)
    if not curated["ready"] or set(selected) != set(audit["fractions"]):
        reasons.append("incomplete or unreviewed split")
    if any(issue["reason"] == "source_role_changed" for issue in audit["issues"]):
        reasons.append("source role changed")
    entries = audit["entries"]
    counts = Counter(entries[i]["stratum"] for i in selected.get("train", []))
    gaps = {k: minimum - counts[k] for k in audit["strata"] if counts[k] < minimum}
    if gaps:
        reasons.append("underrepresented training strata")
    sources = {r: [entries[i]["source"] for i in ids] for r, ids in selected.items()}
    roles = {r: sorted(set(v)) for r, v in sources.items()}
    if sum(map(len, roles.values())) != len(set().union(*roles.values())):
        raise ValueError("Source split leakage")
    flags = set()
    for role, ids in selected.items():
        for row, i in zip(read_reference(src / (role + ".extxyz")), ids, strict=True):
            flags.add(row.stress is not None)
            if row.structure.info.get("config_type") != entries[i]["stratum"]:
                raise ValueError("Lost training weight association")
            if row.stress is not None and not any(row.structure.pbc):
                reasons.append("stress without periodic axes")
    if len(flags) > 1:
        reasons.append("mixed stress availability")
    result = dict(
        status="blocked", reasons=reasons, additional_frames=gaps, counts=dict(counts)
    )
    if options.get("plot"):
        from matplotlib import pyplot as plt
        from canvas.io.plot_runtime import save_plot

        fig, ax = plt.subplots()
        try:
            for r, ids in selected.items():
                ax.scatter(
                    [entries[i]["energy_ev_atom"] for i in ids],
                    [entries[i]["peak_force_ev_a"] for i in ids],
                    label=r,
                )
            ax.set(xlabel="Energy (eV/atom)", ylabel="Maximum force (eV/Å)")
            if selected:
                ax.legend()
            save_plot(fig, Path(folder) / ("labels-" + curated["curated_id"] + ".pdf"))
        finally:
            plt.close(fig)
    if reasons:
        return result
    stress = True in flags
    units = dict(energy="eV", forces="eV/Angstrom")
    if stress:
        units["stress"] = "eV/Angstrom^3"
    data = dict(
        schema_version=1,
        reference_method=method,
        units=units,
        require_stress=stress,
        files={r: curated["hashes"][r + ".extxyz"] for r in selected},
        frame_sources=sources,
        source_groups=roles,
        frame_counts={r: len(v) for r, v in sources.items()},
        source_sha256=curated["hashes"],
        curation_sha256=curated["checksum"],
        config_weights=read_json(src / "weights.json")["config_weights"],
        label_provenance=report["identity"],
    )
    if stress:
        data["stress_convention"] = "tensile_positive_cauchy"
    dst = Path(folder) / ("training-" + _digest(data))
    if not dst.exists():
        with TemporaryDirectory(dir=folder) as temp:
            work = Path(temp) / "data"
            work.mkdir()
            for name, sha in curated["hashes"].items():
                copyfile(src / name, work / name)
                if digest_file(work / name) != sha:
                    raise ValueError("Changed curation during publication")
            atomic_write(work / "dataset.json", data)
            verify_dataset(work)
            work.rename(dst)
    if (
        dst.is_symlink()
        or verify_dataset(dst) != data
        or digest_file(dst / "weights.json") != curated["hashes"]["weights.json"]
    ):
        raise ValueError("Modified training snapshot")
    result.update(
        status="published", directory=dst.name, sha256=digest_file(dst / "dataset.json")
    )
    return result
