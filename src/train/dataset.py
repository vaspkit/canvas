"""Native ExtXYZ labels, grouped partitions and indexed frame access."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from canvas.core.neighborlist import half_neighbors
from canvas.core.structure import Structure, structure_from_frame
from canvas.io.extxyz import read_frames


STRESS_KEYS = ("REF_stress", "stress", "virial", "virials")


def unpack(frame):
    """Return native structure, total eV, Cartesian forces and tensile stress."""
    info, properties = frame["info"], frame["properties"]
    structure = structure_from_frame(frame)
    energy = next(
        (float(info[key]) for key in ("REF_energy", "energy", "Energy") if key in info),
        float("nan"),
    )
    force = next(
        (
            np.asarray(properties[key], float)
            for key in ("REF_forces", "forces", "force")
            if key in properties
        ),
        np.full((structure.num_atoms, 3), np.nan),
    )
    stress = np.full((3, 3), np.nan)
    for key in STRESS_KEYS:
        if key in info:
            raw = np.asarray(
                info[key].split() if isinstance(info[key], str) else info[key],
                float,
            )
            if raw.size == 6:
                raw = np.array(
                    [
                        [raw[0], raw[5], raw[4]],
                        [raw[5], raw[1], raw[3]],
                        [raw[4], raw[3], raw[2]],
                    ]
                )
            else:
                raw = raw.reshape(3, 3)
            stress = -raw / structure.volume if key in ("virial", "virials") else raw
            break
    return structure, energy, force, stress


def frame_weight(cell, p):
    """Select an explicit training-only multiplier by ExtXYZ config_type."""
    return p.get("config_weights", {}).get(
        str(cell.info.get("config_type", "default")), 1.0
    )


class FrameIndex:
    """Keep file offsets only. Each requested block owns its array storage."""

    def __init__(self, path, *, preserve_cartesian=False):
        self.preserve_cartesian = preserve_cartesian
        self.path = Path(path)
        self.offsets = []
        with self.path.open("rb") as stream:
            while True:
                start = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                n = int(line)
                if n < 1:
                    raise ValueError("Expected positive atom count")
                for _ in range(n + 1):
                    if not stream.readline():
                        raise ValueError(f"Truncated ExtXYZ at byte {start}")
                self.offsets.append((start, stream.tell() - start))
        if not self.offsets:
            raise ValueError(f"No frames in {path}")

    def __len__(self):
        return len(self.offsets)

    def block(self, i):
        """Read one original block without rewriting precision or metadata."""
        start, size = self.offsets[i]
        with self.path.open("rb") as stream:
            stream.seek(start)
            return stream.read(size)

    def __getitem__(self, i):
        from io import StringIO

        frame = next(read_frames(StringIO(self.block(i).decode())))
        sample = unpack(frame)
        if self.preserve_cartesian:
            # Avoid a Cartesian -> fractional -> Cartesian round trip.
            sample[0].cart_coords = frame["positions"]
        return sample


def split(engine):
    """Partition random frames, stratified classes or intact trajectories."""
    from .holdout import GROUP_KEYS

    p = engine.params
    index = FrameIndex(engine.raw_train_file)
    method = p["split_method"]
    rng = np.random.default_rng(engine.random_seed)
    groups = defaultdict(list)
    for i, frame in enumerate(read_frames(engine.raw_train_file)):
        info = frame["info"]
        key = GROUP_KEYS.get(method, "config_type")
        if method != "random" and (info.get(key) is None or not str(info[key]).strip()):
            raise ValueError(f"split_method={method} requires ExtXYZ {key}")
        groups[str(info[key]) if method != "random" else "all"].append(i)
    fractions = [p["valid_fraction"], p["test_fraction"]]
    count = 3 if fractions[1] else 2
    bins = [[], [], []]

    def assign(units):
        if len(units) < count:
            raise ValueError(f"Need at least {count} distinct units per split group")
        rng.shuffle(units)
        valid = max(1, round(len(units) * fractions[0]))
        test = max(1, round(len(units) * fractions[1])) if fractions[1] else 0
        if valid + test >= len(units):
            raise ValueError("Split leaves no training data. Reduce held-out fractions")
        for j, unit in enumerate(units):
            bins[1 if j < valid else 2 if j < valid + test else 0].extend(unit)

    if method in GROUP_KEYS:
        assign(list(groups.values()))
    else:
        for indices in groups.values():
            assign([[i] for i in indices])
    targets = []
    for name, indices in zip(("train", "valid", "test"), bins[:count]):
        target = (
            engine.output_dir
            / f"{engine.output_prefix or 'canvas'}_dataset_{name}.extxyz"
        )
        if target.resolve() in [
            Path(x).resolve() for x in (engine.raw_train_file, p.get("test_file")) if x
        ]:
            raise ValueError(f"Split would replace input {target}")
        targets.append(target)
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=engine.output_dir) as tmp:
        for target, indices in zip(targets, bins):
            staged = Path(tmp) / target.name
            with staged.open("wb") as out:
                for i in sorted(indices):
                    block = index.block(i)
                    out.write(block if block.endswith(b"\n") else block + b"\n")
            if engine.restart_latest and (
                not target.exists() or file_hash(target) != file_hash(staged)
            ):
                raise ValueError("Restart partition changed or missing")
        if not engine.restart_latest:
            for target in targets:
                (Path(tmp) / target.name).replace(target)
    engine.train_file, engine.valid_file = targets[:2]
    if count == 3:
        p["test_file"] = targets[2]


def file_hash(path):
    """Hash a partition without loading the trajectory into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.digest()


def geometry_key(cell):
    """Identify permutations and lattice translations of the same frame."""
    xyz = cell.frac_coords.copy()
    xyz[:, np.asarray(cell.pbc, bool)] %= 1
    xyz = np.round(xyz, 10)
    xyz[:, np.asarray(cell.pbc, bool)] %= 1
    rows = sorted((el, *v) for el, v in zip(cell.elements, xyz + 0.0))
    return hashlib.sha256(
        repr(
            (rows, tuple(cell.pbc), np.round(cell.lattice, 10).tolist())
        ).encode()
    ).digest()


def audit(engine):
    """Reject invalid labels, near coincidences and repeated geometries."""
    p = engine.params
    report = {}
    seen = {}
    for name, path in (
        ("train", engine.train_file),
        ("valid", engine.valid_file),
        ("test", p.get("test_file")),
        ("pt_train", p.get("pt_train_file")),
        ("pt_valid", p.get("pt_valid_file")),
        *((f"{head}.{part}", files[part])
          for head, files in p.get("additional_heads", {}).items()
          for part in ("train_file", "valid_file")),
    ):
        if not path:
            continue
        elements = Counter()
        groups = Counter()
        energies = []
        maximum = 0.0
        for i, frame in enumerate(read_frames(path), 1):
            cell, e, f, s = unpack(frame)
            if p.get("energy_key"):
                e = float(cell.info[p["energy_key"]])
            if p.get("forces_key"):
                f = np.asarray(cell.site_properties[p["forces_key"]])
            where = f"{path} frame {i}"
            if (
                not np.isfinite(e)
                or f.shape != (len(cell), 3)
                or not np.isfinite(f).all()
            ):
                raise ValueError(f"Invalid energy or forces in {where}")
            optional = name in ("pt_train", "pt_valid") and not any(
                k in cell.info for k in STRESS_KEYS
            )
            if p["compute_stress"] and not optional and (
                not np.isfinite(s).all() or not np.allclose(s, s.T)
            ):
                raise ValueError(f"Invalid or missing stress in {where}")
            if not np.isfinite(cell.cartesian_coords).all():
                raise ValueError(f"Nonfinite coordinates in {where}")
            if p["min_distance"] and len(
                half_neighbors(
                    cell.cartesian_coords, cell.lattice, cell.pbc, p["min_distance"]
                )[0]
            ):
                raise ValueError(f"Distance below min_distance in {where}")
            if p["check_duplicates"]:
                key = geometry_key(cell)
                if key in seen:
                    raise ValueError(f"Duplicate geometry in {where} and {seen[key]}")
                seen[key] = where
            elements.update(cell.elements)
            groups[str(cell.info.get("config_type", "default"))] += 1
            energies.append(e / len(cell))
            maximum = max(maximum, float(np.linalg.norm(f, axis=1).max()))
            if p["max_force"] and maximum > p["max_force"]:
                raise ValueError(f"Force exceeds max_force in {where}")
        if not energies:
            raise ValueError(f"Empty dataset {path}")
        if name == "train" and set(p["config_weights"]) - set(groups):
            raise ValueError("config_weights contains unknown training config_type")
        report[name] = dict(
            elements=elements,
            groups=groups,
            frames=len(energies),
            energy_range_eV_atom=[min(energies), max(energies)],
            max_force_eV_A=maximum,
            unseen_elements=(
                sorted(set(elements) - set(report["train"]["elements"]))
                if name != "train"
                else []
            ),
        )
    path = engine.output_dir / f"{engine.output_prefix or 'canvas'}_dataset.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False))
