"""MC production budgets. Never reinterpret the original annealing schedule."""

from hashlib import sha256
import json
from pathlib import Path

from canvas.io.checkpoint import atomic_dump_json, calculation_identity


# Exact engine digest of the preceding MC wheel. Only the execution
# dispatch changed. Inputs, potential and saved samples must still match.
_PREVIOUS_ENGINE = "e53bf32354592b8ae48a522e982518beac2b4435631760b6bde5803cab7a636c"


def budget(params, saved, resume):
    """Apply each user-named extension exactly once, including after interruption."""
    requests = dict(saved.get("extensions", {}))
    count, key = params.extend_steps, params.extension_id
    if count or key:
        if not resume or count <= 0 or not key.strip():
            raise ValueError("Extension requires resume, positive steps and extension_id")
        if requests.setdefault(key, count) != count:
            raise ValueError("Conflicting extension size for this extension_id")
    return params.total_steps + sum(requests.values()), requests


def scientific_settings(params):
    settings = params.to_dict()
    for field in ("extend_steps", "extension_id", "auto_convergence", "chain_count",
                  "batch_steps", "min_blocks", "min_effective_samples",
                  "convergence_targets"):
        settings.pop(field)
    for name, default in (("cell_shape", "fixed"), ("strain_bound", 0.15),
                          ("rigid_group_ids", None), ("record_boxes", False)):
        if settings.get(name) == default:
            settings.pop(name, None)
    if settings.get("measure_bounds") is None:
        settings.pop("measure_bounds", None)
    return settings


def checksum(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


class Journal:
    """Atomic snapshot with all samples through the committed attempt."""

    def __init__(self, structures, potential, params, resume, version):
        self.path = Path(f"{params.output_prefix}_checkpoint.json")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        settings = scientific_settings(params)
        settings.update(version=version, ids=[
            list(map(str, s.site_properties.get("workflow_atom_id", [])))
            for s in structures
        ])
        self.identity = calculation_identity(structures, potential, settings, "mc")
        self.state = {}
        saved = {}
        if resume:
            saved = json.loads(self.path.read_text())
            digest = saved.pop("digest", None)
            compatible = saved.get("identity") == self.identity
            if not compatible:
                from canvas.io.checkpoint import _calculation_identity

                compatible = saved.get("identity") == _calculation_identity(
                    structures, potential, settings, "mc", _PREVIOUS_ENGINE
                )
            if not compatible or checksum(saved) != digest:
                raise ValueError("Incompatible or damaged MC checkpoint")
            self.state = saved["state"]
        self.target, self.extensions = budget(params, saved, resume)

    def commit(self, **state):
        data = dict(identity=self.identity, extensions=self.extensions, state=state)
        atomic_dump_json(dict(data, digest=checksum(data)), self.path)


def _encode(value):
    """Preserve raw Cartesian/fractional storage without round trips."""
    import numpy as np

    from canvas.core.structure import Structure

    if isinstance(value, Structure):
        return dict(cell=value.lattice.tolist(), elements=list(value.elements),
                    xyz=value.atomic_coords.tolist(), cart=value._cartesian_storage)
    if isinstance(value, np.random.Generator):
        return value.bit_generator.state
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, list):
        return [_encode(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _restore(template, data):
    import numpy as np

    from canvas.core.structure import Structure

    if isinstance(template, Structure):
        s = template.copy()
        s.elements = data["elements"]
        s.lattice_vectors = np.asarray(data["cell"])
        s.atomic_coords = np.asarray(data["xyz"])
        s._cartesian_storage = data["cart"]
        return s
    if isinstance(template, np.random.Generator):
        template.bit_generator.state = data
        return template
    if isinstance(template, np.ndarray):
        return np.array(data, dtype=template.dtype)
    if isinstance(template, list) and template:
        return [_restore(template[i] if i < len(template) else template[0], item)
                for i, item in enumerate(data)]
    return data


class RunState:
    """Explicit snapshots of legacy solver fields and loop accumulators."""

    def __init__(self, engine, fields, *paths):
        self.engine = engine
        self.fields = fields.split()
        self.journal = getattr(engine, "_journal", None)
        self.old = self.journal.state if self.journal else {}
        self.step = self.old.get("step", 0)
        self.paths = paths
        for path, record in zip(paths, self.old.get("streams", [])):
            offset, digest = record
            with path.open("rb") as stream:
                prefix = stream.read(offset)
            if len(prefix) != offset or sha256(prefix).hexdigest() != digest:
                raise ValueError(f"Damaged MC stream: {path}")
        if self.old:
            for key in self.fields:
                setattr(engine, key, _restore(getattr(engine, key),
                                              self.old["fields"][key]))

    def streams(self):
        handles = []
        for i, path in enumerate(self.paths):
            if self.old:
                offset = self.old["streams"][i][0]
                with path.open("rb+") as stream:
                    stream.truncate(offset)
            handles.append(path.open("a" if self.old else "w", encoding="utf-8"))
        return handles

    def recover(self, *defaults):
        if not self.old:
            return defaults
        return tuple(_restore(x, y) for x, y in zip(defaults, self.old["history"]))

    def save(self, step, *history, streams=(), final=False):
        import os

        if not self.journal or not final and step % 1000:
            return
        records = []
        for stream in streams:
            stream.flush()
            os.fsync(stream.fileno())
            path = Path(stream.name)
            records.append([path.stat().st_size, sha256(path.read_bytes()).hexdigest()])
        fields = {key: _encode(getattr(self.engine, key)) for key in self.fields}
        self.journal.commit(step=step, fields=fields, streams=records,
                            history=_encode(list(history)))
