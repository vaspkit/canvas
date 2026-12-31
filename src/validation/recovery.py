"""Rebind a reviewed deployment to the identical solver and shadow models."""

from pathlib import Path
from shutil import copyfile

import numpy as np

from canvas.io.checkpoint import sanitize_for_json
from canvas.io.json_files import atomic_write, digest_file, read_json

from .registry import _digest


def policy_identity(options):
    """Only the response to a reviewed alarm may change, not the thresholds."""
    return {k: v for k, v in options.items() if k not in {"action", "reference"}}


def seal(folder, task, monitor, cfg, index, cell, receipt):
    """Commit the monitor and solver at the same boundary, leaving the journal separate."""
    native = task in ("md", "neb")
    if not native and not monitor.policy.get("portable"):
        return
    if task == "md" and not read_json(folder / "checkpoint.json")["history_bytes"]:
        (folder / "checkpoint.json.md-history").touch(exist_ok=True)
    files = (
        {"checkpoint.json": digest_file(folder / "checkpoint.json")} if native else {}
    )
    if task == "md":
        files["checkpoint.json.md-history"] = digest_file(
            folder / "checkpoint.json.md-history"
        )
    record = sanitize_for_json(
        dict(
            version=1,
            task=task,
            index=index,
            identity=monitor.identity,
            scope=cfg["scope"],
            structure=cell,
            states={str(k): v for k, v in monitor.states.items()},
            observations=receipt["online"],
            results=receipt["results"],
            files=files,
        )
    )
    if not native:
        if hasattr(monitor, "journal"):
            record["evaluations"] = monitor.journal.entries
        record.update(
            restart="step_replay",
            alarm=read_json(folder / "risks" / f"alert-{len(monitor.events)}.json"),
        )
    atomic_write(folder / "resume.json", dict(record, checksum=_digest(record)))
    receipt["resume_file"] = f"{folder.name}/resume.json"


def restore_inputs(filename, scope, steps, members, settings):
    """Never take executable names, model paths or solver options from a receipt."""
    path = Path(filename).resolve(strict=True)
    data = read_json(path)
    if (
        data.pop("checksum", None) != _digest(data)
        or data["version"] != 1
        or data["scope"] != scope
        or (
            data["task"] not in ("md", "neb")
            and (
                not settings.get("portable")
                or data.get("restart") != "step_replay"
                or not data.get("alarm")
            )
        )
        or type(data["index"]) != int
        or not 0 <= data["index"] < len(steps)
        or data["task"] != steps[data["index"]]["task"]
    ):
        raise ValueError("Incompatible or damaged deployment checkpoint")
    if data.get("restart") and settings.get("reuse_evaluations"):
        if not isinstance(data.get("evaluations"), list):
            raise ValueError("Missing evaluation history")
    identity = data["identity"]
    if (
        identity["driver"] not in members
        or identity["members"] != list(members)
        or identity["settings"] != policy_identity(settings)
    ):
        raise ValueError("Changed driver, committee or monitoring settings")
    names = {"checkpoint.json"} if data["task"] in ("md", "neb") else set()
    if data["task"] == "md":
        names.add("checkpoint.json.md-history")
    if set(data["files"]) != names:
        raise ValueError("Incomplete deployment checkpoint")
    for name, expected in data["files"].items():
        item = path.parent / name
        if item.is_symlink() or not item.is_file() or digest_file(item) != expected:
            raise ValueError(f"Changed deployment file {name}")
    return data


def stage_checkpoint(filename, saved, destination):
    """Keep the original paused segment immutable across failed continuations."""
    for name, checksum in saved["files"].items():
        src = Path(filename).resolve().parent / name
        if src.is_symlink():
            raise ValueError("Refuse linked restart files")
        copyfile(src, destination / name)
        if digest_file(destination / name) != checksum:
            raise ValueError("Deployment checkpoint changed while staging")


class Evaluations:
    """Replay only a matching, ordered prefix under the sealed driver identity.

    Re-evaluate monitoring independently. An interrupted batch never enters
    the journal. Numeric lists store eV, eV/Å and eV/Å³ in native atom order.
    """

    def __init__(self, prior):
        self.prior = prior
        self.entries = []

    def evaluate(self, name, fn, args):
        key = _digest(sanitize_for_json([name, args]))
        i = len(self.entries)
        if i < len(self.prior):
            item = self.prior[i]
            if item["key"] != key:
                raise ValueError(f"Changed scan geometry or request at call {i}")
            self.entries.append(item)
            value = item["value"]
            if name == "compute_batch_forces":
                return [np.asarray(f, float) for f in value]

            def unpack(row):
                e, f, s = row
                return (
                    e,
                    None if f is None else np.asarray(f, float),
                    None if s is None else np.asarray(s, float),
                )

            return unpack(value) if name == "compute" else [unpack(r) for r in value]
        result = fn(**args)
        value = sanitize_for_json(result)
        _digest(value)  # Reject non-finite values before recording a completed call.
        self.entries.append(dict(key=key, value=value))
        return result

    def finish(self):
        if len(self.entries) < len(self.prior):
            raise ValueError("Replay ended before the recorded scan prefix")
        return len(self.prior)
