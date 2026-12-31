"""Index and stage one set of tutorial inputs for both installed engines.

The directory holding the request owns its input paths. Never evaluate a
tutorial's run.py while enumerating cases. Separate dependent jobs explicitly.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil

from canvas.cli.direct import read_operation, render_ini
from canvas.cli.requests import VERSIONS, identify
from canvas.io.config import _smart_cast, parse_task_types
from canvas.io.plot_config import _uncomment

PY_EXAMPLES = Path(__file__).resolve().parents[1]
CPP_EXAMPLES = PY_EXAMPLES.parents[1] / "canvas++" / "examples"
SNAPSHOT = "a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47"


def digest(path):
    """Read large models in bounded chunks."""
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field {key!r}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)


def write_json(path, doc):
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False)
                    + "\n", encoding="utf-8")


def read_ini(path):
    """Preserve explicit INI settings only. Leave defaults to the task engine."""
    request = read_operation(path)
    if request is not None:
        return request
    doc = {"schema_version": "1.0"}
    section = None
    for number, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = _uncomment(raw).strip()
        if not line or line.startswith(("!", ";")):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = doc.setdefault(line[1:-1].strip().lower(), {})
            continue
        if section is None or "=" not in line:
            raise ValueError(f"{path}:{number}: expected [section] or key = value")
        key, value = map(str.strip, line.split("=", 1))
        key = key.lower()
        if key in section:
            raise ValueError(f"{path}:{number}: duplicate {key}")
        item = _smart_cast(value)
        if isinstance(item, str) and value.startswith(("{", "[")):
            item = json.loads(value, object_pairs_hook=_unique)
        if key in {"supercell_matrix", "qpoint_mesh"} and isinstance(item, str):
            item = [int(s.strip()) for s in item.split(",")]
        if key == "select_atoms" and isinstance(item, int):
            item = str(item)
        if key == "task_type":
            tasks = parse_task_types(item)
            item = tasks[0] if len(tasks) == 1 else tasks
        section[key] = item
    # Native INI historically flattens these groups before resolving tasks.
    # JSON and direct flags require the named owner of each field.
    for key, item in doc.pop("output", {}).items():
        target = "relax" if key == "output_structure" else "system"
        if key in doc.setdefault(target, {}):
            raise ValueError(f"Conflicting output field {key!r}")
        doc[target][key] = item
    if "nep" in doc and "train" in doc:
        nep = doc.pop("nep")
        if nep.keys() & doc["train"].keys():
            raise ValueError("Repeated training fields")
        doc["train"].update(nep)
    if "auto_plot" in doc.get("neb", {}):
        if "auto_plot" in doc.setdefault("plot", {}):
            raise ValueError("Repeated auto_plot")
        doc["plot"]["auto_plot"] = doc["neb"].pop("auto_plot")
    return doc


def selector(doc):
    family, name = identify(doc)
    if name == "calculation.sequence":
        return ",".join(doc["system"]["task_type"])
    return name


def as_ini(doc):
    """Render a native calculation or the registered [request] dialect."""
    if "schema_version" not in doc:
        return render_ini(selector(doc), doc) + "\n"
    lines = []
    for key, values in doc.items():
        if key == "schema_version":
            continue
        lines.append(f"[{key}]")
        for field, value in values.items():
            if field == "task_type" and isinstance(value, list):
                value = ", ".join(value)
            lines.append(f"{field} = {value!r}")
        lines.append("")
    return "\n".join(lines)


def index(cpp=CPP_EXAMPLES):
    """Map unambiguous example names to native requests or adapter decks."""
    cases = {}
    for root in (PY_EXAMPLES, cpp):
        for path in sorted(root.rglob("*.json")):
            doc = read_json(path)
            if not isinstance(doc, dict):
                continue
            # Model datasets have their own integer schema version.
            if "example_version" not in doc and not (doc.keys() & VERSIONS.keys()):
                continue
            if "schema_version" in doc and "system" not in doc:
                continue
            relative = path.relative_to(root)
            key = relative.parent if path.name == "task.json" else relative.with_suffix("")
            if str(key) in cases:
                raise ValueError(f"Ambiguous example {key}: {cases[str(key)]}, {path}")
            cases[str(key)] = path
        for path in sorted(root.rglob("*.in")):
            # The manybody tutorial deliberately pairs SW and Tersoff Si.
            if root == PY_EXAMPLES and path.relative_to(root).as_posix() == "manybody/task.in":
                cases["manybody/si_sw"] = path
                continue
            if (path.with_suffix(".json").is_file() or path.stem.lower() == "plot"
                    or path.stat().st_size > 1024 * 1024):
                continue
            if not re.search(r"(?im)^\s*(?:\[request\]|task_type\s*=)",
                             path.read_text(encoding="utf-8-sig")):
                continue
            relative = path.relative_to(root)
            key = relative.parent if path.name == "task.in" else relative.with_suffix("")
            if str(key) in cases:
                raise ValueError(f"Ambiguous INI example {key}")
            cases[str(key)] = path
    return dict(sorted(cases.items()))


def load(path):
    if path.suffix == ".in":
        return read_ini(path)
    doc = read_json(path)
    if "system" in doc:
        doc.setdefault("schema_version", "1.0")
    return doc


def direct_args(doc):
    """Qualified CLI flags, with no defaults or repeated operation selectors."""
    name = selector(doc)
    args = ["--task", name]
    from canvas.cli.direct import _layout

    fixed, fields = _layout(name)
    for key, value in doc.items():
        if (key in fixed and fixed[key] == value) or key in VERSIONS:
            continue
        if ("", key) in fields:
            args.append(f"--{key.replace('_', '-')}={json.dumps(value)}")
            continue
        if not isinstance(value, dict):
            raise ValueError(f"Unrepresentable flag {key}")
        for field, item in value.items():
            if key == "system" and field == "task_type":
                continue
            if key == "system" and field in ("overwrite", "overwrite_results"):
                if type(item) is not bool:
                    raise ValueError("Expected a Boolean overwrite policy")
                args.append("--overwrite-results" if item else "--no-overwrite-results")
                continue
            flag = f"{key}.{field}".replace("_", "-")
            args.append(f"--{flag}={json.dumps(item, ensure_ascii=False)}")
    return args


def cases(cpp=CPP_EXAMPLES):
    """Expose each adapter job once. A dependency still needs its actual output."""
    for name, path in index(cpp).items():
        document = load(path)
        if "jobs" not in document:
            yield name, path, document, {}
            continue
        if document["example_version"] != "1.0":
            raise ValueError(f"Unsupported adapter deck {path}")
        for job in document["jobs"]:
            needs = {k: job[k] for k in ("structure_from", "final_from") if k in job}
            yield f"{name}/{job['id']}", path, job["config"], needs


def relocate(document, source, dest, bindings=None):
    """Stage local inputs, refusing to write through a parent path or symlink.

    External inputs are copied by content. Only the recorded MACE-MH-1
    snapshot has a verified replacement. Missing prerequisites stay missing.
    """
    staged = deepcopy(document)
    files = {}
    moves = {}
    bindings = bindings or {}
    # The two optimized endpoints of a path often share the same basename.
    # Bind by role, never by file order or by identical chemical formula.
    endpoints = {}
    for section in staged.values():
        if not isinstance(section, dict):
            continue
        for field in ("input_structure", "final_structure"):
            path = bindings.get(field, section.get(field))
            if isinstance(path, (str, Path)) and path:
                endpoints[field] = Path(path)
    separate = (len(endpoints) == 2 and len(set(endpoints.values())) == 2
                and len({p.name for p in endpoints.values()}) == 1)

    def copy(original, name):
        if name in files:
            if files[name] != digest(original):
                raise ValueError(f"Different inputs resolve to {name!r}")
            return
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
        files[name] = digest(target)

    def visit(value, key=""):
        if isinstance(value, list):
            return [visit(v, key) for v in value]
        if isinstance(value, dict):
            return {k: visit(v, k) for k, v in value.items()}
        if not isinstance(value, str) or not value or len(value) > 1024:
            return value
        if value.startswith("@") or "\n" in value or "\0" in value:
            return value
        rel = Path(value)
        if rel.is_absolute():
            raise ValueError(f"Absolute paths are not portable: {key}={value}")
        if any(len(s.encode()) > 255 for s in rel.parts):
            return value
        path = source / rel
        outside = ".." in rel.parts
        if key in {"output_directory", "output_prefix", "output_dir", "analysis_output",
                   "output", "checkpoint_file", "output_plot", "output_report",
                   "output_structure", "output_logfile"}:
            if not outside:
                return value
            name = rel.name
        else:
            if key in bindings:
                path = bindings[key]
                outside = True
            if (not path.is_file() and rel.name == "mace-mh-1.model"
                    and key == "potential_file"):
                candidate = PY_EXAMPLES.parent / "models" / rel.name
                if candidate.is_file() and digest(candidate) == SNAPSHOT:
                    path = candidate
            if not path.is_file():
                if outside or key in bindings:
                    raise FileNotFoundError(f"Missing {key}: {path}")
                return value
            name = path.name if outside else str(rel)
            if separate and key in endpoints:
                name = str(Path(key) / path.name)
            copy(path, name)
        if value != name:
            moves[value] = name
        return name

    staged = visit(staged)
    # A case-insensitive source can answer True for two spellings of one file.
    # Record the directory entries that will actually be transferred to Linux.
    present = {f.name for f in source.iterdir() if f.is_file()}
    for name in ("plot.in", "PLOT.in", "plot.json", "PLOT.json", "reference.json"):
        if name in present:
            copy(source / name, name)
    return staged, files, moves


def _paired_fc3_step(document):
    """Carry the Python cubic displacement (Å) into a sparse paired request."""
    from canvas.anharmonic.schema import ANHARMONIC_ALIASES, DEFAULT_ANHARMONIC_PARAMS

    settings = document.setdefault("anharmonic", {})
    for key in settings:
        token = key.strip().lower()
        if ANHARMONIC_ALIASES.get(token, token) == "disp_step":
            return None
    # For displacements along two axes, the mixed central difference divides
    # the signed sum of four forces by 4h². The legacy native loader uses a
    # different implicit h. Leave the harmonic step (ifc2_disp) untouched.
    settings["disp_step"] = DEFAULT_ANHARMONIC_PARAMS["disp_step"]
    return settings["disp_step"]


def prepare(case, output, bindings=None, *, resources=None):
    """Produce a new self-contained task directory, without running the model."""
    name, path, original, needs = case
    provided = bindings or {}
    if set(provided) != set(needs.values()):
        raise ValueError(f"{name} needs --bind JOB=FILE for {sorted(needs.values())}")
    fields = {"structure_from": "input_structure", "final_from": "final_structure"}
    actual = {fields[k]: provided[v] for k, v in needs.items()}
    # Several tutorials deliberately ship no third-party files. Bind the
    # documented versions by checksum so comparisons cannot mix two models.
    base = Path(__file__).resolve().parent
    extra = read_json(base / "external-inputs.json").get(name, {})
    sources = {}
    for filename, expected in extra.items():
        file = (resources or path.parent) / filename
        if not file.is_file() and expected == SNAPSHOT:
            file = (resources or PY_EXAMPLES.parent / "models") / "mace-mh-1.model"
        if not file.is_file() or digest(file) != expected:
            raise ValueError(f"{name} needs --resources with {filename} ({expected})")
        sources[filename] = file
    output.mkdir(parents=True, exist_ok=False)
    doc, files, moves = relocate(original, path.parent, output, actual)
    for filename, file in sources.items():
        if filename in files and files[filename] != extra[filename]:
            raise ValueError(f"Conflicting resource {filename}")
        if filename not in files:
            shutil.copyfile(file, output / filename)
            files[filename] = digest(output / filename)
        if files[filename] != extra[filename]:
            raise ValueError(f"Resource changed while staging {filename}")
    operation = selector(doc)
    step = None
    if operation == "anharmonic" and path.is_relative_to(PY_EXAMPLES):
        step = _paired_fc3_step(doc)
    write_json(output / "task.json", doc)
    (output / "task.in").write_text(as_ini(doc), encoding="utf-8")
    shutil.copyfile(base / "run-python.py", output / "run.py")
    for filename in ("run.cpp", "CMakeLists.txt"):
        if (CPP_EXAMPLES / filename).is_file():
            shutil.copyfile(CPP_EXAMPLES / filename, output / filename)
    details = {"case": name, "operation": operation,
               "deck": "/".join(path.parts[path.parts.index("examples"):]),
               "deck_sha256": digest(path), "files": files, "moves": moves,
               "requires": needs, "cli": direct_args(doc)}
    if step is not None:
        details["materialized_defaults"] = {"anharmonic.disp_step": step}
    write_json(output / "source.json", details)
    return details


def bindings(items):
    """Reject missing, repeated or ambiguous predecessor names before staging."""
    result = {}
    for item in items:
        job, _, name = item.partition("=")
        if not job or not name or job in result:
            raise ValueError(f"Expected a unique JOB=FILE binding, got {item!r}")
        source = Path(name).expanduser()
        if not source.is_file():
            raise FileNotFoundError(f"Missing structure for {job}: {source}")
        result[job] = source.resolve()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", help="Print the list when omitted")
    parser.add_argument("--out", type=Path, help="A new working directory")
    parser.add_argument("--resources", type=Path, help="External model directory")
    parser.add_argument("--bind", action="append", default=[], metavar="JOB=FILE")
    parser.add_argument("--filter", default="", help="Substring of the example ID")
    args = parser.parse_args()
    if not args.case:
        for name, _, doc, needs in cases():
            if args.filter.lower() in name.lower():
                print(name, selector(doc), ",".join(needs.values()) or "-", sep="\t")
        return
    if args.out is None:
        parser.error("Use --out with a new working directory")
    candidate = next((case for case in cases() if case[0] == args.case), None)
    if candidate is None:
        parser.error("Unknown example. Omit the name to list available cases.")
    try:
        binding = bindings(args.bind)
        ready = prepare(candidate, args.out.resolve(), binding, resources=args.resources)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Prepared {ready['operation']} in {args.out.resolve()}")
    print("Use separate runs. Choose canvas --run task.json or canvaspp task.in.")


if __name__ == "__main__":
    main()
