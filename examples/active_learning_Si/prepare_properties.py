"""Prepare two unlabelled candidates and a disjoint three-frame Si contrast."""

import json
from pathlib import Path
import shutil

from canvas.active_learning.labeling import read_reference
from canvas.core.structure import write_extxyz

base = Path(__file__).resolve().parents[2] / "benchmark/active-cycle-r2/si"
if not (base / "calibrated.json").is_file():
    raise FileNotFoundError(f"Missing archived Si committee under {base}")
if any(Path.cwd().iterdir()):
    raise FileExistsError("Run the preparation script from an empty directory")
shutil.copytree(base / "start", "start")
data = json.loads((base / "calibrated.json").read_text())
data["dataset_manifest"] = str(Path("start/dataset.json").resolve())
for member in data["models"]:
    for obj, key in (
        (member, "model_path"),
        (member, "trainable_model_path"),
        (member["energy_calibration"], "source_model_path"),
    ):
        old = Path(obj[key])
        path = Path(f"{member['seed']}_{old.name}").resolve()
        shutil.copyfile(base / Path(*old.parts[old.parts.index("si") + 1 :]), path)
        obj[key] = str(path)
Path("accepted.json").write_text(json.dumps(data, indent=2))
for name in ("archive.extxyz", "archive.json"):
    shutil.copyfile(base / name, name)
refs = read_reference("archive.extxyz")
write_extxyz("pool.extxyz", [r.structure for r in refs[:2]])
energies = [r.energy for r in refs[2:]]
frames = []
for r in refs[2:]:
    s = r.structure
    frames.append(
        dict(
            lattice=s.lattice.tolist(),
            elements=list(s.elements),
            positions=s.cartesian_coords.tolist(),
            pbc=list(map(bool, s.pbc)),
        )
    )
gate = dict(
    name="Si-displacement",
    property="barrier",
    unit="eV",
    frames=frames,
    source="VASP-pool-02-04",
    reference=[max(energies) - energies[i] for i in (0, -1)],
    limit=0.5,
    max_increase=0.01,
)
s = refs[0].structure
target = dict(
    name="Si-volume",
    property="eos",
    unit="eV/atom",
    scale=0.01,
    frames=[dict(frames[0], positions=s.cartesian_coords.tolist())],
    options=dict(volume_ratios=[0.97, 1.0, 1.03]),
)
task = json.loads((base / "task.json").read_text())
cfg = task["parameters"]["settings"]
for key in ("risk_files", "sampling"):
    del cfg[key]
cfg.update(initial_committee="accepted.json", max_rounds=1, label_budget=1)
cfg["training"]["property_gate"] = dict(probes=[gate], stop_on_pass=True)
cfg["selection"].update(
    trajectories=["pool.extxyz"],
    frame_stride=1,
    property_acquisition=dict(noise=dict(force=0.1, energy=0.01), probes=[target]),
)
Path("task.json").write_text(json.dumps(task, indent=2))
