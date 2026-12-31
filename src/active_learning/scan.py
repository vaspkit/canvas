"""Isolate a complete property scan from all previous model versions."""

from pathlib import Path
import subprocess
import sys

from canvas.io.json_files import atomic_write, read_json
from canvas.validation.monitor import RiskPause


def run_scan(task, params, files, committee, folder):
    """Start from the initial structure even after a partial older scan.

    A fresh working directory isolates relative IFC caches, checkpoints and
    intermediate curves. The numerical controller always owns the solver.
    """
    from .committee import read_accepted_committee

    model = read_accepted_committee(committee)["models"][0]
    policy = dict(params, risk_action="pause", risk_interval=1,
                  risk_committee=str(committee.resolve()), output_prefix="out",
                  auto_plot=False)
    for key in ("risk_reference", "risk_site_labels", "risk_site_groups"):
        if key in files:
            policy[key] = str(files[key].resolve())
    payload = dict(task=task, params=policy, initial=str(files["initial"]),
                   driver_sha256=model["sha256"])
    atomic_write(folder / "scan.json", payload)
    with (folder / "scan.log").open("w") as log:
        subprocess.run(
            [sys.executable, "-IBm", "canvas.active_learning.scan"],
            cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    status = read_json(folder / "scan_status.json")
    if status["driver_sha256"] != model["sha256"]:
        raise ValueError("Changed scan driver")
    if status["status"] == "paused":
        raise RiskPause("Scan paused before the flagged evaluation")
    return status


def _execute():
    from canvas.core.structure import read_extxyz
    from canvas.io.risk import SCREENED_SCANS

    from .committee import read_accepted_committee
    from .engine import _load_model

    cfg = read_json(Path("scan.json"))
    if cfg["task"] not in SCREENED_SCANS:
        raise ValueError("Expected a supported property scan")
    params = cfg["params"]
    report = read_accepted_committee(params["risk_committee"])
    member = report["models"][0]
    if member["sha256"] != cfg["driver_sha256"]:
        raise ValueError("Scan model changed before launch")
    model = _load_model(member["model_path"], dataset_type=report["dataset_type"],
                        device="cpu", dtype="float64")
    cell = read_extxyz(cfg["initial"])
    try:
        result = cell.calculate.setup(potential=model).run(cfg["task"], **params)
    except RiskPause:
        status = "paused"
    else:
        converged = getattr(result, "is_converged", getattr(result, "converged", None))
        status = "not_converged" if converged is not None and not converged else "completed"
    atomic_write(Path("scan_status.json"), dict(status=status,
                                               driver_sha256=member["sha256"]))


if __name__ == "__main__":
    _execute()
