"""Continue three archived LAMMPS NPH branches from 100 to 200 ps."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
POT_SHA = "6c9b9351a06ee7986ac54266485f5bc759c1f82f1fba5cfc860ad97caba163b5"
BRANCHES = ("900K", "930K", "960K")
FIRST_STEP = 50000
LAST_STEP = 100000


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def thermo_line(path, step):
    """Read a single data row at a specified step without rounding."""
    rows = [line.split() for line in path.read_text().splitlines()
            if re.match(rf"^\s*{step}\s+", line) and len(line.split()) == 11]
    if not rows or any(row != rows[0] for row in rows):
        raise ValueError(f"No unique thermodynamic row for {step} in {path}")
    return rows[0]


def run(parent, output):
    lm = Path(os.environ["LM"]).resolve()
    pot = Path(os.environ["POT"]).resolve()
    checks = json.loads((parent / "checksums.json").read_text())
    if sha(pot) != POT_SHA:
        raise ValueError("Unexpected EAM potential digest")
    if output.is_relative_to(parent):
        raise ValueError("Use a fresh directory outside the parent archive")
    output.mkdir()
    help_text = subprocess.check_output([str(lm), "-h"], text=True)
    if "22 Jul 2025 - Update 2" not in help_text:
        raise ValueError("Use the same LAMMPS build as the parent archive")
    (output / "lammps-help.txt").write_text(help_text)
    manifest = dict(
        executable=str(lm), executable_sha256=sha(lm), potential=str(pot),
        potential_sha256=sha(pot), inputs={}, host=platform.platform(),
        first_step=FIRST_STEP, last_step=LAST_STEP, timestep_fs=2,
        threads=os.environ.get("OMP_NUM_THREADS"),
        start_time_utc=datetime.now(timezone.utc).isoformat(),
        input_sha256=sha(HERE / "continue.in"),
    )
    verify = HERE.parent / "continue_50ps/verify.in"

    def args(source, deck):
        return [str(lm), "-log", "none", "-var", "pot", str(pot),
                "-var", "restart_file", str(source), "-in", str(deck)]

    for branch in BRANCHES:
        case = output / branch
        case.mkdir()
        source = parent / branch / "final.restart"
        checksum = sha(source)
        if checksum != checks[f"{branch}/final.restart"]:
            raise ValueError(f"Archived input digest mismatch: {branch}")
        manifest["inputs"][branch] = dict(path=str(source), sha256=checksum)
        preflight = case / "start.verify.log"
        with preflight.open("x") as log:
            subprocess.run(args(source, verify), cwd=case, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        if thermo_line(preflight, FIRST_STEP) != thermo_line(parent / branch / "nph.log", FIRST_STEP):
            raise ValueError(f"Archived seam does not reproduce: {branch}")
    (output / "run-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Three 100 ps run-0 seams matched exactly. Starting integration.", flush=True)

    def resume(branch):
        case = output / branch
        source = parent / branch / "final.restart"
        start = time.monotonic()
        with (case / "nph.log").open("x") as log:
            subprocess.run(args(source, HERE / "continue.in"), cwd=case, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        elapsed = time.monotonic() - start
        (case / "integration-seconds.txt").write_text(f"{elapsed:.9f}\n")
        print(f"{branch} integration completed in {elapsed:.2f} seconds", flush=True)
        return elapsed

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(BRANCHES)) as pool:
        times = dict(zip(BRANCHES, pool.map(resume, BRANCHES), strict=True))
    wall = time.monotonic() - start
    elapsed = dict(branch_integration_seconds=times, parallel_integration_wall_seconds=wall,
                   steps_per_branch=LAST_STEP - FIRST_STEP,
                   completed_time_utc=datetime.now(timezone.utc).isoformat())
    (output / "elapsed.json").write_text(json.dumps(elapsed, indent=2) + "\n")
    for branch in BRANCHES:
        case = output / branch
        readback = case / "final.verify.log"
        with readback.open("x") as log:
            subprocess.run(args(case / "final.restart", verify), cwd=case, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        if thermo_line(readback, LAST_STEP) != thermo_line(case / "nph.log", LAST_STEP):
            raise ValueError(f"Final restart readback differs: {branch}")
    print("Three 200 ps run-0 readbacks matched exactly.", flush=True)


if __name__ == "__main__":
    run(*(Path(arg).resolve() for arg in sys.argv[1:]))
