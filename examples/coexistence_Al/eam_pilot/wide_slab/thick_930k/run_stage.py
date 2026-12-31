"""Run the thicker 930 K slab and its gated 50 ps restart."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "continue_200ps"))
from run_200ps import POT_SHA, sha, thermo_line

ARCHIVED_BINARY = "48005fa1ba25696f0e5793a8a76d12c12a243496e0fd537bcfbdac902e12e215"
SEEDS = (372581, 824071, 635903, 472369)


def write_json(path, evidence):
    path.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")


def execute(binary, potential, deck, cwd, log, restart=None):
    args = [str(binary), "-log", "none", "-var", "pot", str(potential)]
    if restart is not None:
        args.extend(("-var", "restart_file", str(restart)))
    args.extend(("-in", str(deck)))
    start = time.monotonic()
    with (cwd / log).open("x") as output:
        subprocess.run(args, cwd=cwd, stdout=output, stderr=subprocess.STDOUT,
                       check=True)
    seconds = time.monotonic() - start
    print(f"{log} in {cwd.name}: {seconds:.3f} s", flush=True)
    return seconds


def run(root, stage):
    binary, potential = (Path(os.environ[n]).resolve() for n in ("LM", "POT"))
    executable_sha = sha(binary)
    potential_sha = sha(potential)
    if executable_sha != ARCHIVED_BINARY or potential_sha != POT_SHA:
        raise ValueError("LAMMPS or EAM file differs from the 200 ps archive")
    verify = HERE.parent / "continue_50ps/verify.in"
    decks = {
        name: sha(HERE / name) for name in (
            "prepare.in", "release_check.in", "initial_50ps.in", "resume_100ps.in",
        )
    }
    if stage == "prepare":
        root.mkdir()
        write_json(root / "run-manifest.json", dict(
            executable=str(binary), executable_sha256=executable_sha,
            potential=str(potential), potential_sha256=potential_sha,
            started_utc=datetime.now(timezone.utc).isoformat(),
            omp_threads=os.environ.get("OMP_NUM_THREADS"),
            preparation_seeds=SEEDS, deck_sha256=decks,
        ))
        prep = execute(binary, potential, HERE / "prepare.in", root, "prepare.log")
        release = root / "release-check"
        release.mkdir()
        check = execute(binary, potential, HERE / "release_check.in",
                        release, "release.log")
        write_json(root / "prepare-timing.json", dict(
            preparation_s=prep, release_readback_s=check,
            parent_sha256=sha(root / "parent.data"),
        ))
        return

    if stage == "first":
        preparation = json.loads((root / "prepare-timing.json").read_text())
        release = json.loads((root / "release-geometry.json").read_text())
        manifest = json.loads((root / "run-manifest.json").read_text())
        if (not release["accepted"] or manifest["deck_sha256"] != decks
                or release["parent_sha256"] != sha(root / "parent.data")):
            raise ValueError("The release geometry has not passed its check")
        first = root / "0-50ps"
        first.mkdir()
        first_time = execute(binary, potential, HERE / "initial_50ps.in",
                             first, "nph.log")
        restart = first / "final.restart"
        readback = execute(binary, potential, verify, first, "final.verify.log",
                           restart)
        if thermo_line(first / "nph.log", 25000) != thermo_line(
                first / "final.verify.log", 25000):
            raise ValueError("50 ps restart differs from endpoint")
        write_json(root / "first-timing.json", dict(
            preparation_s=preparation["preparation_s"],
            first_50_ps_s=first_time, readback_s=readback,
            restart_sha256=sha(restart),
        ))
        return

    gate = json.loads((root / "checkpoint-50ps.json").read_text())
    manifest = json.loads((root / "run-manifest.json").read_text())
    first = root / "0-50ps"
    restart = first / "final.restart"
    if (not gate["continue"] or gate["restart_sha256"] != sha(restart)
            or manifest["deck_sha256"] != decks):
        raise ValueError("Continuation requires a passing 50 ps checkpoint")
    second = root / "50-100ps"
    second.mkdir()
    readback = execute(binary, potential, verify, second, "start.verify.log",
                       restart)
    if thermo_line(first / "nph.log", 25000) != thermo_line(
            second / "start.verify.log", 25000):
        raise ValueError("50 ps start readback differs from checkpoint")
    second_time = execute(binary, potential, HERE / "resume_100ps.in",
                          second, "nph.log", restart)
    final_verify = execute(binary, potential, verify, second, "final.verify.log",
                           second / "final.restart")
    for log, step, expected in (
        ("start.verify.log", 25000, first / "nph.log"),
        ("final.verify.log", 50000, second / "nph.log"),
    ):
        if thermo_line(second / log, step) != thermo_line(expected, step):
            raise ValueError(f"Readback mismatch at step {step}")
    if thermo_line(second / "nph.log", 25000) != thermo_line(first / "nph.log", 25000):
        raise ValueError("Continuation step 25000 differs from first segment")
    timing = json.loads((root / "first-timing.json").read_text())
    timing.update(second_50_ps_s=second_time,
                  second_readbacks_s=readback + final_verify)
    write_json(root / "elapsed.json", timing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("stage", choices=("prepare", "first", "resume"))
    command = parser.parse_args()
    run(command.output.resolve(), command.stage)
