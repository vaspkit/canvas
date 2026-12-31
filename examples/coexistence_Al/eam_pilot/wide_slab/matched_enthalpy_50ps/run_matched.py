"""Replay the thin Al 0 ps configuration with the prescribed velocity scale."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "thick_930k"))
from run_stage import execute, sha, thermo_line, write_json

THIN = "eam-al-independent-930k-20261220"
THICK = "eam-al-thick-930k-20261220"
SCALE = 1.0014867
ATOMS = 2880
MID_STEP = 12500
FINAL_STEP = 25000


def scaled_structure(source, output):
    """Copy the coordinate header verbatim and scale exactly one velocity table."""
    lines = source.read_text().splitlines(keepends=True)
    section = next(i for i, line in enumerate(lines) if line.strip() == "Velocities")
    ids = []
    for i in range(section + 1, len(lines)):
        fields = lines[i].split()
        if not fields:
            continue
        assert len(fields) == 4
        ids.append(int(fields[0]))
        speed = [float(value) * SCALE for value in fields[1:]]
        lines[i] = f"{fields[0]} " + " ".join(format(v, ".17g") for v in speed) + "\n"
    assert sorted(ids) == list(range(1, ATOMS + 1))
    output.write_text("".join(lines))


def first(root, archive, lm, pot, decks):
    thin, thick = archive / THIN, archive / THICK
    original = thin / "0-50ps/initial.data"
    digest = sha(original)
    assert digest == json.loads((thin / "checksums.json").read_text())[
        "0-50ps/initial.data"
    ]
    low = [float(v) for v in thermo_line(thin / "0-50ps/nph.log", 0)]
    high = [float(v) for v in thermo_line(thick / "0-50ps/nph.log", 0)]
    assert low[1] == high[1] == 930.0
    root.mkdir()
    scaled_structure(original, root / "matched.data")
    write_json(root / "run-manifest.json", dict(
        executable_sha256=sha(lm), potential_sha256=sha(pot), decks=decks,
        source_sha256=digest, modified_sha256=sha(root / "matched.data"),
        velocity_multiplier=SCALE, source=str(original),
        start_utc=datetime.now(timezone.utc).isoformat(),
        omp_threads=os.environ["OMP_NUM_THREADS"],
    ))
    release = root / "release"
    release.mkdir()
    preflight = execute(lm, pot, HERE / "release.in", release, "release.log")
    row = [float(v) for v in thermo_line(release / "release.log", 0)]
    target = high[3] / 4320 * 1000
    match = row[3] / ATOMS * 1000
    assert row[2] == low[2] and row[8:10] == low[8:10]
    assert abs(row[1] - low[1] * SCALE**2) < 1e-6
    assert abs(match - target) < 1e-6
    assert row[3] == row[10]
    write_json(root / "release.json", dict(
        archived_thin_K=low[1], matched_K=row[1],
        archived_thin_H_meV_atom=low[3] / ATOMS * 1000,
        archived_thick_H_meV_atom=target, matched_H_meV_atom=match,
        target_error_meV_atom=match-target, preflight_s=preflight,
    ))
    case = root / "0-25ps"
    case.mkdir()
    seconds = execute(lm, pot, HERE / "first_25ps.in", case, "nph.log")
    verify = HERE.parent / "continue_50ps/verify.in"
    assert thermo_line(case / "nph.log", 0) == thermo_line(release / "release.log", 0)
    readback = execute(lm, pot, verify, case, "final.verify.log", case / "final.restart")
    assert thermo_line(case / "nph.log", MID_STEP) == thermo_line(
        case / "final.verify.log", MID_STEP
    )
    write_json(root / "first-timing.json", dict(
        first_25ps_s=seconds, first_readback_s=readback,
        checkpoint_sha256=sha(case / "final.restart"),
    ))


def resume(root, lm, pot, decks):
    case = root / "0-25ps"
    gate = json.loads((root / "checkpoint-25ps.json").read_text())
    stamp = json.loads((root / "run-manifest.json").read_text())
    timing = json.loads((root / "first-timing.json").read_text())
    restart = case / "final.restart"
    assert gate["accepted"] and sha(restart) == gate["restart_sha256"]
    assert decks == stamp["decks"]
    continuation = root / "25-50ps"
    continuation.mkdir()
    verify = HERE.parent / "continue_50ps/verify.in"
    clock = time.monotonic()
    execute(lm, pot, verify, continuation, "start.verify.log", restart)
    assert thermo_line(continuation / "start.verify.log", MID_STEP) == thermo_line(
        case / "nph.log", MID_STEP
    )
    timing["second_25ps_s"] = execute(lm, pot, HERE / "resume_50ps.in",
                                      continuation, "nph.log", restart)
    execute(lm, pot, verify, continuation, "final.verify.log",
            continuation / "final.restart")
    assert thermo_line(continuation / "nph.log", FINAL_STEP) == thermo_line(
        continuation / "final.verify.log", FINAL_STEP
    )
    timing["second_stage_with_readbacks_s"] = time.monotonic() - clock
    write_json(root / "elapsed.json", timing)


def run(root, archive, stage):
    lm, pot = (Path(os.environ[k]).resolve() for k in ("LM", "POT"))
    source = json.loads((archive / THIN / "run-manifest.json").read_text())
    assert sha(lm) == source["executable_sha256"]
    assert sha(pot) == source["potential_sha256"]
    assert os.environ["OMP_NUM_THREADS"] == source["omp_threads"]
    decks = {name: sha(HERE / name) for name in
             ("release.in", "first_25ps.in", "resume_50ps.in")}
    if stage == "first":
        first(root, archive, lm, pot, decks)
    else:
        resume(root, lm, pot, decks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("stage", choices=("first", "resume"))
    args = parser.parse_args()
    run(args.output.resolve(), args.archive.resolve(), args.stage)
