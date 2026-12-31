"""Continue the sole enthalpy-matched Al branch from 50 ps to 200 ps."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "thick_930k"))
from run_stage import execute, sha, thermo_line, write_json

SOURCE = "eam-al-matched-enthalpy-50ps-20261221"
START = 25000
END = 100000
ATOMS = 2880


def run(out, archive):
    source = archive / SOURCE
    past = source / "25-50ps"
    hashes = json.loads((source / "checksums.json").read_text())
    receipt = json.loads((source / "run-manifest.json").read_text())
    lm, pot = (Path(os.environ[name]).resolve() for name in ("LM", "POT"))
    assert sha(lm) == receipt["executable_sha256"]
    assert sha(pot) == receipt["potential_sha256"]
    assert os.environ["OMP_NUM_THREADS"] == receipt["omp_threads"]
    for name in ("final.restart", "nph.dump", "nph.log"):
        assert sha(past / name) == hashes[f"25-50ps/{name}"]
    assert not out.is_relative_to(source)
    continuation = HERE / "continue.in"
    original_deck = HERE.parent / "thickness_200ps/continue.in"
    assert continuation.read_bytes() == original_deck.read_bytes()
    verify = HERE.parent / "continue_50ps/verify.in"
    out.mkdir()
    case = out / "50-200ps"
    case.mkdir()
    restart = past / "final.restart"
    write_json(out / "run-manifest.json", dict(
        source_checkpoint=str(restart), checkpoint_sha256=sha(restart),
        executable_sha256=sha(lm), potential_sha256=sha(pot),
        continue_deck_sha256=sha(continuation), verify_deck_sha256=sha(verify),
        started_utc=datetime.now(timezone.utc).isoformat(),
        first_step=START, final_step=END, timestep_fs=2,
        omp_threads=os.environ["OMP_NUM_THREADS"],
    ))
    read_start = execute(lm, pot, verify, case, "start.verify.log", restart)
    assert thermo_line(case / "start.verify.log", START) == thermo_line(
        past / "nph.log", START
    )
    elapsed = execute(lm, pot, continuation, case, "nph.log", restart)
    read_end = execute(lm, pot, verify, case, "final.verify.log", case / "final.restart")
    assert thermo_line(case / "nph.log", START) == thermo_line(past / "nph.log", START)
    assert thermo_line(case / "final.verify.log", END) == thermo_line(case / "nph.log", END)
    write_json(out / "elapsed.json", dict(
        integration_s=elapsed, start_readback_s=read_start, end_readback_s=read_end,
        added_steps=END-START, finished_utc=datetime.now(timezone.utc).isoformat(),
    ))


if __name__ == "__main__":
    run(*(Path(s).resolve() for s in sys.argv[1:]))
