"""Continue both archived Al slab sizes from 100 to 200 ps."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "thick_930k"))
from run_stage import execute, sha, thermo_line, write_json

SOURCES = {
    "thin": "eam-al-independent-930k-20261220",
    "thick": "eam-al-thick-930k-20261220",
}
FIRST_STEP = 50000
LAST_STEP = 100000


def run(archive, output):
    lm, pot = (Path(os.environ[name]).resolve() for name in ("LM", "POT"))
    deck = HERE / "continue.in"
    verify = HERE.parent / "continue_50ps/verify.in"
    inputs = {}
    for label, folder in SOURCES.items():
        source = archive / folder
        signature = json.loads((source / "run-manifest.json").read_text())
        assert sha(lm) == signature["executable_sha256"]
        assert sha(pot) == signature["potential_sha256"]
        assert os.environ["OMP_NUM_THREADS"] == signature["omp_threads"]
        assert not output.is_relative_to(source)
        artifacts = json.loads((source / "checksums.json").read_text())
        for name in ("50-100ps/final.restart", "50-100ps/nph.log",
                     "50-100ps/nph.dump", "summary.json"):
            assert sha(source / name) == artifacts[name], name
        inputs[label] = dict(archive=str(source),
                             restart_sha256=artifacts["50-100ps/final.restart"])

    output.mkdir()
    write_json(output / "run-manifest.json", dict(
        sources=inputs, executable_sha256=sha(lm), potential_sha256=sha(pot),
        production_deck_sha256=sha(deck), verify_deck_sha256=sha(verify),
        started_utc=datetime.now(timezone.utc).isoformat(),
        omp_threads=os.environ["OMP_NUM_THREADS"], first_step=FIRST_STEP,
        last_step=LAST_STEP, timestep_fs=2,
    ))
    for label, folder in SOURCES.items():
        case = output / label
        case.mkdir()
        original = archive / folder / "50-100ps"
        execute(lm, pot, verify, case, "start.verify.log", original / "final.restart")
        assert thermo_line(case / "start.verify.log", FIRST_STEP) == thermo_line(
            original / "nph.log", FIRST_STEP
        )

    def integrate(item):
        label, folder = item
        case = output / label
        restart = archive / folder / "50-100ps/final.restart"
        elapsed = execute(lm, pot, deck, case, "nph.log", restart)
        (case / "integration-seconds.txt").write_text(f"{elapsed:.9f}\n")
        assert thermo_line(case / "nph.log", FIRST_STEP) == thermo_line(
            case / "start.verify.log", FIRST_STEP
        )
        execute(lm, pot, verify, case, "final.verify.log", case / "final.restart")
        assert thermo_line(case / "nph.log", LAST_STEP) == thermo_line(
            case / "final.verify.log", LAST_STEP
        )
        return label, elapsed

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(SOURCES)) as pool:
        results = dict(pool.map(integrate, SOURCES.items()))
    write_json(output / "elapsed.json", dict(
        branch_integration_seconds=results, pair_wall_seconds=time.monotonic()-started,
        steps_per_branch=LAST_STEP-FIRST_STEP,
        finished_utc=datetime.now(timezone.utc).isoformat(),
    ))


if __name__ == "__main__":
    run(*(Path(arg).resolve() for arg in sys.argv[1:]))
