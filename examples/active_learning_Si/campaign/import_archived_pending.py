"""Fill the pending batch with the exact archived Si labels."""

import json
from pathlib import Path

from canvas.active_learning.campaign import _read_archive, _replay_labels
from canvas.active_learning.labeling import verify_dataset


def main():
    """Prepare only the current pending batch for the next campaign call."""
    here = Path(__file__).resolve().parent
    run = here / "campaign"
    state = json.loads((run / "campaign.json").read_text(encoding="utf-8"))
    if state["status"] != "waiting_for_labels":
        raise ValueError("Campaign is not waiting for labels.")
    destination = Path(state["pending_labels"]).resolve()
    if not destination.is_relative_to(run):
        raise ValueError("Pending batch must be inside this campaign directory.")
    manifest = verify_dataset(Path(state["dataset"]))
    archive, evidence = _read_archive(here / "reference/pool.extxyz",
                                      here / "archive.json", manifest, set())
    _replay_labels(destination.parent / "selection", archive, evidence,
                   manifest, destination)
    print(destination)


if __name__ == "__main__":
    main()
