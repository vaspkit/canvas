"""Build a method-matched starter committee using only the old geometries."""

from itertools import islice
from pathlib import Path

from canvas.active_learning.labeling import (
    _write_reference,
    read_reference,
    structure_from_frame,
)
from canvas.active_learning.training import train_committee
from canvas.active_learning.vasp import label_selected
from canvas.core.structure import ExtXYZWriter
from canvas.io.extxyz import read_frames
from canvas.io.json_files import atomic_write, digest_file, read_json


def main():
    """Recompute all reference splits with the chosen installation of VASP."""
    config = read_json(Path("task.json"))["parameters"]["settings"]
    source = Path("../active_learning_Si/campaign")
    selection = Path("seed_selection")
    selection.mkdir(exist_ok=True)
    inputs = selection / "candidates.extxyz"
    splits = {}
    ids = []
    with ExtXYZWriter(inputs) as writer:
        for split in ("train", "validation", "test"):
            frames = list(read_frames(source / "bootstrap" / f"{split}.extxyz"))
            splits[split] = len(frames)
            for index, frame in enumerate(frames):
                key = f"{split}-{index}"
                ids.append({"candidate_id": key})
                writer.write_frame(structure_from_frame(frame), candidate_id=key)
    atomic_write(
        selection / "selection.json",
        {
            "schema_version": 1,
            "selected": ids,
            "candidates_sha256": digest_file(inputs),
        },
    )
    with ExtXYZWriter(Path("pool.extxyz")) as writer:
        for frame in read_frames(source / "reference/pool.extxyz"):
            writer.write_frame(structure_from_frame(frame))
    labels = label_selected(selection, config["vasp"], "seed_labels", resume=True)
    references = iter(read_reference(labels))
    dataset = Path("bootstrap")
    dataset.mkdir(exist_ok=True)
    files = {}
    for split, count in splits.items():
        target = dataset / f"{split}.extxyz"
        _write_reference(target, list(islice(references, count)))
        files[split] = digest_file(target)
    source_info = read_json(labels.parent / "provenance.json")
    atomic_write(
        dataset / "dataset.json",
        {
            "schema_version": 1,
            "reference_method": source_info["reference_method"],
            "files": files,
            "units": source_info["units"],
            "require_stress": False,
        },
    )
    training = dict(config["training"])
    training.pop("max_regression_fraction")
    result = train_committee(dataset, "initial", training)
    if not result["accepted"]:
        raise RuntimeError("Starter committee failed validation")


if __name__ == "__main__":
    main()
