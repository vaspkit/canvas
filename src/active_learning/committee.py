"""Load checksum-verified MACE committee artifacts."""

from pathlib import Path

from canvas.workflow.artifacts import digest_file
from canvas.workflow.schema import read_json


def verify_model_records(records, *, resolve=Path):
    """Check the deployed files and any trainable or calibration source files."""
    for record in records:
        if digest_file(resolve(record["model_path"])) != record["sha256"]:
            raise ValueError(f"Model checksum mismatch: {record['model_path']}")
        if "trainable_model_path" in record and (
            digest_file(resolve(record["trainable_model_path"])) != record["trainable_sha256"]
        ):
            raise ValueError(f"Trainable model checksum mismatch: {record['trainable_model_path']}")
        calibration = record.get("energy_calibration")
        if calibration and digest_file(resolve(calibration["source_model_path"])) != calibration["source_sha256"]:
            raise ValueError(f"Source model checksum mismatch: {calibration['source_model_path']}")


def read_accepted_committee(path, *, resolve=Path):
    """Read a published acceptance manifest and verify the deployed members."""
    path = Path(path).resolve()
    report = read_json(path)
    if (report.get("schema_version") != 1
            or report.get("accepted", path.name == "accepted_models.json") is not True):
        raise ValueError(f"Expected an accepted committee manifest: {path}")
    if not isinstance(report.get("dataset_type"), str) or not report["dataset_type"].strip():
        raise ValueError("Accepted committee requires a valid prediction head")
    records = report["models"]
    if (len(records) < 2 or len({row["sha256"] for row in records}) != len(records)
            or len({row["seed"] for row in records}) != len(records)):
        raise ValueError("An accepted committee requires distinct models and seeds")
    if report.get("inference_only") and resolve is Path:
        for record in records:
            filename = record["model_path"]
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise ValueError("Require flat names in portable inference packages")
            record["model_path"] = str(path.parent / filename)
    verify_model_records(records, resolve=resolve)
    return report

def package_committee(path, folder):
    """Publish an inference-only snapshot with relative paths after acceptance."""
    from shutil import copyfile
    from tempfile import TemporaryDirectory

    from canvas.io.json_files import atomic_write

    source = read_accepted_committee(path)
    sha = digest_file(path)
    directory = folder / ("inference-" + sha)
    name = "accepted_models.json"
    models = [
        dict(seed=m["seed"], sha256=m["sha256"], model_path=f"member-{i}.model")
        for i, m in enumerate(source["models"])
    ]
    manifest = dict(schema_version=1, accepted=True, dataset_type=source["dataset_type"],
                    models=models, inference_only=True, source_sha256=sha)
    if not directory.exists():
        with TemporaryDirectory(dir=folder) as staging:
            root = Path(staging)
            for m, row in zip(source["models"], models):
                copyfile(m["model_path"], root / row["model_path"])
            verify_model_records(models, resolve=lambda p: root / p)
            atomic_write(root / name, manifest)
            root.rename(directory)
    if read_json(directory / name) != manifest:
        raise ValueError("Changed inference snapshot")
    verify_model_records(models, resolve=lambda p: directory / p)
    return dict(path=str(directory/name), sha256=digest_file(directory/name))
