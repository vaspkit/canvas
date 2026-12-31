"""Conservative offline comparison of recorded scientific asset identities."""

import re
from hashlib import sha256
from pathlib import Path


def compare_asset(previous, current, path):
    """Check trusted local evidence before reuse, ignoring presentation settings.

    Supply the complete scientific parameter digest for this specific stage.
    Approval here does not grant a worker permission to read or run anything.
    """
    reasons = []
    for key in (
        "kind",
        "structure_sha256",
        "pbc",
        "model_sha256",
        "head",
        "dtype",
        "parameters_sha256",
        "algorithm",
    ):
        if key not in previous or key not in current or previous[key] is None:
            reasons.append(key + "_missing")
        elif previous[key] != current[key]:
            reasons.append(key + "_changed")
        elif key.endswith("_sha256") and not re.fullmatch(
            "[0-9a-f]{64}", str(previous[key])
        ):
            reasons.append(key + "_invalid")
    if current.get("artifact_sha256", previous.get("artifact_sha256")) != previous.get(
        "artifact_sha256"
    ):
        reasons.append("requested_artifact_changed")
    try:
        digest = sha256()
        with Path(path).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != previous.get("artifact_sha256"):
            reasons.append("artifact_changed")
    except OSError:
        reasons.append("artifact_unavailable")
    return dict(
        eligible=not reasons,
        reasons=reasons,
        decision="reuse" if not reasons else "review",
    )
