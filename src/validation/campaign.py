"""Cross-module comparisons with explicit observable-specific tolerances."""

from collections import Counter

import numpy as np

from canvas.database.campaign import verification_report
from canvas.workflow.campaign import _execute, verified_records
from canvas.workflow.checkpoint import source_digest

from .dynamics import REFERENCES, check_tolerances, compare_result


def _limits(tolerances):
    """Validate the whole tolerance declaration before any analysis starts."""
    if not isinstance(tolerances, dict):
        raise ValueError("Provide tolerances keyed by analysis tool")
    for name, bounds in tolerances.items():
        if not isinstance(bounds, dict) or set(bounds) != {"atol", "rtol"}:
            raise ValueError(f"{name}: provide both atol and rtol")
        check_tolerances(**bounds)


def _check(job, records, tolerances):
    """Distinguish an unsuccessful calculation from a numerical mismatch."""
    name = job["tool"]
    row = dict(job, execution=job["status"])
    if job["status"] not in ("completed", "reused", "archived", "unchecked"):
        return row
    if name not in REFERENCES:
        return dict(row, status="unsupported", reason="No registered reference")
    if name not in tolerances:
        return dict(row, status="missing_tolerance",
                    reason=f"Set tolerances.{name}.atol and rtol before comparison")
    record = records[job["key"]]
    identity = record["identity"]
    try:
        check = compare_result(
            name, identity["parameters"], record["result"], **tolerances[name],
        )
    except (ValueError, TypeError, ArithmeticError, KeyError, IndexError,
            StopIteration, AttributeError, np.linalg.LinAlgError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
        return dict(row, status="comparison_error", reason=reason)
    return dict(row, status="passed" if check["passed"] else "outside_tolerance",
                **check)


def _saved_jobs(campaign, records):
    """Check job references before replaying a complete run_campaign receipt."""
    jobs = campaign.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("Expected the nonempty jobs list from run_campaign")
    for index, job in enumerate(jobs):
        if (not isinstance(job, dict) or job.get("index") != index
                or not isinstance(job.get("tool"), str)
                or job.get("status") not in ("completed", "reused", "failed",
                                            "deferred", "invalid", "planned")):
            raise ValueError(f"Invalid campaign job at index {index}")
        if job["status"] in ("completed", "reused"):
            record = records.get(job.get("key"))
            if not record or record["identity"]["tool"] != job["tool"]:
                raise ValueError(f"No matching archive result for job {index}")
    return jobs


def verify_campaign(tolerances, *, requests=None, archive=None, budget=None,
                    campaign=None):
    """Compare registered observables and report every requested or saved row.

    Give {tool: {atol, rtol}} in each observable's units and dimensionless
    relative terms. With requests, reuse only complete matching identities
    and budget new analysis attempts. Supply the run_campaign result as
    campaign to retain failed and deferred jobs, or just archive to replay
    saved records in key order. Neither runs a producer. Incomplete coverage
    is never success. A corrupt archive stops the entire batch.
    """
    _limits(tolerances)
    if campaign is not None:
        if (not isinstance(campaign, dict) or requests is not None
                or archive is not None or budget is not None):
            raise ValueError("Pass campaign alone with tolerances to replay all jobs")
        archive = campaign.get("archive")
        records = verified_records(archive)
        jobs = _saved_jobs(campaign, records)
        scope, attempts = "campaign_jobs", 0
    elif requests is None:
        if not isinstance(archive, dict) or budget is not None:
            raise ValueError("Supply requests, or an archive without a budget")
        records = verified_records(archive)
        if not records:
            raise ValueError("No saved records to verify")
        jobs = [dict(index=i, key=key, tool=records[key]["identity"]["tool"],
                     status="archived", executed=False)
                for i, key in enumerate(sorted(records))]
        scope, attempts = "archive_records", 0
    else:
        run = _execute(requests, archive, budget, False,
                       eligible=REFERENCES.keys() & tolerances.keys())
        jobs, archive = run["jobs"], run["archive"]
        records = archive["records"]
        scope, attempts = "requested_jobs", run["attempts"]

    rows = [_check(job, records, tolerances) for job in jobs]
    counts = dict(Counter(row["status"] for row in rows))
    verifier = source_digest()
    return dict(
        scope=scope, attempts=attempts, total=len(rows), counts=counts,
        passed=counts.get("passed", 0) == len(rows), checks=rows, archive=archive,
        verifier_source_sha256=verifier,
        markdown=verification_report(rows, archive, scope, verifier),
    )
