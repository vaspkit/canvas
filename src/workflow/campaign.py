"""Portable batches of registered, in-memory analysis requests."""

from itertools import product
from math import prod
import os
import platform

import numpy as np
import scipy

from .artifacts import digest
from .checkpoint import source_digest


def _environment():
    import canvas

    return dict(canvas=canvas.__version__, python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__,
                machine=platform.machine(), system=platform.system(),
                threads={k: os.environ.get(k) for k in
                         ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
                source_sha256=source_digest())


def verified_records(archive):
    """Reject accidental input, output and index changes before any reuse."""
    if (not isinstance(archive, dict) or archive.get("version") != 1
            or not isinstance(archive.get("records"), dict)):
        raise ValueError("Use a v1 campaign archive")
    rows = archive["records"]
    if archive.get("sha256") != digest(rows):
        raise ValueError("Campaign archive digest mismatch")
    for key, row in rows.items():
        if (not isinstance(row, dict) or not isinstance(row.get("identity"), dict)
                or not isinstance(row["identity"].get("tool"), str)
                or not isinstance(row["identity"].get("parameters"), dict)
                or "result" not in row or digest(row["identity"]) != key
                or digest(row["result"]) != row.get("result_sha256")):
            raise ValueError("Record identity or result mismatch")
    return rows.copy()


def _expand(requests):
    if not isinstance(requests, list) or not requests:
        raise ValueError("A campaign requires at least one request")
    count = 0
    for item in requests:
        if not isinstance(item, dict) or set(item)-{
            "tool", "payload", "grid", "conditions", "structure_id", "model_sha256",
            "head", "evidence",
        }:
            raise ValueError("Unknown campaign field")
        axes = item.get("grid", {})
        data = item.get("payload")
        if (not isinstance(axes, dict) or not isinstance(data, dict)
                or not isinstance(item.get("tool"), str)
                or not isinstance(item.get("conditions", {}), dict)
                or set(axes).intersection(data)
                or any(not isinstance(v, list) or not v for v in axes.values())):
            raise ValueError("Use nonempty grid axes distinct from fixed payload fields")
        count += prod(map(len, axes.values()))
        if count > 10000:
            raise ValueError("At most 10000 expanded jobs per batch")
        for combo in product(*[axes[k] for k in sorted(axes)]):
            yield item, {**data, **dict(zip(sorted(axes), combo))}


def run_campaign(requests, *, archive=None, budget=None, plan_only=False):
    """Expand, bind, execute and checkpoint small analysis jobs in input order.

    Archive keys include fully bound parameters (including seeds), environment
    and source. Failures have no cache entry. Resume by feeding the returned
    archive back; an execution budget counts attempts, never cache hits.
    """
    return _execute(requests, archive, budget, plan_only)


def _execute(requests, archive, budget, plan_only, eligible=None):
    """Restrict verification to tools with a reference and declared limits."""
    from canvas.analysis_tools import analyze, tools

    if type(plan_only) is not bool or (budget is not None and (
            type(budget) is not int or budget < 0)):
        raise ValueError("Specify a boolean preflight and a nonnegative job budget")
    rows = {} if archive is None else verified_records(archive)
    allowed = set(tools()) - {"run_campaign", "verify_campaign"}
    env = _environment()
    log = []
    attempts = 0
    for job, data in _expand(requests):
        tool = job["tool"]
        event = dict(index=len(log), tool=tool, status="invalid", executed=False)
        log.append(event)
        try:
            if tool not in allowed:
                raise ValueError("Choose a registered analysis other than run_campaign")
            # A verification wrapper must not bypass the one-job budget
            # by spawning a sub-campaign. Check nested receipts via replay.
            if tool == "cross_verify" and data.get("tool") in (
                    "run_campaign", "verify_campaign", "cross_verify"):
                raise ValueError("Replay nested verification receipts via archive")
            if eligible is not None and tool not in eligible:
                event.update(status="unchecked")
                continue
            bound = analyze(tool, data, check=True)["settings"]["effective"]
            model = job.get("model_sha256")
            if "lj" in bound:
                actual = digest(bound["lj"])
                if model is not None and model != actual:
                    raise ValueError("Declared and actual LJ digests differ")
                model = actual
            if model is not None and (not isinstance(model, str) or len(model) != 64
                                      or any(c not in "0123456789abcdef" for c in model)):
                raise ValueError("Use lowercase SHA-256 for declared model provenance")
            identity = dict(tool=tool, parameters=bound, environment=env,
                            structure_id=job.get("structure_id"),
                            structure_sha256=digest(bound["structure"])
                            if "structure" in bound else None,
                            conditions=job.get("conditions", {}), model_sha256=model,
                            head=job.get("head"), evidence=job.get("evidence"))
            key = digest(identity)
            event.update(key=key)
            if plan_only:
                event.update(status="planned", parameters=bound, cached=key in rows)
            elif key in rows:
                event.update(status="reused")
            elif budget is not None and attempts >= budget:
                event.update(status="deferred", reason="budget")
            else:
                attempts += 1
                event.update(executed=True)
                result = analyze(tool, data)["result"]
                rows[key] = dict(identity=identity, result=result,
                                 result_sha256=digest(result))
                event.update(status="completed")
        except (ValueError, TypeError, ArithmeticError, RuntimeError, KeyError,
                IndexError, np.linalg.LinAlgError) as exc:
            event.update(status="failed" if event["executed"] else "invalid",
                         reason=f"{type(exc).__name__}: {exc}")
    return dict(jobs=log, attempts=attempts,
                archive=dict(version=1, records=rows, sha256=digest(rows)))
