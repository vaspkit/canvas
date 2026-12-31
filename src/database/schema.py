"""Read-only selection of local material results."""

import math

from canvas.io.schema import ParamSpec

TASK_NAME = "database"
TASK_DESCRIPTION = "Query stored material candidates and recover their input"
TASK_ALIASES = ()
DATABASE_SPECS = [
    ParamSpec(
        k,
        v,
        type(v),
        section="DATABASE",
        is_path=k in {"database_file", "output_prefix"},
        description=help_text,
    )
    for k, v, help_text in [
        ("database_file", "materials.sqlite", "Existing campaign database."),
        ("formula", "", "Reduced composition, independent of element order."),
        ("model", "", "Potential name or model identity."),
        ("status", "", "Recorded candidate disposition."),
        ("property_name", "", "Require a named observable or stage."),
        (
            "max_hull_ev_atom",
            -1.0,
            "Maximum sampled hull distance. -1 disables filtering.",
        ),
        ("record_id", "", "Return one exact snapshot and its launch input."),
        ("output_prefix", "materials", "Output stem for the query result."),
    ]
]


DATABASE_SPECS.extend([
    ParamSpec("receipt_index_file", None, str, section="DATABASE", is_path=True,
              description="Portable read-only receipt manifest instead of SQLite."),
    ParamSpec("receipt_filters", "{}", str, section="DATABASE",
              description="Additional JSON conditions on indexed outputs."),
])


def resolve_database_params(params=None):
    values = {s.name: (params or {}).get(s.name, s.default) for s in DATABASE_SPECS}
    import json

    filters = json.loads(values["receipt_filters"])
    if not isinstance(filters, dict):
        raise ValueError("receipt_filters must be a JSON object")
    if filters and not values["receipt_index_file"]:
        raise ValueError("receipt_filters requires receipt_index_file")
    threshold = values["max_hull_ev_atom"]
    if not math.isfinite(threshold) or (threshold < 0 and threshold != -1):
        raise ValueError("Set a nonnegative hull limit or -1.")
    return values
