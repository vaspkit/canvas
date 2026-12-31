"""Local, immutable, content-addressed candidate records."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3

from canvas.database.schema import resolve_database_params
from canvas.workflow.artifacts import atomic_write, decode, digest, digest_file, encode


def formula_key(formula):
    from canvas.crystor.campaign import composition

    return json.dumps(composition(formula))


class MaterialDatabase:
    """Index one candidate per search and screening outcome."""

    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()

    def store(self, cell, row, request, identity, report, path):
        """Save a geometry and the generating task without serializing a calculator."""
        from canvas.workflow.candidates import geometry_digest

        backend = report["model"].get("potential_type", "geometry")
        model_id = digest([report["model"], report["files"]])
        item = dict(
            **row,
            model=backend,
            model_id=model_id,
            version=report["version"],
            source_hash=report["source_hash"],
            files=report["files"],
            pressure_gpa=report["pressure_gpa"],
            geometry_hash=geometry_digest(cell),
            search_id=identity,
            screen_settings=report["screen_settings"],
            report=str(path),
            structure=encode(cell),
            request=request,
        )
        key = digest(item)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS candidates(
                id TEXT PRIMARY KEY, formula TEXT, model TEXT, model_id TEXT,
                status TEXT, gap REAL, payload TEXT NOT NULL,
                created TEXT DEFAULT CURRENT_TIMESTAMP)""")
            db.execute(
                "CREATE INDEX IF NOT EXISTS by_formula ON candidates(formula,status)"
            )
            db.execute(
                """INSERT OR IGNORE INTO candidates
                (id,formula,model,model_id,status,gap,payload) VALUES(?,?,?,?,?,?,?)""",
                (
                    key,
                    formula_key(row["formula"]),
                    backend,
                    model_id,
                    row["status"],
                    row.get("above_hull_ev_atom"),
                    json.dumps(item, allow_nan=False),
                ),
            )
        return key

    def search(
        self,
        *,
        formula="",
        model="",
        status="",
        property_name="",
        max_hull_ev_atom=-1.0,
        record_id="",
    ):
        """Return small matching records without loading calculator instances."""
        terms = []
        args = []
        if formula:
            terms.append("formula=?")
            args.append(formula_key(formula))
        if model:
            terms.append("(model=? OR model_id=?)")
            args.extend([model, model])
        for key, value in [("status", status), ("id", record_id)]:
            if value:
                terms.append(key + "=?")
                args.append(value)
        if max_hull_ev_atom >= 0:
            terms.append("gap<=?")
            args.append(max_hull_ev_atom)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        query = "SELECT id,payload,created FROM candidates"
        if terms:
            query += " WHERE " + " AND ".join(terms)
        rows = []
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as db:
            for key, payload, created in db.execute(query + " ORDER BY id", args):
                item = json.loads(payload)
                if digest(item) != key:
                    raise ValueError("Corrupt material record.")
                if not record_id:
                    item.pop("structure")
                    item.pop("request")
                if (
                    property_name
                    and item.get(property_name) is None
                    and property_name not in item.get("checks", {})
                ):
                    continue
                rows.append(dict(item, record_id=key, created_utc=created))
        return rows

    def recover(self, record_id):
        """Check model and source hashes before reconstructing the generating run."""
        from canvas.crystor.campaign import code_digest
        from canvas.io.json_config import parse_json_config

        if not record_id:
            raise ValueError("Provide a material record_id.")
        rows = self.search(record_id=record_id)
        if not rows:
            raise KeyError(record_id)
        item = rows[0]
        for name, expected in item["files"].items():
            if digest_file(name) != expected:
                raise ValueError(f"Potential checksum mismatch: {name}")
        if item["source_hash"] != code_digest():
            raise ValueError("CANVAS implementation differs from the stored run.")
        task = item["request"]
        task["crystor"]["output_directory"] = f"replay_{record_id[:12]}"
        parse_json_config(task, base_dir=Path.cwd())
        return decode(item["structure"]), task


def run_database(params):
    """Publish matching records and optionally a separate replay manifest."""
    p = resolve_database_params(params)
    receipt_index = p.pop("receipt_index_file")
    filters = json.loads(p.pop("receipt_filters"))
    if receipt_index:
        from canvas.database.receipts import query_receipts

        prefix = p.pop("output_prefix")
        if p.pop("max_hull_ev_atom") != -1.0:
            raise ValueError("Hull filtering requires campaign database records")
        p.pop("database_file")
        for key, value in p.items():
            if value and key in filters and filters[key] != value:
                raise ValueError(f"Conflicting receipt filter {key}")
            if value:
                filters[key] = value
        results = query_receipts(receipt_index, **filters)
        output = dict(count=len(results), records=results)
        atomic_write(f"{prefix}_database.json", output)
        return output
    db = MaterialDatabase(p.pop("database_file"))
    prefix = p.pop("output_prefix")
    results = db.search(**p)
    if p["record_id"] and results:
        _, task = db.recover(p["record_id"])
        atomic_write(f"{prefix}_replay.json", task)
    output = dict(count=len(results), records=results)
    atomic_write(f"{prefix}_database.json", output)
    print(f"Matched {len(results)} material records.")
    return output
