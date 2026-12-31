"""Property-aware native Extended XYZ parsing shared by structures and training."""

import base64
from contextlib import nullcontext
import json
from pathlib import Path
import re

import numpy as np

HEADER = re.compile(
    r"""([A-Za-z_]\w*)\s*=\s*("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s]+)"""
)


def parse_pbc(text, location):
    """Validate three periodic flags with the same grammar for every reader."""
    words = text.lower().split()
    if len(words) != 3 or any(
        w not in ("t", "f", "true", "false", "1", "0") for w in words
    ):
        raise ValueError(f"{location}: Malformed ExtXYZ PBC flags {text!r}")
    return tuple(w in ("t", "true", "1") for w in words)


def read_frames(filename):
    """Yield validated frame dictionaries without inventing missing labels."""
    source = (nullcontext(filename) if hasattr(filename, "readline")
              else Path(filename).expanduser().open(encoding="utf-8"))
    with source as stream:
        while True:
            line = stream.readline()
            if not line:
                return
            if not line.strip():
                continue
            count = int(line)
            if count < 1:
                raise ValueError("ExtXYZ frames must contain atoms")
            header = stream.readline()
            if not header:
                raise ValueError("Truncated ExtXYZ header")
            info = {}
            for key, value in HEADER.findall(header):
                value = value[1:-1] if value.startswith(('"', "'")) else value
                info[key] = value
            lattice_text = info.pop("Lattice", info.pop("lattice", None))
            lattice = (
                np.eye(3) * 30
                if lattice_text is None
                else np.asarray(lattice_text.split(), float).reshape(3, 3)
            )
            periodic_text = info.pop("pbc", None)
            if periodic_text is None:
                pbc = (lattice_text is not None,) * 3
            else:
                pbc = parse_pbc(periodic_text, filename)
            descriptor = info.pop("Properties", "species:S:1:pos:R:3").split(":")
            if len(descriptor) % 3:
                raise ValueError("Malformed ExtXYZ property descriptor")
            columns, offset = [], 0
            for index in range(0, len(descriptor), 3):
                name, kind, width = descriptor[index : index + 3]
                if name in {column[0] for column in columns}:
                    raise ValueError("Duplicate ExtXYZ property name")
                width = int(width)
                if width < 1 or kind not in ("S", "R", "I", "L"):
                    raise ValueError("Invalid ExtXYZ property type or width")
                columns.append((name, kind, width, offset))
                offset += width
            rows = []
            for _ in range(count):
                row = stream.readline().split()
                if len(row) != offset:
                    raise ValueError("Truncated or malformed ExtXYZ atom row")
                rows.append(row)
            properties = {}
            for name, kind, width, start in columns:
                values = [row[start : start + width] for row in rows]
                if kind == "L":
                    if any(
                        v.lower() not in ("t", "f", "true", "false", "1", "0")
                        for row in values
                        for v in row
                    ):
                        raise ValueError("Invalid logical per-atom property")
                    array = np.array(
                        [
                            [v.lower() in ("t", "true", "1") for v in row]
                            for row in values
                        ]
                    )
                else:
                    array = np.asarray(
                        values, dtype={"S": str, "R": float, "I": int}[kind]
                    )
                    if kind == "R" and not np.isfinite(array).all():
                        raise ValueError("Nonfinite ExtXYZ atom property")
                properties[name] = array[:, 0] if width == 1 else array
            species = properties.get("species")
            positions = properties.get("pos")
            if (
                species is None
                or species.shape != (count,)
                or positions is None
                or positions.shape != (count, 3)
            ):
                raise ValueError("ExtXYZ requires species and three position columns")
            if "canvas_info_b64" in info:
                saved = json.loads(base64.b64decode(info.pop("canvas_info_b64")))
                info = {**saved, **info}
            yield {
                "elements": species.tolist(),
                "positions": positions,
                "lattice": lattice,
                "pbc": pbc,
                "properties": properties,
                "info": info,
            }
