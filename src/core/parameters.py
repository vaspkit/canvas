"""Parameter declarations shared by runtime resources and input schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Tuple


@dataclass
class ParamSpec:
    """
    Authoritative declaration of a single configuration parameter specification.
    """

    name: str
    default: Any
    type: type = str
    choices: Optional[List[Any]] = None
    aliases: Tuple[str, ...] = field(default_factory=tuple)
    section: str = "SYSTEM"
    category: str = ""
    description: str = ""
    is_path: bool = False

    def cast(self, raw_val: Any) -> Any:
        """
        Safely converts raw input objects/strings to target typed representations.
        """
        if raw_val is None:
            return None

        # Return directly if value already matches target type
        if isinstance(raw_val, self.type) and not (
            self.type is int and isinstance(raw_val, bool)
        ):
            return raw_val

        # Handle boolean conversion
        if self.type is bool:
            if isinstance(raw_val, str):
                value = raw_val.strip().lower()
                if value in (".true.", ".false."):
                    value = value[1:-1]
                return value in ("true", "1", "yes", "on", "t")
            return bool(raw_val)

        # Handle filesystem Path conversion
        if self.type is Path:
            return Path(str(raw_val).strip())

        # Handle list/tuple sequence parsing
        if self.type is list:
            if isinstance(raw_val, (list, tuple)):
                return list(raw_val)
            if isinstance(raw_val, str):
                cleaned = raw_val.strip("[](), ")
                tokens = cleaned.replace(",", " ").split()
                return tokens
            return [raw_val]

        # Handle numerical scalar conversions
        if self.type in (int, float):
            try:
                return self.type(raw_val)
            except (ValueError, TypeError):
                return self.default

        # Fallback to stripped string representation
        return str(raw_val).strip()


EXECUTION_SPECS: List[ParamSpec] = [
    ParamSpec(
        name="cpu_threads",
        default=None,
        type=int,
        section="EXECUTION",
        description="CPU threads per process. None preserves environment settings; "
        "parallel force workers default to one thread each.",
    ),
    ParamSpec(
        name="num_workers",
        default=1,
        type=int,
        section="EXECUTION",
        description="Local CPU processes for independent tasks. "
        "GPU execution requires one worker.",
    ),
    ParamSpec(
        name="inference_batch",
        default=1,
        type=int,
        section="EXECUTION",
        description="Independent configurations per model batch. One uses "
        "scalar evaluation.",
    ),
    ParamSpec(
        name="q_workers",
        default=None,
        type=int,
        section="EXECUTION",
        description="Concurrent q blocks per MPI rank for phonon or QHA. "
        "None inherits CANVAS_Q_WORKERS (default one).",
    ),
    ParamSpec(
        name="parallel_backend",
        default="auto",
        type=str,
        choices=["auto", "serial", "multiprocessing", "mpi"],
        section="EXECUTION",
        description="Auto uses a multi-rank MPI launch or local workers. "
        "MPI requires mpi4py and num_workers=1.",
    ),
]
