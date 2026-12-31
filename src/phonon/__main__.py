"""Command-line entry point for CANVAS harmonic lattice dynamics.

This module intentionally preserves the historical public command-line API::

    python -m canvas.phonon [-i task.in] [-p POSCAR] [-m MODEL] [-d cpu|cuda]

The execution contract is unchanged: load a structure and a MACE potential,
resolve phonon parameters, run :class:`PhononEngine`, and write the result
artifacts. The implementation adds explicit path checks and clearer errors.

Path policy
-----------
* A relative path is first interpreted relative to the current working
  directory (the original CLI behavior).
* If it does not exist there and the path came from an input manifest,
  resolve it relative to that manifest's parent directory. This allows
  launching an task.in from another working directory without unexpectedly
  breaking paths written relative to that input file.
* Explicit command-line overrides always take precedence over manifest keys.

The phonon engine already exports the irreducible-representation report.
Do not write the same report a second time here: that formerly caused an
unnecessary repeat of the classifier and duplicated Gamma-point terminal
output, while possibly overwriting the engine's output artifact.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Mapping, Optional

from canvas.cli.module import add_json_cli_options, handle_module_cli
from canvas.io.config import read_input
from canvas.core.structure import read_poscar
from canvas.phonon.engine import PhononEngine
from canvas.phonon.schema import resolve_phonon_params
from canvas.potentials.mlip.mace import MACEPotential


def _resolve_data_path(
    value: Any,
    *,
    manifest_dir: Optional[Path],
    source_is_override: bool,
) -> Path:
    """Resolve a model/structure file without changing CLI precedence.

    Absolute paths are used literally. Relative paths are checked against the
    user's working directory first. Only manifest-derived paths receive an
    additional fallback relative to the manifest's directory.

    The returned absolute path need not exist; callers must validate it and
    raise an informative error before attempting to load the file.
    """
    if value is None or not str(value).strip():
        raise ValueError("A non-empty file path must be provided.")
    raw = Path(str(value)).expanduser()
    if raw.is_absolute():
        return raw.resolve()
    cwd_candidate = raw.resolve()
    if cwd_candidate.is_file() or source_is_override or manifest_dir is None:
        return cwd_candidate
    manifest_candidate = (manifest_dir / raw).resolve()
    return manifest_candidate if manifest_candidate.is_file() else cwd_candidate


def main() -> None:
    """Run the harmonic phonon workflow from command-line arguments.

    The function deliberately retains its original no-argument signature.
    ``argparse`` handles malformed flags and ``--help``; runtime failures are
    reported with their original exception as the cause rather than silently
    switching input files or returning an apparent success.
    """
    handled = handle_module_cli('phonon', None)
    if handled is not None:
        raise SystemExit(handled)

    parser = argparse.ArgumentParser(
        prog="python -m canvas.phonon",
        description="CANVAS Harmonic Phonon Dispersion & Lattice Dynamics Standalone CLI",
    )
    parser.add_argument("-i", "--input", type=str, default="task.in", help="Input manifest path")
    parser.add_argument("-p", "--poscar", type=str, default=None, help="Structure file path override")
    parser.add_argument("-m", "--model", type=str, default=None, help="Potential model path override")
    parser.add_argument("-d", "--device", type=str, default=None, choices=["cpu", "cuda"], help="Compute device")
    add_json_cli_options(parser, 'phonon')
    args = parser.parse_args()

    try:
        manifest = Path(args.input).expanduser().resolve()
        if manifest.is_file():
            raw_params = read_input(str(manifest))
            if not isinstance(raw_params, Mapping):
                raise TypeError("Input manifest parser must return a parameter mapping.")
            raw_params = dict(raw_params)
            manifest_dir: Optional[Path] = manifest.parent
        else:
            # Preserve the original convenience behavior when the default
            # task.in is absent, but never silently ignore an explicitly
            # specified -i/--input file.
            if args.input != "task.in":
                raise FileNotFoundError(f"Input manifest not found: '{manifest}'")
            raw_params = {}
            manifest_dir = None

        struct_value = args.poscar if args.poscar is not None else raw_params.get("input_structure", "POSCAR")
        model_value = args.model if args.model is not None else raw_params.get("potential_file", "mace_model.model")
        device = args.device if args.device is not None else raw_params.get("compute_device", "cpu")

        if not isinstance(device, str) or device.strip().lower() not in ("cpu", "cuda"):
            raise ValueError(f"Unsupported compute device {device!r}; expected 'cpu' or 'cuda'.")
        device = device.strip().lower()

        structure_path = _resolve_data_path(
            struct_value, manifest_dir=manifest_dir, source_is_override=args.poscar is not None
        )
        model_path = _resolve_data_path(
            model_value, manifest_dir=manifest_dir, source_is_override=args.model is not None
        )
        if not structure_path.is_file():
            raise FileNotFoundError(f"Structure file not found: '{structure_path}'")


        # Resolve the manifest only once. The engine performs its own parameter
        # validation, too; retaining this earlier validation is part of the
        # historical CLI execution sequence.
        phonon_params = resolve_phonon_params(raw_params)
        structure = read_poscar(str(structure_path))
        for key in ("input_fc_file", "ifc_supercell_file", "nac_born_file"):
            if phonon_params[key]:
                phonon_params[key] = str(_resolve_data_path(
                    phonon_params[key], manifest_dir=manifest_dir, source_is_override=False
                ))
        potential = None
        if not phonon_params["input_fc_file"]:
            if not model_path.is_file():
                raise FileNotFoundError(f"MACE potential model not found: '{model_path}'")
            potential = MACEPotential(model_path=str(model_path), device=device, dtype="float64")
        engine = PhononEngine(struct=structure, potential=potential, params=phonon_params)
        engine.run(path_definition=phonon_params.get("qpath_segments"))

        # PhononEngine.run() is responsible for all spectral, IFC, plotting,
        # and mode/irrep report exports. No second export is needed here.
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        parser.exit(status=1, message=f"[CANVAS phonon] Error: {exc}\n")


if __name__ == "__main__":
    main()
