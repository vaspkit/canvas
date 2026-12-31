"""Run and compare real CANVAS routes using the frozen GPW Si inputs."""

import argparse
from contextlib import chdir
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from canvas.cli import run_task
from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA as GPA
from canvas.core.structure import Structure
from canvas.io.extxyz import read_frames

CASES = {
    "single_point": ("shift", None),
    "quick": ("ideal", "positions"),
    "positions": ("shift", "positions"),
    "cell": ("volume102", "cell"),
    "compact": ("volume98", "cell"),
    "both": ("skew", "both"),
    "replay": ("replay", "positions"),
}


def request(mode, cutoff):
    """Use identical explicit settings for each entry point."""
    task = "relax" if mode else "single_point"
    doc = {
        "schema_version": "1.0",
        "system": {"task_type": task, "input_structure": "initial.POSCAR"},
        "potential": {
            "potential_type": "gpw", "tensor_dtype": "float64", "compute_device": "cpu",
            "gpw_basis_file": "BASIS_MOLOPT", "gpw_potential_file": "GTH_POTENTIALS",
            "gpw_basis": "DZVP-MOLOPT-SR-GTH-q4", "gpw_potential": "GTH-PBE-q4",
            "gpw_cutoff": cutoff,
        },
        "plot": {"auto_plot": False},
    }
    if mode:
        doc["relax"] = {
            "max_step": {"positions": 0.02, "both": 0.08, "cell": 0.2}[mode],
            "relax_mode": mode, "optimizer_type": "lbfgs", "cell_filter": "frechet",
            "force_tol": 0.001, "stress_tol": 0.05, "target_pressure": 0.0,
            "preserve_symmetry": False, "relax_steps": 100, "traj_interval": 1,
            "output_structure": "relaxed.vasp", "output_trajectory": "trajectory.extxyz",
        }
    return doc


def mcp(work, doc):
    """Drive the stock stdio server through JSON-RPC and read its saved result."""
    task = doc["system"]["task_type"]
    command = [sys.executable, "-m", "canvas.mcp", "--root", ".", "--allow-execute",
               "--allow-operation", task]
    with subprocess.Popen(command, cwd=work, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as server:
        def rpc(number, method, **params):
            packet = dict(jsonrpc="2.0", method=method, params=params)
            if number is not None:
                packet["id"] = number
            print(json.dumps(packet), file=server.stdin, flush=True)
            if number is None:
                return
            answer = json.loads(server.stdout.readline())
            if answer.get("id") != number or "error" in answer:
                raise RuntimeError(answer)
            result = answer["result"]
            if result.get("isError"):
                raise RuntimeError(result["structuredContent"])
            return result.get("structuredContent", result)

        rpc(1, "initialize", protocolVersion="2025-06-18", capabilities={},
            clientInfo={"name": "gpw-verify", "version": "1"})
        rpc(None, "notifications/initialized")
        tools = {tool["name"] for tool in rpc(2, "tools/list")["tools"]}
        if not {"validate_request", "execute_request", "read_result"} <= tools:
            raise RuntimeError("CANVAS MCP request tools unavailable")
        preflight = rpc(3, "tools/call", name="validate_request", arguments={"request": doc})
        if preflight["status"] != "validated":
            raise RuntimeError(preflight)
        receipt = rpc(4, "tools/call", name="execute_request",
                      arguments={"request": doc, "request_id": "gpw-si"})
        result = rpc(5, "tools/call", name="read_result", arguments={"run_id": receipt["run_id"]})
        if result["status"] != "succeeded":
            raise RuntimeError(result)
    return work / ".canvas-mcp" / result["run_id"] / "result.json"


def invoke(work, doc, route):
    """Run one task inside an isolated output directory and return its receipt."""
    work.mkdir(parents=True, exist_ok=True)
    dest = work / "result.json"
    (work / "task.json").write_text(json.dumps(doc, indent=2))
    task = doc["system"]["task_type"]
    sections = {key: value for key, value in doc.items() if key != "schema_version"}
    if route == "python":
        sections["system"] = {"input_structure": doc["system"]["input_structure"]}
        # The default trajectory path is relative to the process working directory.
        with chdir(work):
            run_task(task, base_dir=work, result_file=dest, **sections)
    elif route == "mcp":
        return mcp(work, doc)
    else:
        command = [sys.executable, "-m", "canvas.cli"]
        if route == "cli":
            command.extend(["--task", task])
            for section, fields in sections.items():
                for key, value in fields.items():
                    if key != "task_type":
                        command.extend([f"--{section}.{key}", str(value)])
        elif route == "ini":
            lines = []
            for section, fields in sections.items():
                lines.append(f"[{section}]")
                lines.extend(f"{key} = {value}" for key, value in fields.items())
            (work / "task.in").write_text("\n".join(lines) + "\n")
            command.extend(["--run", "task.in"])
        else:
            command.extend(["--run", "task.json"])
        command.extend(["--result-file", dest.name])
        (work / "argv.json").write_text(json.dumps(command))
        subprocess.run(command, cwd=work, check=True)
    return dest


def single_point(path):
    """Read all components of a single point from its archived numerical arrays."""
    data = json.loads(path.read_text())["data"]
    row = data["tasks"][0]
    with np.load(path.parent / data["array_file"]) as arrays:
        return (row["scalars"]["energy"],
                arrays[row["arrays"]["forces"]["key"]],
                arrays[row["arrays"]["stress"]["key"]])


def compare(a, b):
    """Apply the v4.0 cold-start limits, with stress converted to GPa."""
    n = len(a[1])
    for left, right, limit in zip(a, b, (1e-5 * n, 1e-4, 0.005 / GPA)):
        np.testing.assert_allclose(left, right, rtol=0, atol=limit, equal_nan=False)


def evaluate(args, mode, route):
    name, freedom = CASES[mode]
    work = args.out / mode / route
    work.mkdir(parents=True)
    source = args.structure or args.inputs / f"{name}.POSCAR"
    shutil.copyfile(source, work / "initial.POSCAR")
    shutil.copyfile(args.basis, work / "BASIS_MOLOPT")
    shutil.copyfile(args.pseudo, work / "GTH_POTENTIALS")
    doc = request(freedom, args.cutoff)
    if freedom:
        doc["relax"].update(optimizer_type=args.optimizer, relax_steps=args.relax_steps,
                            force_tol=args.force_tol)
        if args.max_step is not None:
            doc["relax"]["max_step"] = args.max_step
    path = invoke(work, doc, route)
    if not freedom:
        return single_point(path)

    summary = json.loads(path.read_text())["data"]["tasks"][0]["scalars"]
    if not summary["converged"]:
        raise RuntimeError(f"{mode} did not converge: {summary}")
    initial = Structure.from_file(work / "initial.POSCAR")
    final = Structure.from_file(work / "relaxed.vasp")
    if final.elements != initial.elements:
        raise ValueError("Atom order changed")
    if freedom == "positions":
        np.testing.assert_allclose(final.lattice, initial.lattice, atol=1e-10, rtol=0)
    if freedom == "cell":
        delta = initial.frac_coords - final.frac_coords
        np.testing.assert_allclose(delta, np.rint(delta), atol=1e-10, rtol=0)
    last = list(read_frames(work / "trajectory.extxyz"))[-1]
    virial = np.fromstring(last["info"]["virial"], sep=" ").reshape(3, 3)
    result = summary["final_energy"], last["properties"]["forces"], -virial / final.volume
    if mode != "quick":
        cold = request(None, args.cutoff)
        cold["system"]["input_structure"] = "../relaxed.vasp"
        for key in ("gpw_basis_file", "gpw_potential_file"):
            cold["potential"][key] = "../" + cold["potential"][key]
        replay = single_point(invoke(work / "cold", cold, "python"))
        compare(result, replay)
        if freedom != "cell" and np.linalg.norm(replay[1], axis=1).max() >= args.force_tol:
            raise ValueError("Cold-start maximum force exceeds tolerance")
        if freedom != "positions" and np.abs(replay[2]).max() * GPA >= 0.05:
            raise ValueError("Cold-start maximum stress exceeds tolerance")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--inputs", type=Path)
    inputs.add_argument("--structure", type=Path)
    parser.add_argument("--basis", type=Path, required=True)
    parser.add_argument("--pseudo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cutoff", type=float, default=144.0)
    parser.add_argument("--optimizer", choices=("lbfgs", "cg", "fire"), default="lbfgs")
    parser.add_argument("--max-step", type=float)
    parser.add_argument("--relax-steps", type=int, default=100)
    parser.add_argument("--force-tol", type=float, default=.001)
    parser.add_argument("--modes", nargs="+", choices=CASES, default=["single_point"])
    parser.add_argument("--routes", nargs="+", default=["python"],
                        choices=("python", "cli", "ini", "json", "mcp"))
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True)
    logger = logging.getLogger("adonis.methods.gpw.calculator")
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.FileHandler(args.out / "scf.jsonl"))
    failures = []
    for mode in args.modes:
        first = None
        for route in args.routes:
            try:
                result = evaluate(args, mode, route)
                if first is not None:
                    compare(result, first)
                else:
                    first = result
                print(mode, route, "PASS", result[0], flush=True)
            except Exception as error:
                import traceback
                traceback.print_exc()
                failures.append((mode, route, str(error)))
    if failures:
        raise SystemExit(f"Failed cases: {failures}")


if __name__ == "__main__":
    main()
