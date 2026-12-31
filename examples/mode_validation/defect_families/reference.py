"""Independently evaluate fixed defect snapshots with ASE and LAMMPS."""

from collections import Counter
import json
import os
from pathlib import Path

from ase.io import read
from lammps import lammps


def evaluate(lmp, snapshot, pair):
    atoms = read(snapshot)
    a, b, c = atoms.cell.lengths()
    lmp.commands_string(f"""
clear
units metal
atom_style atomic
atom_modify map array
boundary p p p
region box block 0 {a} 0 {b} 0 {c} units box
create_box {pair['types']} box
mass * 1.0
{pair['commands']}
""")
    ids = [pair["symbols"].index(s) + 1 for s in atoms.get_chemical_symbols()]
    assert lmp.create_atoms(len(atoms), None, ids, atoms.positions.ravel().tolist()) == len(atoms)
    lmp.command("run 0")
    return lmp.get_thermo("pe"), Counter(atoms.get_chemical_symbols())


base = Path(__file__).resolve().parent
lmp = lammps(cmdargs=["-screen", "none", "-log", "none"])
rows = {}
for name, style, symbols, commands in (
    ("Al", "eam/alloy", ("Al",), 'Al_zhou.eam.alloy" Al'),
    ("NiAl", "meam", ("Al", "Ni"),
     'library_2nn.meam" Mo Co Ni V Fe Al Cr "MoCoNiVFeAlCr_2nn.meam" Al Ni'),
):
    case = base / name
    os.chdir(case)
    pair = {"types": len(symbols), "symbols": symbols,
            "commands": f'pair_style {style}\npair_coeff * * "{commands}'}
    for task in sorted(case.glob("*.in")):
        stem = task.stem
        expected = {
            "interstitial": {"Al": 1}, "frenkel": {}, "dumbbell": {"Al": 1},
            "cluster": {"Al": -3}, "substitution": {"Al": -1, "Ni": 1},
            "antisite": {"Al": -1, "Ni": 1}, "schottky": {"Al": -1, "Ni": -1},
        }[stem]
        report = json.loads((case / f"{stem}_defects.json").read_text())
        structures = case / f"{stem}_defects"
        bulk, host_counts = evaluate(lmp, structures / "perfect.extxyz", pair)
        reservoirs = report["chemical_potentials"]
        if name == "Al":
            reservoirs = {"Al": bulk / host_counts["Al"]}
        rows[stem] = []
        for i, row in enumerate(report["candidates"], 1):
            folder = structures / f"{i:04d}"
            energy, counts = evaluate(lmp, folder / "final.extxyz", pair)
            change = {element: counts[element] - host_counts[element]
                      for element in set(counts) | set(host_counts)
                      if counts[element] != host_counts[element]}
            assert change == expected == row["delta_atoms"]
            if stem == "schottky":
                formation = energy - bulk * (sum(counts.values()) / sum(host_counts.values()))
            else:
                formation = energy - bulk - sum(reservoirs[k] * n for k, n in change.items())
            values = {"lammps_ev": formation, "canvas_ev": row["formation_ev"]}
            if "binding_ev" in row:
                isolated = [evaluate(lmp, file, pair)[0]
                            for file in sorted(folder.glob("isolated_*.extxyz"))]
                values["lammps_binding_ev"] = sum(isolated) - energy - (len(isolated) - 1) * bulk
                values["canvas_binding_ev"] = row["binding_ev"]
                assert abs(values["lammps_binding_ev"] - row["binding_ev"]) < 1e-7
            assert abs(formation - row["formation_ev"]) < 1e-7
            rows[stem].append(values)
(base / "comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
lmp.close()
