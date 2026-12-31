"""Exchange the archived SW Si force constants without recomputing forces."""

import json
from pathlib import Path

import h5py
import numpy as np
from phonopy.file_IO import parse_FORCE_CONSTANTS, read_force_constants_hdf5
from phono3py.file_IO import read_fc3_from_hdf5

from canvas import Structure
from canvas.anharmonic import AnharmonicEngine
from canvas.phonon.interchange import (
    read_force_constants,
    read_third_order_force_constants,
)

mesh = [3, 3, 3]
primitive = Structure.from_poscar("POSCAR")
supercell = Structure.from_poscar("SPOSCAR")
geometry = (primitive, supercell, mesh)
fc2 = read_force_constants("fc2.hdf5", *geometry)
params = json.loads(Path("task.json").read_text())["anharmonic"]
params.pop("transport_direction", None)
params.update(calculate_scattering=False, output_prefix="exchange")
result = AnharmonicEngine(primitive, None, params, auto_plot=False).run()
fc2.save_npz("exchange_fc2.npz")
result.save_ifc3_npz("exchange_fc3.npz")

external_fc2 = read_force_constants_hdf5(filename="fc2.hdf5")
external_fc3 = read_fc3_from_hdf5(filename="fc3.hdf5")
with h5py.File("fc2.hdf5") as table:
    anchors = table["p2s_map"][:]
rows = {}


def compare(label, actual, reference):
    error = float(np.max(np.abs(actual - reference)))
    rows[label] = error
    np.testing.assert_allclose(actual, reference, atol=1e-10, rtol=0)


for compact in (True, False):
    layout = "compact" if compact else "full"
    text = f"exchange_{layout}_fc2.txt"
    harmonic = f"exchange_{layout}_fc2.hdf5"
    cubic = f"exchange_{layout}_fc3.hdf5"
    fc2.save_phonopy(text, compact=compact)
    fc2.save_phonopy(harmonic, compact=compact)
    result.save_phono3py(cubic, compact=compact)
    independent_text = parse_FORCE_CONSTANTS(filename=text)
    independent_hdf5 = read_force_constants_hdf5(filename=harmonic)
    np.testing.assert_array_equal(independent_text, independent_hdf5)
    independent_fc3 = read_fc3_from_hdf5(filename=cubic)
    # In a full file, the original p2s_map selects the two compact rows.
    selection = slice(None) if compact else anchors
    compare(text, independent_text[selection], external_fc2)
    compare(harmonic, independent_hdf5[selection], external_fc2)
    compare(cubic, independent_fc3[selection], external_fc3)
    compare(text + ":reimport", read_force_constants(text, *geometry).ifc, fc2.ifc)
    compare(harmonic + ":reimport", read_force_constants(harmonic, *geometry).ifc, fc2.ifc)
    compare(
        cubic + ":reimport",
        read_third_order_force_constants(cubic, *geometry)[0],
        external_fc3.transpose(0, 3, 1, 4, 2, 5),
    )

compare("npz_fc2", read_force_constants("exchange_fc2.npz", *geometry).ifc,
        external_fc2.transpose(0, 2, 1, 3))
compare("npz_fc3", read_third_order_force_constants("exchange_fc3.npz", *geometry)[0],
        external_fc3.transpose(0, 3, 1, 4, 2, 5))
Path("roundtrip.json").write_text(json.dumps(rows, indent=2) + "\n")
