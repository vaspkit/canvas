"""Read-only audit of a single Quantum ESPRESSO SCF result in native units."""
import hashlib
import re
import numpy as np


def audit_scf(text):
    """Inspect one output segment. No geometry inference or solver invocation."""
    def field(pattern):
        m = re.search(pattern, text, flags=re.M)
        return m[1].strip() if m else None

    energies = re.findall(r"^!\s+total energy\s*=\s*([^\s]+)\s+Ry\b", text, re.M)
    if len(energies) != 1 or "convergence has been achieved" not in text or (
            "convergence NOT achieved" in text):
        raise ValueError("Require exactly one converged SCF result")
    count = int(field(r"number of atoms/cell\s*=\s*(\d+)") or 0)
    rows = re.findall(r"^\s*atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*(.*)$", text, re.M)
    if count < 1 or [int(i) for i,_ in rows] != list(range(1,count+1)):
        raise ValueError("Missing, repeated or unordered atom forces")
    force = np.asarray([line.split() for _, line in rows], float)
    stress_block = field(r"total\s+stress\s+\(Ry/bohr\*\*3\)[^\n]*\n((?:[^\n]+\n?){3})")
    stress = None
    if stress_block:
        tensor = np.asarray([row.split()[:3] for row in stress_block.splitlines()], float)
        if tensor.shape != (3,3) or not np.isfinite(tensor).all():
            raise ValueError("Malformed stress block")
        stress = tensor.tolist()
    energy = float(energies[0])
    if (not np.isfinite(energy) or force.shape != (count,3) or not np.isfinite(force).all()):
        raise ValueError("Require finite cell energy and forces")
    cutoff = field(r"kinetic-energy cutoff\s*=\s*([\d.]+)\s+Ry")
    count_k = field(r"number of k points\s*=\s*(\d+)")
    return dict(kpoint_count=int(count_k) if count_k else None,
                cutoff_ry=float(cutoff) if cutoff else None,
                free_energy=bool(re.search(r"F\s*=\s*E\s*-\s*TS", text)),
                pseudopotential_md5=re.findall(
                    r"MD5 check sum:\s*([A-Fa-f0-9]{32})", text
                ) or None,
                code="PWSCF", version=field(r"Program PWSCF\s+v\.([^\s]+)"),
                source_sha256=hashlib.sha256(text.encode()).hexdigest(),
                energy_reference="! total energy (Ry/cell)", energy_ry=energy,
                forces_ry_bohr=force.tolist(), pressure_tensor_ry_bohr3=stress,
                functional=field(r"Exchange-correlation\s*=\s*(.+)$"),
                occupations=field(r"number of k points\s*=\s*\d+[^\S\n]+([^\n]*smearing[^\n]*)"),
                pseudopotentials=re.findall(r"PseudoPot\.\s*#\s*\d+\s+for\s+\S+\s+read from file:\s*(\S+)", text) or None,
                job_done="JOB DONE." in text)
