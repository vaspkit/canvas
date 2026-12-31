"""Physical settings recorded at the electronic-structure boundary."""

from canvas.io.json_files import digest_file


def vasp_record(job, root, order, stress, raw):
    """Extract explicit and effective VASP fields separately for a static result."""
    def tags(nodes):
        return {node.get("name"): " ".join(node.text.split())
                for node in nodes if node.get("name") and node.text}

    explicit = tags(root.findall("incar/*"))
    effective = tags(root.findall("parameters//*[@name]"))

    def fields(*keys):
        return {key: effective.get(key, explicit.get(key)) for key in keys}

    grid = root.find("kpoints/generation")
    datasets = [
        row[-1].text.strip() for row in root.findall(
            'atominfo/array[@name="atomtypes"]/set/rc'
        ) if len(row) >= 5 and row[-1].text
    ]
    return {
        "code": "VASP", "version": (root.findtext(
            'generator/i[@name="version"]') or "").strip() or None,
        "energy_reference": "e_fr_energy (cell, eV)",
        "functional": fields("GGA", "METAGGA", "LHFCALC", "AEXX", "LDAU"),
        "electric_field": fields("EFIELD", "EFIELD_PEAD", "LCALCPOL", "LDIPOL",
                                 "IDIPOL", "LPEAD"),
        "occupations": fields("ISMEAR", "SIGMA", "ISPIN", "NELECT"),
        "cutoff_ev": fields("ENCUT")["ENCUT"],
        "explicit_incar": explicit,
        "pseudopotentials": datasets or None,
        "input_sha256": {name: digest_file(job / name)
                         for name in ("INCAR", "KPOINTS", "POTCAR", "POSCAR")
                         if (job / name).is_file()},
        "kpoints": {
            "mode": grid.get("param") if grid is not None else None,
            "generation": tags(root.findall("kpoints/generation/*")),
            "count": len(root.findall('kpoints/varray[@name="kpointlist"]/v')),
        },
        "electronic_converged": True,
        "solver_to_candidate": list(map(int, order)),
        "stress": {
            "source_kbar_compression_positive": raw.tolist() if raw is not None else None,
            "tensile_ev_a3": stress.tolist() if stress is not None else None,
        },
    }


def gpw_record(settings, size, stress):
    """Record resolved GPW settings without assuming VASP energy equivalence."""
    temperature = settings.get("temperature", 0.)
    return {
        "code": "GPW", "functional": settings["xc"],
        "energy_reference": ("finite-temperature free energy" if temperature
                             else "total energy") + " (GPW cell, eV)",
        "electric_field": None,
        "pseudopotentials": settings.get("kinds", settings.get("potential")),
        "input_sha256": dict(settings["input_sha256"]),
        "kpoints": {"mode": settings["kpoints"], "mesh": settings.get("kmesh"),
                    "explicit": settings.get("explicit_points")},
        "occupations": {"temperature_k": temperature,
                        "magnetization": settings.get("magnetization")},
        "cutoff_ry": settings.get("cutoff"),
        "basis": settings.get("basis"), "site_kinds": settings.get("site_kinds"),
        "electronic_converged": None,
        "solver_to_candidate": list(range(size)),
        "stress": {"tensile_ev_a3": None if stress is None else stress.tolist()},
    }


def compare_settings(first, second):
    """Audit reported controls without inferring equivalent absolute energies.

    Pseudopotentials, reference energies and electronic occupations are
    backend specific. Even identical settings cannot certify convergence.
    """
    keys = ("code", "energy_reference", "functional", "pseudopotentials",
            "electric_field", "occupations", "kpoints", "cutoff_ev", "cutoff_ry",
            "basis", "site_kinds", "solver_to_candidate", "input_sha256")
    result = {"different": [], "unknown": [], "equal": []}
    for key in keys:
        if key not in first and key not in second:
            continue
        a, b = first.get(key), second.get(key)
        if a is None or b is None:
            category = "unknown"
        else:
            category = "equal" if a == b else "different"
        result[category].append(key)
    result["mixed_reference"] = any(
        key not in result["equal"] for key in ("code", "energy_reference"))
    return result
