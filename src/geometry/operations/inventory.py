"""Opt-in runtime checks for the bundled geometry operation catalog."""

from pathlib import Path

from .registry import OPERATIONS, is_available, resolve_operation

UPSTREAM_REVISION = "ba31a4bc5a335a0fa58688092ddd793930945bbb"


def _case(name):
    import numpy as np

    from canvas.geometry.structures.model import Structure

    def cell(layer=False):
        return Structure(
            np.diag([3., 3., 12. if layer else 3.]), ["Al"],
            [[0., 0., 0.5 if layer else 0.]], pbc=[True, True, not layer],
            site_properties={"probe": [17]}, fixed_atoms=[[True, False, False]],
            velocities=[[1., 0., 0.]],
        )

    bulk, layer = cell(), cell(True)
    guest = Structure(np.eye(3), ["H"], [[0., 0., 0.]], pbc=False)
    xy, xyz = np.array([[0., 0.]]), np.array([[0., 0., 6.]])
    basis = np.eye(2) * 3
    repeat = np.diag([2, 1, 1])
    slab = (bulk, [0, 0, 1], 2, 8., False, False)
    args = {
        "create_slab_by_layers": (bulk, [0, 0, 1], 2, 8., .2, 0., False, False),
        "enumerate_surface_roots": (layer, 2),
        "create_root_surface": (bulk, 2),
        "identify_surface_sites": (layer,),
        "match_structures": (bulk, cell()),
        "reduce_cell": (bulk,),
        "create_optimal_supercell": (bulk, 2, "sc", 1),
        "_pbc_distance_2d": (xy[0], np.array([2.75, 0.]), basis),
        "_find_unique_site_indices": (bulk, 1e-4),
        "_internal_make_supercell": (bulk, [2, 1, 1]),
        "_get_gcd_of_rows": (np.array([[2, 4, 6]]),),
        "_stack_layers_robust": (layer, cell(True), 3., 8., True),
        "find_orthogonal_supercells": (bulk, 1, 2),
        "add_adsorbate": (layer, guest, 2., [0., 0.]),
        "find_adsorption_sites": (layer, "H"),
        "_transform_adsorbate": (guest, xyz[0], 0, [0., 0., 0.]),
        "_get_surface_coordinates": (layer, .1),
        "_generate_geometric_sites_supercell": (xyz, basis),
        "_wrap_and_dedup": (np.array([[0., 0.], [3., 0.]]), basis),
        "_get_surface_space_group": (xyz, np.array([13]), basis, 1e-4),
        "_symmetry_reduce_surface_group": (
            xy, {"rotations": np.eye(2)[None], "translations": xy}, basis, .1
        ),
        "_classify_sites": (xy, xyz, 6., basis, 2., .1),
        "_create_supercell_from_matrix": (bulk, repeat),
        "create_supercell": (bulk, [2, 1, 1]),
        "redefine_cell": (bulk, repeat),
        "apply_strain": (bulk, .01),
        "add_vacuum": (layer, 2, 2.),
        "apply_transformation": (bulk, np.eye(3)),
        "create_slab": slab,
        "create_terminated_slab": (*slab[:4], 0., False, False),
        "create_unique_slabs": slab,
        "orthogonalize": (bulk,),
        "_from_parameters_to_matrix": (3., 3., 3., 90., 90., 90.),
        "_get_transformation_matrix": ([0, 0, 1], 2),
        "_working_structure": (bulk,),
        "_rotate_properties": (bulk, np.eye(3)),
        "_bezout": (2, 3),
        "_equivalent_slabs": (layer, cell(True), .001),
    }
    return args[name]


def _verify(name, value, source):
    import numpy as np

    from canvas.geometry.structures.model import Structure

    def check(condition, field):
        if not condition:
            raise ValueError(f"{name}: unexpected {field} in minimal case")

    def close(actual, expected):
        check(np.shape(actual) == np.shape(expected)
              and np.allclose(actual, expected, atol=1e-9, rtol=0), "values")

    def structure(result, count):
        check(isinstance(result, Structure), "structure")
        guest = name in {"add_adsorbate", "find_adsorption_sites"}
        symbols = ["Al"] * (count - guest) + ["H"] * guest
        check(result.atomic_species == symbols, "site order")
        check(result.cart_coords.shape == (count, 3)
              and np.isfinite(result.cart_coords).all(), "positions")
        check(abs(np.linalg.det(result.lattice_vectors)) > 1e-9, "cell")
        check(count > 0, "atom count")
        close(result.get_site_property("probe"), [17 if x == "Al" else 0 for x in symbols])
        close(np.linalg.norm(result.velocities, axis=1),
              [1 if x == "Al" else 0 for x in symbols])
        if name in {"redefine_cell", "create_supercell"}:
            check(result.fixed_atoms is None, "legacy constraint reset")
            warnings.add("Legacy operation resets fixed_atoms and selection. "
                         "Use builder.apply_transformation with an integer matrix to retain both.")
        else:
            close(result.fixed_atoms, [[x == "Al", False, False] for x in symbols])
        if not hasattr(result, "pbc"):
            warnings.add("No explicit PBC in output. Verify boundary before reuse.")
        else:
            close(result.pbc, source.pbc)

    warnings = set()
    if name == "_rotate_properties":
        check(value is None, "mutator return")
        structure(source, 1)
    elif name in {"create_unique_slabs", "find_orthogonal_supercells",
                  "find_adsorption_sites"}:
        check(len(value) > 0, "empty result")
        for item in value:
            count = item["num_atoms"]
            check(count in ([1, 2] if name == "find_orthogonal_supercells"
                            else [2]), "multiplicity")
            structure(item["structure"], count)
    elif name == "enumerate_surface_roots":
        check([item["area_multiple"] for item in value] == [1, 2], "area")
    elif name == "identify_surface_sites":
        check(value["selected_indices"] == [0], "surface sites")
    elif name == "match_structures":
        check(value["matched"] and value["mapping"] == [0], "mapping")
    elif name == "_bezout":
        gcd, x, y = value
        check(gcd == 1 == 2 * x + 3 * y, "Bézout coefficients")
    elif name == "_transform_adsorbate":
        check(value[0] == ["H"], "guest")
        close(value[1], [[0., 0., 6.]])
    elif name == "_get_surface_coordinates":
        close(value[0], [[0., 0., 6.]])
        close(value[1], 6.)
    elif name == "_get_surface_space_group":
        if value is None:
            raise ImportError("Surface symmetry unavailable. Check spglib.")
        check(len(value["rotations"]) == len(value["translations"]) > 0, "symmetry")
    elif name in {"_generate_geometric_sites_supercell", "_classify_sites"}:
        close(value["ontop"], [[0., 0., 8.]] if name == "_classify_sites" else [[0., 0.]])
    elif isinstance(value, Structure):
        count = 1 if name in {
            "reduce_cell", "apply_strain", "add_vacuum", "apply_transformation",
            "orthogonalize", "_working_structure",
        } else 2
        structure(value, count)
    else:
        close(value, {
            "_find_unique_site_indices": [0],
            "_equivalent_slabs": True,
            "_get_gcd_of_rows": [2],
            "_pbc_distance_2d": .25,
            "_wrap_and_dedup": [[0., 0.]],
            "_symmetry_reduce_surface_group": [[0., 0.]],
            "_from_parameters_to_matrix": np.eye(3) * 3,
            "_get_transformation_matrix": np.diag([1, 1, 2]),
        }[name])
    return sorted(warnings)


def operation_inventory(*, external_root=None, probe=False, operations=None):
    """Report implementation source separately from minimal execution checks.

    external_root points at a PyStrukit package directory. Inspect files only,
    never import untrusted external code or silently switch the backend.
    Pass an iterable of exact operation names for focused rechecks.
    """
    records = {}
    for key in OPERATIONS if operations is None else operations:
        module, owner, method = OPERATIONS[key]
        name = key.split(".")[1]
        path = Path(*module.split(".")[2:]).with_suffix(".py")
        record = records[key] = {
            "target": f"{module}.{owner}.{method}", "internal": name.startswith("_"),
            "status": "not_run", "source": "bundled", "warnings": [],
        }
        if not is_available(key):
            if external_root is not None and (Path(external_root) / path).is_file():
                record.update(source="external_optional",
                              reason=f"Check {path} in the external package separately.")
            else:
                record.update(source="declared_only",
                              reason=f"Missing {path}. Check a full PyStrukit installation.")
        elif probe:
            try:
                operation = resolve_operation(key)
                args = _case(name)
                record["warnings"] = _verify(name, operation(*args), args[0])
                record["status"] = "limited" if record["warnings"] else "passed"
            except ImportError as exc:
                record.update(status="missing_dependency", reason=str(exc))
            except Exception as exc:
                record.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
    return {"bundled_upstream": UPSTREAM_REVISION, "operations": records}
