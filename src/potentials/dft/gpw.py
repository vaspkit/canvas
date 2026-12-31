"""Python GPW adapter for periodic scalar GTH calculations."""

import json

import numpy as np

from ..base import BasePotential


class GPWPotential(BasePotential):
    """Return PBE energy or finite-temperature free energy in CANVAS units."""

    dtype = "float64"
    elements = ("Si",)
    implemented_properties = ("energy", "forces", "stress")

    @staticmethod
    def _mesh(value):
        if value is None:
            return (1, 1, 1)
        if isinstance(value, str):
            parts = value.split()
            if len(parts) == 3 and all(x.isdecimal() for x in parts):
                value = tuple(map(int, parts))
        if not (isinstance(value, (tuple, list)) and len(value) == 3 and
                all(isinstance(x, (int, np.integer)) and not isinstance(x, bool)
                    and x > 0 for x in value)):
            raise ValueError("gpw_kmesh requires three positive integers")
        return tuple(map(int, value))

    @staticmethod
    def _options(params):
        options = {}
        for key in ("kinds", "kpoints", "local"):
            value = params.get("gpw_" + key)
            if value is not None:
                options[key] = json.loads(value) if isinstance(value, str) else value
        labels = params.get("gpw_site_kinds")
        if labels is not None or "kinds" in options:
            labels = labels.split() if isinstance(labels, str) else labels
            kinds = options.get("kinds")
            if (not isinstance(kinds, dict) or not labels or set(labels) != set(kinds)
                    or not all(isinstance(v, dict) and set(v) == {"element", "basis", "potential"}
                               for v in kinds.values())):
                raise ValueError("gpw_site_kinds must match gpw_kinds records")
            options["site_kinds"] = list(labels)
        if "kpoints" in options and params.get("gpw_kmesh") is not None:
            raise ValueError("Choose gpw_kpoints or gpw_kmesh")
        temp = float(params.get("gpw_temperature", 0.))
        if not np.isfinite(temp) or temp < 0:
            raise ValueError("gpw_temperature must be nonnegative and finite")
        if temp:
            options["temperature"] = temp
        mag = params.get("gpw_magnetization")
        if mag is not None:
            if mag == "free" and not temp:
                raise ValueError("Free magnetization requires a positive gpw_temperature")
            options["magnetization"] = mag if mag == "free" else float(mag)
        moments = params.get("gpw_moments")
        if moments is not None:
            if mag is None:
                raise ValueError("gpw_moments requires gpw_magnetization")
            # The INI reader infers a scalar for a single numeric seed.
            values = moments.split() if isinstance(moments, str) else np.atleast_1d(moments)
            options["moments"] = list(map(float, values))
        if params.get("gpw_warm_start") is not None:
            options["warm_start"] = params["gpw_warm_start"]
        return options

    @classmethod
    def expected_elements(cls, params):
        options = cls._options(params)
        if "kinds" in options:
            return [options["kinds"][name]["element"] for name in options["site_kinds"]]
        return params.get("gpw_element", "Si")

    @classmethod
    def inputs(cls, params):
        """Validate file and runtime options without importing or invoking GPW."""
        if params.get("compute_device", "cpu") != "cpu" or params.get(
            "tensor_dtype", "auto"
        ) not in ("auto", "float64"):
            raise ValueError("GPW requires compute_device=cpu and tensor_dtype=float64 or auto")
        if params.get("zbl_inner") or params.get("zbl_outer"):
            raise ValueError("GPW does not support a ZBL overlay")
        cutoff = params.get("gpw_cutoff")
        if cutoff is not None and (
            isinstance(cutoff, bool) or not np.isfinite(float(cutoff)) or float(cutoff) <= 0
        ):
            raise ValueError("gpw_cutoff must be positive and finite in Ry")
        if params.get("gpw_element", "Si") not in ("C", "Si"):
            raise ValueError("gpw_element must be Si or C")
        cls._mesh(params.get("gpw_kmesh"))
        cls._options(params)
        paths = {}
        for role in ("basis", "potential"):
            key = f"gpw_{role}_file"
            path = cls.require_potential_file(params.get(key), owner=key)
            if not path.stat().st_size:
                raise ValueError(f"Empty {key}: {path}")
            paths[role] = path
        return paths

    @staticmethod
    def check_structure(struct, element):
        """Preserve physical atom order and reject unsupported boundaries."""
        if isinstance(element, list):
            if list(struct.elements) != element:
                raise ValueError("GPW atom order differs from gpw_site_kinds")
        elif set(struct.elements) != {element}:
            raise ValueError(f"GPW expected only {element} atoms")
        if (
            not all(struct.pbc)
            or not np.isfinite(struct.lattice).all()
            or not np.isfinite(struct.cartesian_coords).all()
            or np.linalg.det(struct.lattice) <= 0
        ):
            raise ValueError("GPW requires finite coordinates and a right-handed 3D periodic cell")

    def validate_structure(self, struct):
        self.check_structure(struct, self._expected_elements)
        if self._moments is not None and len(self._moments) != struct.num_atoms:
            raise ValueError("GPW requires one magnetic seed per atom")

    def __init__(self, **params):
        self.paths = self.inputs(params)
        self.calculation_record = None
        try:
            from adonis.methods.gpw import Calculator
        except ImportError as exc:
            raise ImportError("GPW requires the Python adonis package and its dependencies") from exc

        self._expected_elements = self.expected_elements(params)
        self.elements = (tuple(dict.fromkeys(self._expected_elements))
                         if isinstance(self._expected_elements, list) else (self._expected_elements,))
        options = dict(
            basis=params.get("gpw_basis", "DZVP-MOLOPT-SR-GTH-q4"),
            potential=params.get("gpw_potential", "GTH-PBE-q4"),
        )
        options.update(self._options(params))
        self._moments = options.get("moments")
        if "kinds" in options:
            del options["basis"], options["potential"]
        elif self.elements != ("Si",):
            options["element"] = self.elements[0]
        if params.get("gpw_cutoff") is not None:
            options["cutoff"] = float(params["gpw_cutoff"])
        mesh = self._mesh(params.get("gpw_kmesh"))
        if mesh != (1, 1, 1):
            options["kmesh"] = mesh
        hashes = self._hashes()
        self._calculator = Calculator(self.paths["basis"], self.paths["potential"], **options)
        if self._hashes() != hashes:
            raise ValueError("GPW input data changed during initialization")
        if "kpoints" in options:
            options["explicit_points"] = options.pop("kpoints")
        sampling = "explicit" if "explicit_points" in options else (
            "Monkhorst-Pack" if "kmesh" in options else "Gamma")
        super().__init__(potential_type="gpw", xc="PBE", kpoints=sampling,
                         input_sha256=hashes, **options)

    def accept_electronic_step(self, struct):
        """Commit a trial only after the optimizer accepts this exact geometry."""
        return self._calculator.accept_step(struct.lattice, struct.cartesian_coords)

    def _hashes(self):
        return {name: self._model_file_digest(path) for name, path in self.paths.items()}

    @property
    def diagnostics(self):
        """SCF diagnostics of the last calculation, separate from the energy tuple."""
        return self._calculator.diagnostics

    def compute(self, struct, compute_forces=True, compute_stress=True):
        """Return cell eV, Cartesian forces in eV/Å and tensile stress in eV/Å³."""
        from .provenance import gpw_record

        self.calculation_record = None
        self.validate_structure(struct)
        if self._hashes() != self.config["input_sha256"]:
            raise ValueError("GPW input data changed after loading. Reload the calculator.")
        energy, forces, stress = self._calculator.compute(
            np.array(struct.lattice, dtype=np.float64),
            np.array(struct.cartesian_coords, dtype=np.float64),
            np.asarray(struct.atomic_numbers, dtype=int),
            compute_forces=compute_forces,
            compute_stress=compute_stress,
        )
        if not np.isfinite(energy):
            raise ValueError("Non-finite GPW energy")
        for name, requested, value, shape in (
            ("forces", compute_forces, forces, (struct.num_atoms, 3)),
            ("stress", compute_stress, stress, (3, 3)),
        ):
            if requested and (np.shape(value) != shape or not np.isfinite(value).all()):
                raise ValueError(f"Expected finite GPW {name} with shape {shape}")
        self.calculation_record = gpw_record(
            self.config, struct.num_atoms, np.asarray(stress) if compute_stress else None
        )
        return (
            float(energy),
            np.array(forces, dtype=np.float64) if compute_forces else None,
            np.array(stress, dtype=np.float64) if compute_stress else None,
        )
