"""Evaluate a model committee on existing trajectories and select candidates."""

from collections import Counter
from dataclasses import replace
import pickle

import numpy as np

from canvas.core.structure import Structure
from canvas.potentials.ensemble import force_disagreement
from canvas.io.extxyz import read_frames

from canvas.md.neighborlist import neighbor_list
from canvas.workflow.artifacts import digest, digest_file

from .committee import read_accepted_committee
from .feedback import read_feedback_anchors
from .labeling import _geometry_key, structure_from_frame
from .local_coverage import EnvironmentBank, top_k_mean
from .result import ActiveLearningResult, FrameAssessment
from .risk import pool_frames
from .schema import resolve_active_learning_params




def _geometry_digest(structure):
    return digest({"elements": structure.elements, "pbc": list(structure.pbc),
                   "lattice": structure.lattice, "positions": structure.cartesian_coords})


def _descriptor(structure, pairs, cutoff, bins):
    """Count directed periodic neighbors per atom by element pair and radial bin."""
    first, second, distance = pairs
    radial_bins = np.minimum((distance / cutoff * bins).astype(int), bins - 1)
    species = structure.elements
    counts = Counter((species[i], species[j], int(b))
                     for i, j, b in zip(first, second, radial_bins))
    return {key: count / structure.num_atoms for key, count in counts.items()}


def _radial_angular_descriptor(structure, pairs, cutoff, bins, *, local=False):
    r"""Accumulate linearly interpolated radial and bond-angle histograms.

    Each edge has weight :math:`w(r)=(1+\cos(\pi r/r_c))/2` inside the
    cutoff. Each unordered pair of nonzero edges at a common center has
    weight :math:`w(r_1)w(r_2)`. Angular channels are keyed by the center
    species and the sorted neighbor species, and use the cosine of the
    angle in [-1, 1]. Normalize each center's angular channels by the
    larger of one and its total angular weight. The frame representation
    averages over atoms; local mode returns each center's histogram.
    """
    first, second, distances, vectors = pairs
    species = structure.elements
    weights = 0.5 * (1.0 + np.cos(np.pi * np.minimum(distances / cutoff, 1.0)))
    counts = Counter()
    atomic = [Counter() for _ in species] if local else None

    def accumulate(center, channel, coordinate, weight):
        histogram = counts if atomic is None else atomic[center]
        lower = int(coordinate)
        fraction = coordinate - lower
        histogram[(*channel, lower)] += weight * (1.0 - fraction)
        if fraction:
            histogram[(*channel, lower + 1)] += weight * fraction

    for i, j, distance, weight in zip(first, second, distances, weights):
        accumulate(i, ("radial", species[i], species[j]),
                   min(distance / cutoff, 1.0) * (bins - 1), weight)

    # The native neighbor list returns contiguous edges for each center.
    boundaries = np.flatnonzero(np.diff(first)) + 1
    for edges in np.split(np.arange(len(first)), boundaries):
        edges = edges[distances[edges] > 0]
        if len(edges) < 2:
            continue
        directions = vectors[edges] / distances[edges, None]
        left, right = np.triu_indices(len(edges), k=1)
        cosines = np.clip(np.sum(directions[left] * directions[right], axis=1), -1.0, 1.0)
        pair_weights = weights[edges[left]] * weights[edges[right]]
        pair_weights /= max(float(pair_weights.sum()), 1.0)
        center = species[first[edges[0]]]
        for a, b, cosine, weight in zip(edges[left], edges[right], cosines, pair_weights):
            neighbors = sorted((species[second[a]], species[second[b]]))
            accumulate(first[a], ("angular", center, *neighbors), 0.5 * (cosine + 1.0) * (bins - 1),
                       weight)
    if local:
        return tuple(zip(species, atomic))
    return {key: count / structure.num_atoms for key, count in counts.items()}


def _descriptor_distance(a, b):
    return sum((a.get(key, 0.0) - b.get(key, 0.0)) ** 2
               for key in sorted(a.keys() | b.keys()))


def _load_model(path, *, dataset_type, device, dtype):
    from canvas.potentials.mlip.mace import MACEPotential

    # MACE's conventional default head can be spelled Default or default.
    # Check the resolved backend head because MACE may otherwise fall back.
    default = dataset_type.lower() == "default"
    try:
        model = MACEPotential(model_path=path, device=device, dtype=dtype,
                              dataset_type=None if default else dataset_type)
    except (pickle.UnpicklingError, EOFError) as error:
        # Corrupt eager checkpoints must follow the same public input-error
        # path as an invalid TorchScript archive, before any force evaluation.
        raise ValueError(f"Invalid MACE checkpoint: {path}") from error
    calculator = getattr(model, "_calculator", None)
    actual = getattr(calculator, "head", dataset_type)
    matches = isinstance(actual, str) and (
        actual.lower() == "default" if default else actual == dataset_type
    )
    if not matches:
        raise ValueError(f"Model {path} resolved head {actual!r}, expected {dataset_type!r}")
    return model


def _load_committee(params):
    if params["accepted_committee"] is not None:
        committee = read_accepted_committee(params["accepted_committee"])
        if params["dataset_type"] != committee["dataset_type"]:
            raise ValueError("Accepted committee head changed after configuration")
        # Resolved paths belong in selection reports and support the baseline reader.
        params["model_paths"] = [row["model_path"] for row in committee["models"]]
        hashes = tuple(row["sha256"] for row in committee["models"])
    else:
        hashes = tuple(digest_file(path) for path in params["model_paths"])
    if len(set(hashes)) != len(hashes):
        raise ValueError("Committee members require distinct model contents")
    if params.get("committee_type", "mace") != "mace":
        from canvas.potentials import get_potential

        return [
            get_potential(
                params["committee_type"], model_path=path,
                tensor_dtype=params.get("dtype", "auto"),
            )
            for path in params["model_paths"]
        ], hashes
    models = [_load_model(path, device=params["device"], dtype=params["dtype"],
                          dataset_type=params["dataset_type"]) for path in params["model_paths"]]
    return models, hashes


def _predict_forces(models, structure, acquisition=None, frame_id=None):
    predictions, energies, stresses = [], [], []
    for index, model in enumerate(models):
        try:
            energy, forces, stress = model.compute(
                structure.copy(), compute_forces=True,
                compute_stress=acquisition is not None and "stress" in acquisition.noise,
            )
            if acquisition is not None:
                energies.append(energy)
                stresses.append(stress)
            forces = np.array(forces, dtype=float, copy=True)
            if forces.shape != (structure.num_atoms, 3) or not np.isfinite(forces).all():
                raise ValueError("expected finite Cartesian forces of shape (N, 3)")
        except (ValueError, RuntimeError) as error:
            raise ValueError(f"model {index}: {error}") from error
        predictions.append(forces)
    forces = np.stack(predictions)
    if acquisition is not None:
        acquisition.observe(frame_id, energies, forces, stresses)
    return forces


class ActiveLearningEngine:
    """Screen existing ExtXYZ trajectories with fixed, explicitly supplied models."""

    def __init__(self, params, *, base_dir=None):
        self.params = resolve_active_learning_params(params, base_dir=base_dir)

        self._acquisition = None
        if self.params["property_acquisition"]:
            from .properties import PropertyAcquisition

            self._acquisition = PropertyAcquisition(self.params["property_acquisition"])

    def _neighbors(self, structure):
        quantities = "ijdD" if self.params["descriptor_type"] == "radial_angular" else "ijd"
        return neighbor_list(quantities, structure, self.params["descriptor_cutoff"])

    def _describe(self, structure, pairs):
        descriptor = (_radial_angular_descriptor if self.params["descriptor_type"] == "radial_angular"
                      else _descriptor)
        arguments = (structure, pairs, self.params["descriptor_cutoff"], self.params["descriptor_bins"])
        if self.params["local_coverage_top_k"] is not None:
            return descriptor(*arguments, local=True)
        return descriptor(*arguments)

    def run(self, *, random=False) -> ActiveLearningResult:
        """Evaluate sampled frames and return a bounded, deterministic selection."""
        p = self.params
        models, model_hashes = _load_committee(p)
        if self._acquisition:
            if random:
                raise ValueError("Property acquisition requires active selection")
            self._acquisition.initialize(models)
        trajectory_hashes = tuple(digest_file(path) for path in p["trajectories"])
        records, structures, features = [], {}, {}
        seen = set()
        for source, trajectory in enumerate(p["trajectories"]):
            frame_count = 0
            for frame_index, frame in enumerate(pool_frames(trajectory)):
                frame_count += 1
                if frame_index % p["frame_stride"]:
                    continue
                frame_id = f"trajectory-{source:04d}-frame-{frame_index:08d}"
                record, structure, pairs = self._assess(
                    models, trajectory, frame_index, frame_id, frame)
                self._record_candidate(record, structure, pairs, records, structures,
                                       features, seen)
            if not frame_count:
                raise ValueError(f"Trajectory contains no frames: {trajectory}")
        return self._finish(records, structures, features, model_hashes, trajectory_hashes,
                            random=random)

    def _select_random(self, records):
        """Draw from the screened pool in seeded order, respecting frame spacing."""
        pool = [row for row in records if row.classification in ("candidate", "low_uncertainty")
                and row.selection_status == "not_selected"]
        selected, occupied = [], {}
        for index in np.random.default_rng(self.params["seed"]).permutation(len(pool)):
            row = pool[index]
            previous = occupied.setdefault(row.trajectory, [])
            if all(abs(row.frame_index - old) >= self.params["min_frame_spacing"] for old in previous):
                selected.append(row.candidate_id)
                previous.append(row.frame_index)
                if len(selected) == self.params["budget"]:
                    break
        return selected, dict.fromkeys(selected, "selected_candidate"), {}

    def _record_candidate(self, record, structure, pairs, records, structures, features, seen):
        if record.classification in ("candidate", "low_uncertainty"):
            geometry = (_geometry_key(structure) if self.params["training_reference"]
                        else record.geometry_sha256)
            if geometry in seen:
                record = replace(record, selection_status="duplicate")
            else:
                seen.add(geometry)
                structures[record.candidate_id] = structure
                if record.classification == "candidate" or self.params["training_reference"]:
                    features[record.candidate_id] = self._describe(structure, pairs)
        records.append(record)

    def _finish(self, records, structures, features, model_hashes, trajectory_hashes, *, random=False):
        reference_hash = None
        feedback_hash = None
        distances, local_distances = {}, {}
        if self.params["training_reference"]:
            distances, local_distances, reference_hash = self._training_coverage(records, structures, features)
        if self.params["error_feedback"]:
            records, feedback_hash = self._measure_feedback_distances(records, features, model_hashes, reference_hash)
        if random:
            selected, statuses, audit_strategies = self._select_random(records)
        else:
            selected, statuses, audit_strategies = self._select(records, features, distances, local_distances=local_distances)
        frames = tuple(replace(record, selection_status=statuses.get(
            record.candidate_id, record.selection_status),
            audit_strategy=audit_strategies.get(record.candidate_id)) for record in records)
        by_id = {record.candidate_id: record for record in frames}
        return ActiveLearningResult(dict(self.params), model_hashes, trajectory_hashes, frames,
                                    tuple(by_id[key] for key in selected),
                                    tuple(structures[key] for key in selected), reference_hash,
                                    feedback_hash, None if not self._acquisition else
                                    dict(probes=self._acquisition.summary,
                                         initial_gains=self._acquisition.initial_gains,
                                         gains=self._acquisition.gains,
                                         spent=self._acquisition.spent))

    def _training_coverage(self, records, structures, features):
        """Compare candidate histograms to the nearest training histogram.

        Ordered geometries already labeled are excluded using the label importer's
        geometry key, including equivalent wraps of fractional coordinates.
        """
        reference_path = self.params["training_reference"]
        checksum = digest_file(reference_path)
        training = {}
        for frame in read_frames(reference_path):
            structure = structure_from_frame(frame)
            key = _geometry_key(structure)
            if key not in training:
                training[key] = self._describe(structure, self._neighbors(structure))
        if not training:
            raise ValueError("training_reference contains no configurations")
        if digest_file(reference_path) != checksum:
            raise ValueError("training_reference changed while being read")
        distances, local_distances = {}, {}
        local_k = self.params["local_coverage_top_k"]
        bank = None
        if local_k is not None:
            bank = EnvironmentBank()
            for reference in training.values():
                bank.add(reference)
        for index, record in enumerate(records):
            key = record.candidate_id
            if key not in features:
                continue
            if _geometry_key(structures[key]) in training:
                records[index] = replace(record, selection_status="already_labeled")
                del features[key]
                continue
            if bank is None:
                distance = min(_descriptor_distance(features[key], reference)
                               for reference in training.values())
            else:
                local_distances[key] = bank.nearest(features[key])
                distance = top_k_mean(local_distances[key], local_k)**2
            distances[key] = distance
            records[index] = replace(record, training_descriptor_distance=float(np.sqrt(distance)))
        return distances, local_distances, checksum

    def _measure_feedback_distances(self, records, features, model_hashes, reference_hash):
        weighted = self.params["feedback_weight"] is not None
        anchors, checksum = read_feedback_anchors(
            self.params["error_feedback"], current_models=dict(zip(self.params["model_paths"], model_hashes)),
            training_sha256=reference_hash, lower_threshold=self.params["lower_threshold"],
            inference={key: self.params[key] for key in ("dataset_type", "device", "dtype")},
            with_severity=weighted,
        )
        if not weighted:
            anchors = [(anchor, 1.0) for anchor in anchors]
        descriptors = [(self._describe(anchor, self._neighbors(anchor)), severity)
                       for anchor, severity in anchors]
        if not descriptors:
            return records, checksum
        radius = self.params["feedback_radius"]
        local_k = self.params["local_coverage_top_k"]
        if local_k is not None:
            descriptors = [(EnvironmentBank(anchor), severity) for anchor, severity in descriptors]
        for i, record in enumerate(records):
            key = record.candidate_id
            if record.classification == "low_uncertainty" and key in features:
                if local_k is None:
                    distances = [(float(np.sqrt(_descriptor_distance(features[key], anchor))), severity)
                                 for anchor, severity in descriptors]
                else:
                    # Require both frames' unusual environments to match.
                    bank = EnvironmentBank(features[key])
                    distances = [(max(top_k_mean(anchor.nearest(features[key]), local_k),
                                      top_k_mean(bank.nearest(anchor.environments), local_k)), severity)
                                 for anchor, severity in descriptors]
                strength = (max(severity * max(0.0, 1.0 - distance / radius)
                                for distance, severity in distances) if weighted else None)
                records[i] = replace(record, feedback_descriptor_distance=min(d for d, _ in distances),
                                     feedback_strength=strength)
        return records, checksum

    def _assess(self, models, trajectory, index, frame_id, frame):
        lattice = frame["lattice"]
        if not np.isfinite(lattice).all() or abs(np.linalg.det(lattice)) < 1e-12:
            raise ValueError(f"{trajectory}, frame {index}: invalid lattice")
        target = None
        if self.params["property_budget"]:
            target = frame["info"].get("target_property")
            if not isinstance(target, str) or target not in self.params["property_budget"]:
                raise ValueError(f"{trajectory}, frame {index}: invalid target_property")
        stratum = []
        for key in self.params["stratify_by"]:
            value = frame["info"].get(key)
            if not isinstance(value, (str, int)) or isinstance(value, bool) or not str(value).strip():
                raise ValueError(f"{trajectory}, frame {index}: missing or invalid {key}")
            stratum.append(str(value))
        step = frame["info"].get("step")
        if step is not None:
            if isinstance(step, bool) or not str(step).isdigit():
                raise ValueError(f"{trajectory}, frame {index}: step must be a nonnegative integer")
            step = int(step)
        # Preserve Cartesian input bytes for both the force graph and the
        # geometry digest. A fractional round trip can change one ulp and
        # turn identical pool entries into different candidates across BLASes.
        structure = Structure._from_native(lattice=lattice, coords=frame["positions"],
                              coords_are_cartesian=True, species=frame["elements"],
                              pbc=frame["pbc"],
                              selective_mask=frame["properties"].get("selective_mask"))
        structure.info.update(zip(self.params["stratify_by"], stratum))
        if target is not None:
            structure.info["target_property"] = target
        geometry = _geometry_digest(structure)
        pairs = self._neighbors(structure)
        minimum = self.params["min_distance_angstrom"]
        if minimum is not None and np.any(pairs[2] < minimum):
            record = FrameAssessment(frame_id, trajectory, index, step, geometry,
                                     "invalid_geometry", detail="atomic separation below minimum",
                                     stratum=tuple(stratum) or None, target_property=target)
            return record, structure, pairs
        try:
            predictions = _predict_forces(models, structure, self._acquisition, frame_id)
        except ValueError as error:
            raise ValueError(f"{trajectory}, frame {index}, {error}") from error
        uncertainty = force_disagreement(predictions)
        maximum = float(uncertainty.max())
        if maximum < self.params["lower_threshold"]:
            classification = "low_uncertainty"
        elif maximum < self.params["upper_threshold"]:
            classification = "candidate"
        else:
            classification = "high_uncertainty"
        rms = maximum * np.sqrt(np.mean((uncertainty / maximum) ** 2)) if maximum else 0.0
        record = FrameAssessment(frame_id, trajectory, index, step, geometry,
                                 classification, maximum, float(rms),
                                 int(uncertainty.argmax()), tuple(uncertainty.tolist()),
                                 stratum=tuple(stratum) or None, target_property=target)
        return record, structure, pairs

    def _select(self, records, features, distances, *, local_distances=None):
        p = self.params
        selected, statuses = [], {}
        occupied = {}
        balance = p["balance_trajectories"]
        strata = Counter()
        training_coverage = p["training_reference"] is not None

        def spaced(record):
            return all(abs(record.frame_index - other) >= p["min_frame_spacing"]
                       for other in occupied.get(record.trajectory, ()))

        def accept(record, status):
            if status != "selected_audit":
                strata[record.stratum] += 1
            selected.append(record.candidate_id)
            statuses[record.candidate_id] = status
            occupied.setdefault(record.trajectory, []).append(record.frame_index)

        local_k = p["local_coverage_top_k"]

        def update_distances(record, remaining):
            feature = features[record.candidate_id]
            bank = EnvironmentBank(feature) if local_k is not None else None
            for other in remaining:
                key = other.candidate_id
                if bank is None:
                    distances[key] = min(distances[key], _descriptor_distance(feature, features[key]))
                else:
                    nearest = local_distances[key]
                    np.minimum(nearest, bank.nearest(features[key]), out=nearest)
                    distances[key] = top_k_mean(nearest, local_k)**2

        candidates = [row for row in records if row.classification == "candidate"
                      and row.candidate_id in features]
        disagreement_k = p["disagreement_top_k"]
        # Quarantine and audit eligibility still use the atomic maximum.
        rank_force = {
            row.candidate_id: (row.u_max_ev_per_angstrom if disagreement_k == 1 else
                               top_k_mean(row.u_atom_ev_per_angstrom, disagreement_k))
            for row in candidates
        }
        candidates.sort(key=lambda row: (-rank_force[row.candidate_id], row.candidate_id))
        if training_coverage:
            # Keep the initial scales fixed as coverage distances decrease.
            force_scale = max(rank_force.values(), default=0.0) or 1.0
            distance_scale = np.sqrt(max((distances[r.candidate_id] for r in candidates),
                                         default=0.0)) or 1.0
        audit_pool = [r for r in records if r.classification == "low_uncertainty"
                      and r.selection_status == "not_selected"]
        feedback_weight = p["feedback_weight"]
        weighted = feedback_weight is not None and any(
            record.feedback_strength is not None for record in audit_pool
        )
        if weighted:
            # Keep the original novelty scale as the selected batch grows.
            audit_scale = np.sqrt(max(distances[row.candidate_id] for row in audit_pool)) or 1.0
        audit_budget = min(p["budget"], round(p["budget"] * p["audit_fraction"]))
        audits = []
        audit_strategies = {}
        # Reserve physically spaced audit frames before diversity selection.
        rng = np.random.default_rng(p["seed"])
        random_fraction = p["random_audit_fraction"]
        random_budget = round(audit_budget * random_fraction)
        if 0 < random_fraction < 1:
            if audit_budget == 1:
                random_budget = int(rng.random() < random_fraction)
            elif audit_budget >= 2:
                random_budget = max(1, min(audit_budget - 1, random_budget))
        audit_pool = [audit_pool[index] for index in reversed(rng.permutation(len(audit_pool)))]

        def feedback_priority(record):
            distance = record.feedback_descriptor_distance
            if distance is None:
                return 0.0
            return max(0.0, 1.0 - distance / p["feedback_radius"])

        def audit_order(index):
            record = audit_pool[index]
            balance_priority = -len(occupied.get(record.trajectory, ())) if balance else 0
            distance_squared = distances.get(record.candidate_id, 0.0)
            if weighted:
                novelty = np.sqrt(distance_squared) / audit_scale
                return (balance_priority, novelty + feedback_weight * record.feedback_strength, index)
            return (feedback_priority(record), balance_priority, distance_squared, index)

        def reserve_audit(record, strategy):
            # Charge each label once, including low-disagreement audits.
            # Audits are held out of acquisition ranking, not free observations.
            policy = self._acquisition
            if policy is not None and (policy.costs or policy.limit is not None):
                if not policy.affordable(record.candidate_id):
                    return
                policy.spent += policy.costs.get(record.candidate_id, 1)
            audits.append(record)
            strata[record.stratum] += 1
            audit_strategies[record.candidate_id] = strategy
            occupied.setdefault(record.trajectory, []).append(record.frame_index)
            if training_coverage:
                update_distances(record, audit_pool)
                update_distances(record, candidates)

        # Draw in seeded random order outside feedback neighborhoods, skipping
        # frames that violate temporal spacing with previous draws.
        if random_budget:
            for position in range(len(audit_pool) - 1, -1, -1):
                record = audit_pool[position]
                if feedback_priority(record) == 0.0 and spaced(record):
                    reserve_audit(audit_pool.pop(position), "random")
                    if len(audits) == random_budget:
                        break

        while audit_pool and len(audits) < audit_budget:
            if balance or training_coverage or p["stratify_by"]:
                # The reversed list keeps the original seeded order for ties.
                position = max(range(len(audit_pool)), key=lambda i: (
                    -strata[audit_pool[i].stratum], audit_order(i)))
                record = audit_pool.pop(position)
            else:
                record = audit_pool.pop()
            if spaced(record):
                if feedback_priority(record) > 0 and (not weighted or feedback_weight > 0):
                    strategy = "targeted"
                elif balance or training_coverage:
                    strategy = "coverage"
                else:
                    strategy = "random"
                reserve_audit(record, strategy)

        remaining = p["budget"] - len(audits)
        quota = p["property_budget"].copy()
        if not training_coverage:
            distances = dict.fromkeys((record.candidate_id for record in candidates), np.inf)

        def selection_score(record):
            distance_squared = distances[record.candidate_id]
            if not training_coverage:
                return distance_squared
            return 0.5 * (rank_force[record.candidate_id] / force_scale
                          + np.sqrt(distance_squared) / distance_scale)

        while candidates and len(selected) < remaining:
            candidates = [record for record in candidates if spaced(record)
                          and (not self._acquisition or
                               self._acquisition.affordable(record.candidate_id))
                          and (not quota or quota[record.target_property] > 0)]
            if not candidates:
                break
            record = max(candidates, key=lambda item: (
                -strata[item.stratum],
                -len(occupied.get(item.trajectory, ())) if balance else 0,
                self._acquisition.utility(item.candidate_id) if self._acquisition else 0,
                selection_score(item),
            ))
            candidates.remove(record)
            if self._acquisition:
                self._acquisition.select(record.candidate_id)
            accept(record, "selected_candidate")
            if quota:
                quota[record.target_property] -= 1
            update_distances(record, candidates)
        for record in audits:
            accept(record, "selected_audit")
        return selected, statuses, audit_strategies
