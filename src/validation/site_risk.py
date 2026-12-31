"""Online diagnostics for the actual driver, separate from committee means."""

from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from canvas.active_learning.labeling import read_reference
from canvas.active_learning.reliability import calibrate_groups
from canvas.io.json_files import digest_file, read_json
from canvas.md.neighborlist import neighbor_list
from canvas.potentials.ensemble import force_disagreement

from .confidence import _distances, _features
from .confidence_errors import _committee
from .domain import _key


class SiteRisk:
    """Freeze the reference and calibration evidence for one driver version."""

    def __init__(self, model, committee, policy, known):
        self.model = model
        self.p = policy
        from canvas.active_learning.labeling import structure_from_frame
        from canvas.io.extxyz import read_frames

        self.references = []
        if policy.get("risk_mahalanobis"):
            self.references = [
                structure_from_frame(r) for r in read_frames(policy["risk_reference"])
            ]
        self.latent = None
        self.rows = []
        self.scores = {}
        if not policy.get("risk_site_labels"):
            return
        labels = read_reference(policy["risk_site_labels"], allow_missing_energy=True)
        groups = read_json(policy["risk_site_groups"])
        if (not isinstance(groups, list) or len(groups) != len(labels)
                or not all(isinstance(g, str) and g.strip() for g in groups)):
            raise ValueError("Supply one independent source ID per calibration frame")
        for key in ("risk_site_labels", "risk_site_groups"):
            policy[key + "_sha256"] = digest_file(policy[key])
        blocked = set(known)
        samples = defaultdict(list)
        for label, source in zip(labels, groups):
            cell = label.structure
            geom = _key(cell)
            if geom in blocked:
                raise ValueError("Repeated or training geometry in site calibration")
            blocked.add(geom)
            self.rows.append(cell)
            forces = model.compute(cell.copy(), compute_stress=False)[1]
            error = np.linalg.norm(np.asarray(forces) - label.forces, axis=1)
            spread = (force_disagreement(_committee(committee, cell))
                      if committee else np.zeros(len(cell)))
            for symbol, residual, std in zip(cell.elements, error, spread, strict=True):
                samples[symbol].append((float(residual), float(std), source))
        for symbol, records in samples.items():
            errors, spreads, ids = zip(*records)
            self.scores[symbol] = calibrate_groups(
                [dict(force=x) for x in errors], [dict(force=x) for x in spreads],
                list(ids), {"force": policy["risk_force_ev_a"]},
                policy["risk_coverage"],
            )

    def check(self, cell, spread):
        """Return per-site diagnostics in original order and all violated rules."""
        references = self.references
        p = self.p
        causes = set()
        sites = [dict(index=i, element=s) for i, s in enumerate(cell.elements)]
        limit = p.get("risk_min_distance_a")
        if limit:
            i, d = neighbor_list("id", cell, limit)
            for index, distance in zip(i, d):
                site = sites[index]
                site["min_distance_a"] = min(float(distance), site.get(
                    "min_distance_a", limit))
                if distance < limit:
                    causes.add("short_contact")
        if self.rows or p.get("risk_mahalanobis"):
            mode = p.get("risk_features", "local")
            if mode == "mace":
                if self.latent is None:
                    self.latent = _features(self.model, references + self.rows,
                                            mode, p["risk_cutoff_a"])
                query = _features(self.model, [cell], mode, p["risk_cutoff_a"])
                matrix = np.vstack([self.latent, query])
            else:
                matrix = _features(self.model, references + self.rows + [cell],
                                   mode, p["risk_cutoff_a"])
            if not np.isfinite(matrix).all():
                raise ValueError("Nonfinite local features")
            bank = np.asarray([s for ref in references for s in ref.elements])
            labels = np.asarray([s for ref in self.rows for s in ref.elements])
            x = matrix[-len(cell):]
            for symbol in sorted(set(cell.elements)):
                idx = np.flatnonzero(np.asarray(cell.elements) == symbol)
                if p.get("risk_mahalanobis"):
                    subset = matrix[:len(bank)][bank == symbol]
                    if not len(subset):
                        causes.add("unknown_species")
                    else:
                        distances = _distances(subset, x[idx], 1, 1e-6)["mahalanobis"]
                        for j, distance in zip(idx, distances):
                            sites[j]["mahalanobis"] = float(distance)
                            if distance >= p["risk_mahalanobis"]:
                                causes.add("feature_extrapolation")
                if not self.rows:
                    continue
                score = self.scores.get(symbol)
                if not score or "correction" not in score:
                    causes.add("insufficient_calibration")
                    continue
                subset = matrix[len(bank):-len(cell)][labels == symbol]
                _, nearest = cKDTree(subset).query(x[idx])
                for j, k in zip(idx, nearest):
                    # The nearest observed residual is descriptive. Only the
                    # source-group quantile plus site spread sets the bound.
                    bound = (float(spread[j]) + score["correction"]
                             * p["risk_force_ev_a"])
                    sites[j].update(estimate_ev_a=score["errors"][k]["force"],
                                    bound_ev_a=bound)
                    if bound >= p["risk_force_ev_a"]:
                        causes.add("driver_force_bound")
        return sites, sorted(causes)
