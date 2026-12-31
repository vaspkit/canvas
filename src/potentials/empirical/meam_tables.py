"""Read metal-unit MEAM files and tabulate screened reference pair energies."""

import re
import shlex

import numpy as np

# Coordination, second shell radius ratio, screening multiplicity and shape.
SHELLS = {
    "dia": (4, np.sqrt(8 / 3), 1, 32 / 9),
    "fcc": (12, np.sqrt(2), 4, 0),
    "bcc": (8, 2 / np.sqrt(3), 4, 0),
    "hcp": (12, np.sqrt(2), 4, 1 / 3),
    "b2": (8, 2 / np.sqrt(3), 4, 0),
    "b1": (6, np.sqrt(2), 2, 0),
}


def _text(path):
    text = path.read_text(encoding="utf-8")
    if any(u.lower() != "metal" for u in re.findall(r"UNITS:\s*(\S+)", text)):
        raise ValueError(f"{path}: MEAM requires metal units")
    return text


def _factor(g, ibar):
    if ibar == 1:
        return np.exp(g / 2)
    if ibar == 3:
        return 2 / (1 + np.exp(-g))
    if ibar == -5:
        return np.sign(1 + g) * np.sqrt(abs(1 + g))
    return np.sqrt(1 + g)


class Tables:
    """Parameter indices follow the explicit library order, including unused rows."""

    def __init__(self, library, model, labels):
        words = shlex.split(_text(library), comments=True)
        if len(words) % 19:
            raise ValueError("Expected 19 fields per MEAM library entry")
        records = {}
        for k in range(0, len(words), 19):
            records.setdefault(words[k], words[k + 1 : k + 19])
        if (
            not labels
            or len(set(labels)) != len(labels)
            or set(labels) - records.keys()
        ):
            raise ValueError("Supply distinct meam_elements in parameter-file order")
        self.lat = [records[x][0].lower() for x in labels]
        data = np.array([records[x][1:] for x in labels], float)
        if not np.isfinite(data).all():
            raise ValueError("Nonfinite library entry")
        self.z, self.atomic, _, alpha = data.T[:4]
        self.beta = data[:, 4:8]
        alat, ec, self.scale, t0 = data.T[8:12]
        self.t = data[:, 12:15]
        self.rho, self.ibar = data.T[-2:]
        re0 = alat * np.array(
            [
                {
                    "fcc": 1 / np.sqrt(2),
                    "bcc": np.sqrt(3) / 2,
                    "hcp": 1,
                    "dia": np.sqrt(3) / 4,
                }.get(x, 1)
                for x in self.lat
            ]
        )
        n = len(labels)
        self.options = dict(
            rc=4.0, delr=0.1, augt1=1, ialloy=0, erose_form=0, bkgd_dyn=0, emb_lin_neg=0
        )
        self.p = {
            key: np.full((n, n), float(v))
            for key, v in dict(nn2=0, zbl=1, attrac=0, repuls=0, delta=0).items()
        }
        for key, v in [("re", re0), ("alpha", alpha), ("Ec", ec)]:
            self.p[key] = np.diag(v)
        self.p["lattce"] = np.diag(np.array(self.lat, dtype="U8"))
        self.p["rho0"] = self.rho
        self.p["Cmin"] = np.full((n, n, n), 2.0)
        self.p["Cmax"] = np.full((n, n, n), 2.8)
        text = _text(model)
        if not any(line.split("#")[0].strip() for line in text.splitlines()):
            raise ValueError("Empty MEAM parameter file")
        for line in text.splitlines():
            line = line.split("#")[0].strip()
            if line:
                self._read(line, n)
        o = self.options
        if (
            not 0 < o["delr"] <= o["rc"]
            or o["ialloy"] not in (0, 1, 2)
            or o["erose_form"] not in (0, 2)
            or any(o[k] not in (0, 1) for k in ("augt1", "bkgd_dyn", "emb_lin_neg"))
            or any(not np.isin(self.p[k], [0, 1]).all() for k in ("nn2", "zbl"))
            or np.any(self.p["Cmax"] <= self.p["Cmin"])
            or np.any(t0 != 1)
            or np.any(self.rho <= 0)
        ):
            raise ValueError("Invalid or unsupported MEAM parameter combination")
        self.t[:, 0] += 0.6 * o["augt1"] * self.t[:, 2]
        self.re = self.p["re"].diagonal()
        self.ec = self.p["Ec"].diagonal()
        self.background = self.rho * self.z
        self.dr = 1.1 * o["rc"] / 1000
        self.tables = {}

    def _read(self, line, n):
        match = re.fullmatch(r"(\w+)(?:\(([\d, ]+)\))?\s*=\s*(\S+)", line)
        if not match:
            raise ValueError(f"Invalid MEAM parameter: {line}")
        key, indices, value = match.groups()
        if key != "lattce":
            value = float(value)
            if not np.isfinite(value):
                raise ValueError(line)
        else:
            value = value.strip("'\u0022").lower()
        if indices is None and key in self.options:
            self.options[key] = value
            return
        if not indices or key not in self.p:
            raise ValueError(f"Unsupported MEAM setting: {line}")
        idx = tuple(int(v) - 1 for v in indices.split(","))
        if len(idx) != self.p[key].ndim or min(idx) < 0 or max(idx) >= n:
            raise ValueError(f"Check meam_elements order and length: {line}")
        if len(idx) > 1:
            idx = (*sorted(idx[:2]), *idx[2:])
            self.p[key][(idx[1], idx[0], *idx[2:])] = value
        self.p[key][idx] = value

    def shell(self, i, j):
        """Effective second-shell coordination in the reference lattice."""
        z, ratio, count, _ = SHELLS[self.p["lattce"][i, j]]
        lo, hi = (self.p[k][i, i, j] for k in ("Cmin", "Cmax"))
        x = np.clip((4 / ratio**2 - 1 - lo) / (hi - lo), 0, 1)
        weight = (1 - (1 - x) ** 4) ** (2 * count)
        return ratio, self.p["nn2"][i, j] * (12 if z in (4, 6) else 6) * weight

    def prepare(self, active):
        """Build only tables needed for the requested chemical species."""
        for i in active:
            lat = self.lat[i]
            if (
                lat not in ("fcc", "bcc", "hcp", "dia")
                or self.p["lattce"][i, i] != lat
                or self.ibar[i] not in (0, 1, 3, 4, -5)
                or self.z[i] != SHELLS[lat][0]
                or self.re[i] <= 0
                or self.ec[i] <= 0
            ):
                raise ValueError(f"Unsupported MEAM library row {i+1}: {lat}")
            if not self.options["bkgd_dyn"]:
                ratio, w = self.shell(i, i)
                g = self.t[i, 2] * SHELLS[lat][3] / self.z[i] ** 2
                factor = _factor(g, self.ibar[i]) if self.ibar[i] > 0 else 1.0
                self.background[i] = (
                    factor
                    * self.rho[i]
                    * (self.z[i] + w * np.exp(-self.beta[i, 0] * (ratio - 1)))
                )
        for i in active:
            for j in active:
                if i > j or (i, j) in self.tables:
                    continue
                if i != j:
                    if self.p["lattce"][i, j] not in ("b1", "b2", "dia"):
                        raise ValueError("Mixed MEAM pairs require B1, B2 or diamond")
                    for key in ("Ec", "alpha", "re"):
                        a = self.p[key]
                        if not a[i, j]:
                            a[i, j] = a[j, i] = (a[i, i] + a[j, j]) / 2 - (
                                self.p["delta"][i, j] if key == "Ec" else 0
                            )
                self.tables[i, j] = self.tables[j, i] = self._table(i, j)

    def _base(self, r, i, j):
        p = self.p
        z, _, _, shape = SHELLS[p["lattce"][i, j]]
        u = r / p["re"][i, j]
        x = p["alpha"][i, j] * (u - 1)
        c = np.where(x < 0, p["repuls"][i, j], p["attrac"][i, j])
        if self.options["erose_form"] == 0:
            c = c / u
        energy = -2 * p["Ec"][i, j] * (1 + x + c * x**3) * np.exp(-x)
        for a, b in ((i, j), (j, i)):
            ratio, w = self.shell(a, b)
            density = z * self.rho[b] * np.exp(-self.beta[b, 0] * (r / self.re[b] - 1))
            density += (
                w
                * self.rho[a]
                * np.exp(-self.beta[a, 0] * (ratio * r / self.re[a] - 1))
            )
            norm = density / self.background[a]
            if shape:
                third = self.rho[b] * np.exp(-self.beta[b, 3] * (r / self.re[b] - 1))
                gamma = self.t[b, 2] * shape * (third / np.maximum(density, 1e-14)) ** 2
                norm *= _factor(np.where(density < 1e-14, 0, gamma), self.ibar[a])
            term = np.where(
                norm > 0,
                norm * np.log(np.maximum(norm, 1e-300)),
                -norm * self.options["emb_lin_neg"],
            )
            energy -= self.scale[a] * self.ec[a] * term
        return energy / z

    def _pure(self, r, i):
        ratio, w = self.shell(i, i)
        result = self._base(r, i, i)
        if w:
            for m in range(1, 11):
                result += (-w / self.z[i]) ** m * self._base(r * ratio**m, i, i)
        return result

    def _table(self, i, j):
        r = np.arange(1, 1000) * self.dr
        p = self.p
        if i == j:
            phi = self._pure(r, i)
        else:
            phi = self._base(r, i, j)
            for a, b in ((i, j), (j, i)):
                ratio, w = self.shell(a, b)
                if w:
                    phi -= (
                        w
                        * self._pure(r * ratio, a)
                        / (2 * SHELLS[p["lattce"][i, j]][0])
                    )
        if p["zbl"][i, j]:
            x = p["alpha"][i, j] * (r / p["re"][i, j] - 1)
            blend = (1 - (1 - np.clip((x + 3) / 2, 0, 1)) ** 4) ** 2
            a, b = self.atomic[[i, j]]
            d = r * (a**0.23 + b**0.23) / 0.4685
            zbl = sum(
                c * np.exp(-k * d)
                for c, k in zip(
                    [0.028171, 0.28022, 0.50986, 0.18175],
                    [0.20162, 0.40290, 0.94229, 3.1998],
                )
            )
            phi = blend * phi + (1 - blend) * 14.3997 * a * b * zbl / r
        phi = np.r_[1.000001 if p["zbl"][i, j] else 0.0, phi]
        slope = np.gradient(phi)
        slope[2:-2] = (phi[:-4] - phi[4:] + 8 * (phi[3:-1] - phi[1:-3])) / 12
        slope[-1] = 0
        if not np.isfinite(phi).all() or not np.isfinite(slope).all():
            raise ValueError(f"Nonfinite MEAM pair table for indices {i+1}, {j+1}")
        return np.stack((phi, slope), axis=1)
