"""Tabulated interpolation for LAMMPS EAM in metal units."""

import numpy as np

from canvas.core import _native


def resample(values, source_step, grid):
    """Four-point interpolation onto the common funcfl grid."""
    u = grid / source_step
    k = np.clip(u.astype(int), 1, len(values) - 3)
    t = np.minimum(u - k, 2.0)
    return (
        -t*(t-1)*(t-2)*values[k-1]/6
        + (t*t-1)*(t-2)*values[k]/2
        - t*(t+1)*(t-2)*values[k+1]/2
        + t*(t*t-1)*values[k+2]/6
    )


class EAMSpline:
    """Cubic Hermite segments with the LAMMPS finite-difference slopes."""

    def __init__(self, values, spacing):
        self.inverse_spacing = 1.0 / spacing
        self.values = values[..., :-1]
        slopes = np.empty_like(values)
        slopes[..., 0] = values[..., 1] - values[..., 0]
        slopes[..., -1] = values[..., -1] - values[..., -2]
        slopes[..., 1] = (values[..., 2] - values[..., 0]) / 2
        slopes[..., -2] = (values[..., -1] - values[..., -3]) / 2
        slopes[..., 2:-2] = (
            values[..., :-4] - values[..., 4:]
            + 8*(values[..., 3:-1] - values[..., 1:-3])
        ) / 12
        self.linear = slopes[..., :-1]
        delta = np.diff(values, axis=-1)
        self.quadratic = 3*delta - 2*self.linear - slopes[..., 1:]
        self.cubic = self.linear + slopes[..., 1:] - 2*delta

    def evaluate(self, lookup, x, derivative=False):
        return self._evaluate(lookup, x, derivative, False)

    def _value_derivative(self, lookup, x):
        return self._evaluate(lookup, x, True, True)

    def _evaluate(self, lookup, x, derivative, both):
        if (both and isinstance(x, np.ndarray) and x.ndim == 1
                and x.dtype == self.values.dtype == np.float64
                and all(isinstance(i, np.ndarray) and i.shape == x.shape
                        and i.dtype == np.int64 for i in lookup)):
            native = _native.select("spline", x.size >= 4096)
            if native:
                shape, cols = self.values.shape[:-1], self.values.shape[-1]
                rows = np.ravel_multi_index(lookup, shape)
                tables = (self.values, self.linear, self.quadratic, self.cubic)
                y, dy = np.empty_like(x), np.empty_like(x)
                native(x.size, self.values.size // cols, cols, rows,
                       np.ascontiguousarray(x), float(self.inverse_spacing),
                       *map(np.ascontiguousarray, tables), y, dy)
                return y, dy
        u = x * self.inverse_spacing
        k = np.clip(u, 0, self.values.shape[-1] - 1).astype(np.intp)
        t = np.minimum(u - k.astype(u.dtype, copy=False), 1.0)
        index = (*lookup, k)
        a, b, c = self.linear[index], self.quadratic[index], self.cubic[index]
        if derivative:
            slope = ((3*c*t + 2*b)*t + a) * self.inverse_spacing
            if not both:
                return slope
        value = ((c*t + b)*t + a)*t + self.values[index]
        return (value, slope) if both else value
