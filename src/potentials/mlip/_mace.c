/* Serial float64 kernels for frozen MACE inference. Tensor storage is
 * owned by Torch. No OpenMP runtime, global workspace or fast math. */
#include <stdint.h>

/* Feature axes in memory are [atom, component, channel]. For a given
 * channel c, y[o] += w[c] x[i] x[j] x[k]. Missing factors are one.
 * Each ordered triple is retained. E.g. d(x[i]^3)/dx[i] has THREE terms.
 * An upstream adjoint selects a vector-Jacobian product instead of y.
 * All features are in the checkpoint basis. No unit conversion here. */
void canvas_product(int64_t n, int64_t d, int64_t channels, int64_t outputs,
                    int64_t rows, const int64_t *index, const double *weight,
                    const double *x, const double *upstream, double *restrict dst)
{
    for (int64_t b = 0; b < n; ++b) {
        const double *node = x + b * d * channels;
        double *result = dst + b * (upstream ? d : outputs) * channels;
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t *t = index + r * 4;
            const double *w = weight + r * channels;
            const double *a = node + t[1] * channels;
            const double *v = t[2] < 0 ? 0 : node + t[2] * channels;
            const double *z = t[3] < 0 ? 0 : node + t[3] * channels;
            if (!upstream) {
                double *y = result + t[0] * channels;
                for (int64_t c = 0; c < channels; ++c) {
                    double value = w[c];
                    if (z) value *= z[c];
                    if (v) value *= v[c];
                    y[c] += value * a[c];
                }
            } else {
                const double *g = upstream + (b * outputs + t[0]) * channels;
                double *da = result + t[1] * channels;
                double *dv = v ? result + t[2] * channels : 0;
                double *dz = z ? result + t[3] * channels : 0;
                for (int64_t c = 0; c < channels; ++c) {
                    double q = g[c] * w[c];
                    if (z) {
                        dz[c] += q * a[c] * v[c];
                        q *= z[c];
                    }
                    if (v) {
                        dv[c] += q * a[c];
                        q *= v[c];
                    }
                    da[c] += q;
                }
            }
        }
    }
}

/* For channel-preserving uvu paths, accumulate the equivariant product
 * directly into the receiver. Rows hold (input offset, input stride,
 * harmonic, weight offset, output offset, output stride). Channel c is
 * contiguous in w. No [edges, output width] message or adjoint is needed.
 * The reverse pass differentiates source features, spherical harmonics
 * and radial weights, including repeated endpoints and periodic loops. */
int canvas_message(int64_t n, int64_t edges, int64_t channels, int64_t inputs,
                   int64_t harmonics, int64_t width, int64_t outputs, int64_t rows,
                   const int64_t *routes, const double *scale, const int64_t *ends,
                   const double *x, const double *y, const double *w,
                   const double *grad, double *restrict out,
                   double *restrict dy, double *restrict dw)
{
    for (int64_t e = 0; e < edges; ++e) {
        const int64_t i = ends[e], j = ends[edges + e];
        if (i < 0 || i >= n || j < 0 || j >= n) return -1;
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t *p = routes + 6 * r;
            const int64_t a = i * inputs + p[0], b = e * harmonics + p[2];
            const int64_t h = e * width + p[3], k = j * outputs + p[4];
            const double f = y[b] * scale[r];
            if (!grad) {
                for (int64_t c = 0; c < channels; ++c)
                    out[k + c*p[5]] += (x[a + c*p[1]] * w[h + c]) * f;
            } else {
                double sum = 0.;
                for (int64_t c = 0; c < channels; ++c) {
                    const double g = grad[k + c*p[5]];
                    const double v = x[a + c*p[1]];
                    out[a + c*p[1]] += (g * f) * w[h + c];
                    dw[h + c] += (g * f) * v;
                    sum += g * (v * w[h + c]);
                }
                dy[b] += scale[r] * sum;
            }
        }
    }
    return 0;
}

/* Reverse over reverse for Cartesian Hessian products. Differentiate
 * v . (J(x)^T g) with respect to BOTH x and g. For y = w*a*b*z,
 * dx[a] += g*w*(v[b]*z + b*v[z]), dg += w*(v[a]*b*z + ...).
 * Repeated indices contribute separately. A missing factor has value
 * one and zero tangent. These are contractions in feature space; the
 * caller handles Cartesian units and all outer chain-rule factors. */
void canvas_product_second(int64_t n, int64_t d, int64_t channels, int64_t outputs,
                           int64_t rows, const int64_t *index, const double *weight,
                           const double *x, const double *g, const double *v,
                           double *restrict dx, double *restrict dg)
{
    for (int64_t atom = 0; atom < n; ++atom) {
        const int64_t start = atom * d * channels;
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t *t = index + 4 * r;
            const int64_t o = (atom * outputs + t[0]) * channels;
            const int64_t i = start + t[1] * channels;
            const int64_t j = start + t[2] * channels;
            const int64_t k = start + t[3] * channels;
            const double *w = weight + r * channels;
            for (int64_t c = 0; c < channels; ++c) {
                const double a = x[i+c], u = v[i+c];
                const double b = t[2] < 0 ? 1. : x[j+c];
                const double h = t[2] < 0 ? 0. : v[j+c];
                const double z = t[3] < 0 ? 1. : x[k+c];
                const double s = t[3] < 0 ? 0. : v[k+c];
                const double q = g[o+c] * w[c];
                dg[o+c] += w[c] * (u*b*z + a*h*z + a*b*s);
                dx[i+c] += q * (h*z + b*s);
                if (t[2] >= 0) dx[j+c] += q * (u*z + a*s);
                if (t[3] >= 0) dx[k+c] += q * (u*b + a*h);
            }
        }
    }
}
