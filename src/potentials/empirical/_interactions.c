/* Independent images, tabulated EAM samples and directed angular derivatives.
 * The Python caller owns all storage. A call boundary separates EAM density,
 * embedding and pair derivatives, so no partially accumulated density is read. */
#include "_omp.h"

int canvas_images(int threads, int64_t *work, int64_t n, int64_t atoms,
                  const double *xyz, const int64_t *i, const int64_t *j,
                  const double *translations, double *dr)
{
    int error = 0;
    #pragma omp parallel TEAM(threads) reduction(|:error)
    {
        int64_t done = 0;
        CANVAS_FOR
        for (int64_t k = 0; k < n; ++k) {
            if (i[k] < 0 || j[k] < 0 || i[k] >= atoms || j[k] >= atoms) {
                error = 1;
                continue;
            }
            /* D_ij = x_j - x_i + S_ij A, Cartesian Angstrom. S_ij A is
             * evaluated by the same matrix product as in the original path. */
            for (int d = 0; d < 3; ++d)
                dr[3*k+d] = xyz[3*j[k]+d] - xyz[3*i[k]+d] + translations[3*k+d];
            ++done;
        }
        work[omp_get_thread_num()] = done;
    }
    return -error;
}

int canvas_spline(int threads, int64_t *work, int64_t n, int64_t rows,
                  int64_t cols, const int64_t *row, const double *x,
                  double inverse, const double *base, const double *lin,
                  const double *quad, const double *cube, double *y, double *dy)
{
    int error = 0;
    #pragma omp parallel TEAM(threads) reduction(|:error)
    {
        int64_t done = 0;
        CANVAS_FOR
        for (int64_t i = 0; i < n; ++i) {
            double u = x[i] * inverse;
            if (!isfinite(u) || row[i] < 0 || row[i] >= rows) {
                error = 1;
                continue;
            }
            /* Dimensionless t and fixed Hermite coefficients. Retain the
             * upper clamp and lower extrapolation of the EAM table reader.
             * dy has table units per Angstrom (or per density unit). */
            int64_t k = u <= 0 ? 0 : (u >= cols-1 ? cols-1 : (int64_t)u);
            double t = fmin(u-k, 1.0);
            int64_t m = row[i]*cols+k;
            double a = lin[m], b = quad[m], c = cube[m];
            y[i] = ((c*t+b)*t+a)*t+base[m];
            dy[i] = ((3*c*t+2*b)*t+a)*inverse;
            if (!isfinite(y[i]) || !isfinite(dy[i])) error = 1;
            ++done;
        }
        work[omp_get_thread_num()] = done;
    }
    return -error;
}

int canvas_angles(int threads, int64_t *work, int64_t n, int64_t bonds,
                  const double *unit, const double *r, const int64_t *first,
                  const int64_t *second, const double *cosine, const double *du,
                  double *out)
{
    /* For each directed pair a,b, dU/dr_a = (dU/dcos)/|r_a| *
     * (u_b - cos(theta) u_a) in eV/Angstrom. A bond owns its gradient.
     * Bucket both endpoints stably so both passes retain NumPy add.at order.
     * Workspace is O(n + bonds) for the existing central-atom block. */
    int64_t *offset = calloc(2*bonds+1, sizeof(int64_t));
    int64_t *order = malloc(n * sizeof(int64_t));
    if (!offset || !order) {
        free(offset);
        free(order);
        return -1;
    }
    int64_t *next = offset+bonds+1;
    int error = 0;
    for (int side = 0; side < 2; ++side) {
        const int64_t *a = side ? second : first;
        const int64_t *b = side ? first : second;
        for (int64_t k = 0; k <= bonds; ++k) offset[k] = 0;
        for (int64_t k = 0; k < n; ++k) {
            if (a[k] < 0 || a[k] >= bonds || b[k] < 0 || b[k] >= bonds) {
                free(offset);
                free(order);
                return -2;
            }
            ++offset[a[k]+1];
        }
        for (int64_t k = 0; k < bonds; ++k) {
            offset[k+1] += offset[k];
            next[k] = offset[k];
        }
        for (int64_t k = 0; k < n; ++k) order[next[a[k]]++] = k;
        #pragma omp parallel TEAM(threads) reduction(|:error)
        {
            int64_t done = 0;
            CANVAS_FOR
            for (int64_t i = 0; i < bonds; ++i) {
                for (int64_t m = offset[i]; m < offset[i+1]; ++m) {
                    int64_t k = order[m];
                    double s = du[k]/r[i];
                    for (int d = 0; d < 3; ++d)
                        out[3*i+d] += s*(unit[3*b[k]+d]-cosine[k]*unit[3*i+d]);
                    ++done;
                }
                for (int d = 0; d < 3; ++d)
                    if (!isfinite(out[3*i+d])) error = 1;
            }
            work[omp_get_thread_num()] += done;
        }
    }
    free(offset);
    free(order);
    return -error;
}
