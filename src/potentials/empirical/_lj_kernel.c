/* Optional runtime-compiled 12-6 Lennard-Jones energy/force kernel.
 *
 * Built on first use by _lj_kernel.py with a C compiler into a cache
 * directory; if compilation/loading fails, LennardJonesPotential falls back
 * to the pure NumPy implementation. This file intentionally contains no
 * periodic-image handling: periodic structures continue to use the NumPy
 * image-enumeration path.
 */

#include <float.h>
#include <math.h>

/* Each unordered pair is visited once. U = 4 eps (s^12 - s^6) - shift,
 * s = sigma/r. F_i = 24 eps (2 s^12 - s^6) (r_i-r_j)/r^2 = -F_j.
 * Coordinates are Cartesian Angstrom, energy eV, forces eV/Angstrom.
 * Return 2 for an ambiguous threshold so the original NumPy comparison
 * decides. The caller discards the entire partial buffer in that case. */
static int rows(const double *pos, int n, int lo, int hi, double epsilon,
                double sigma, double cutoff, double v_shift,
                double *energy, double *forces)
{
    int i, j;
    const double s2 = sigma * sigma;
    const double rc2 = cutoff * cutoff;
    const double overlap2 = 1e-20;
    double total = 0.0;

    for (i = lo; i < hi; ++i) {
        const double xi = pos[3 * i];
        const double yi = pos[3 * i + 1];
        const double zi = pos[3 * i + 2];
        double fix = 0.0;
        double fiy = 0.0;
        double fiz = 0.0;

        for (j = i + 1; j < n; ++j) {
            const double dx = xi - pos[3 * j];
            const double dy = yi - pos[3 * j + 1];
            const double dz = zi - pos[3 * j + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;

            /*
             * The C and NumPy squared norms can round differently. Near
             * either discontinuity let NumPy make the original comparison.
             * The guard changes neither threshold nor the pair potential.
             */
            if (fabs(r2 - rc2) <= 8 * DBL_EPSILON * rc2 ||
                fabs(r2 - overlap2) <= 8 * DBL_EPSILON * overlap2) {
                return 2;
            }
            if (r2 < overlap2) {
                return 1;
            }
            if (r2 >= rc2) {
                continue;
            }
            const double inv_r2 = 1.0 / r2;
            const double sr2 = s2 * inv_r2;
            const double sixth = sr2 * sr2 * sr2;
            const double sixth2 = sixth * sixth;

            total += 4.0 * epsilon * (sixth2 - sixth) - v_shift;

            const double coef = 24.0 * epsilon * (2.0 * sixth2 - sixth) * inv_r2;
            const double fx = coef * dx;
            const double fy = coef * dy;
            const double fz = coef * dz;

            fix += fx;
            fiy += fy;
            fiz += fz;
            forces[3 * j] -= fx;
            forces[3 * j + 1] -= fy;
            forces[3 * j + 2] -= fz;
        }
        forces[3 * i] += fix;
        forces[3 * i + 1] += fiy;
        forces[3 * i + 2] += fiz;
    }

    *energy = total;
    return 0;
}

int canvas_lj_energy_forces(const double *pos, int n, double epsilon,
                            double sigma, double cutoff, double v_shift,
                            double *energy, double *forces)
{
    int i;
    if (n < 0 || energy == 0 || (n > 0 && (pos == 0 || forces == 0))) {
        return 1;
    }
    for (i = 0; i < n; ++i) {
        forces[3 * i] = 0.0;
        forces[3 * i + 1] = 0.0;
        forces[3 * i + 2] = 0.0;
    }

    return rows(pos, n, 0, n, epsilon, sigma, cutoff, v_shift, energy, forces);
}

#ifdef _OPENMP
#include "_omp.h"

int canvas_probe(void)
{
    int ready = 0;
    #pragma omp parallel num_threads(1)
    {
        ready = omp_get_thread_num() == 0;
    }
    return ready;
}

int canvas_lj(int threads, int64_t *work, const double *pos, int64_t n,
              double epsilon, double sigma, double cutoff, double shift,
              double *energy, double *forces)
{
    /* A fixed number of disjoint strips makes merging schedule-independent.
     * Strip boundaries invert the triangular cumulative pair count.
     * Cap private force storage at 64 MiB, independent of the team size. */
    if (n <= 0 || n > INT32_MAX / 3) return -1;
    const size_t width = 3 * n;
    int strips = (int)((64u << 20) / (width * sizeof(double)));
    if (strips > 32) strips = 32;
    if (strips > n) strips = (int)n;
    if (!strips) return -2;
    double *private_f = calloc(strips * width, sizeof(double));
    if (!private_f) return -2;
    double sums[32] = {0};
    int status[32] = {0}, edge[33];
    for (int k = 0; k <= strips; ++k)
        edge[k] = (int)(n * (1.0 - sqrt(1.0 - (double)k / strips)));
    #pragma omp parallel TEAM(threads)
    {
        int64_t pairs = 0;
        CANVAS_FOR
        for (int k = 0; k < strips; ++k) {
            int a = edge[k], b = edge[k+1];
            status[k] = rows(pos, (int)n, a, b, epsilon, sigma, cutoff, shift,
                             &sums[k], private_f + k * width);
            pairs += (b - a) * (2*n - a - b - 1) / 2;
        }
        work[omp_get_thread_num()] = pairs;
    }
    int result = 0;
    *energy = 0.0;
    for (int k = 0; k < strips; ++k) {
        if (status[k] && !result) result = status[k];
        *energy += sums[k];
        for (size_t i = 0; i < width; ++i)
            forces[i] += private_f[k * width + i];
    }
    free(private_f);
    if (result) return result;
    if (!isfinite(*energy)) return -3;
    for (size_t i = 0; i < width; ++i)
        if (!isfinite(forces[i])) return -3;
    return 0;
}
#endif
