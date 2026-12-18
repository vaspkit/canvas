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

int canvas_lj_energy_forces(const double *pos, int n, double epsilon,
                            double sigma, double cutoff, double v_shift,
                            double *energy, double *forces)
{
    int i, j;
    const double s2 = sigma * sigma;
    const double rc2 = cutoff * cutoff;
    const double overlap2 = 1e-20;
    double total = 0.0;

    if (n < 0 || energy == 0 || (n > 0 && (pos == 0 || forces == 0))) {
        return 1;
    }
    for (i = 0; i < n; ++i) {
        forces[3 * i] = 0.0;
        forces[3 * i + 1] = 0.0;
        forces[3 * i + 2] = 0.0;
    }

    for (i = 0; i < n; ++i) {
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
