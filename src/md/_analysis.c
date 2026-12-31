/* Offline analysis. Each lag owns the entire set of time origins and
 * reductions progress in input order. Positions are unwrapped Angstrom. */
#include "_omp.h"

int canvas_msd(int threads, int64_t *work, int64_t frames, int64_t atoms,
               int64_t separate, const double *xyz, double *out)
{
    const int64_t width = atoms*3, cols = separate ? width : 3;
    int error = 0;
    #pragma omp parallel TEAM(threads) reduction(|:error)
    {
        int64_t done = 0;
        CANVAS_FOR
        for (int64_t k = 1; k < frames; ++k) {
            double *row = out+k*cols;
            for (int64_t t = 0; t < frames-k; ++t) {
                const double *x = xyz+t*width, *y = x+k*width;
                for (int64_t a = 0; a < width; a += 3) {
                    double *target = separate ? row+a : row;
                    for (int d = 0; d < 3; ++d) {
                        double delta = y[a+d]-x[a+d];
                        target[d] += delta*delta;
                    }
                }
            }
            /* The component MSD is in Angstrom^2. Average over atoms only
             * when the caller did not request the atom-resolved array. */
            double denom = (double)(frames-k)*(separate ? 1 : atoms);
            for (int64_t d = 0; d < cols; ++d) {
                row[d] /= denom;
                if (!isfinite(row[d])) error = 1;
            }
            done += frames-k;
        }
        work[omp_get_thread_num()] = done;
    }
    return -error;
}

int canvas_power(int threads, int64_t *work, int64_t size, double *spectrum)
{
    /* In-place FFT autocorrelation product X*conj(X), no cross-channel
     * averaging. The caller keeps its existing padding and lag normalization. */
    int error = 0;
    #pragma omp parallel TEAM(threads) reduction(|:error)
    {
        int64_t done = 0;
        CANVAS_FOR
        for (int64_t i = 0; i < size; ++i) {
            double re = spectrum[2*i], im = spectrum[2*i+1];
            spectrum[2*i] = re*re+im*im;
            spectrum[2*i+1] = 0.;
            if (!isfinite(spectrum[2*i])) error = 1;
            ++done;
        }
        work[omp_get_thread_num()] = done;
    }
    return -error;
}

int canvas_radial(int threads, int64_t *work, int64_t pairs, int64_t bins,
                  const double *length, const double *edges, int64_t *counts)
{
    /* One integer histogram per lane. Each directed neighbor is counted
     * once. Interior edges go right, and the final edge is inclusive. */
    #pragma omp parallel TEAM(threads)
    {
        int64_t *local = counts+omp_get_thread_num()*bins;
        int64_t done = 0;
        CANVAS_FOR
        for (int64_t k = 0; k < pairs; ++k) {
            double d = length[k];
            if (!(d >= edges[0] && d <= edges[bins])) continue;
            int64_t lo = 0, hi = bins;
            while (lo+1 < hi) {
                int64_t mid = lo+(hi-lo)/2;
                if (d < edges[mid]) hi = mid;
                else lo = mid;
            }
            ++local[lo];
            ++done;
        }
        work[omp_get_thread_num()] = done;
    }
    return 0;
}
