/* Complex arrays use NumPy complex128 layout, two adjacent doubles.
 * Each loop owns complete independent outputs. No BLAS inside a team. */
#include "_omp.h"

int canvas_dynamical(int threads, int64_t *work, int64_t n, int64_t m, int64_t q,
                     const int64_t *index, const double *ifc, const double *phase,
                     double *out)
{
    /* D_ab(q) = sum_{s -> b} Phi_as P_as(q). The caller supplies the
     * Wigner-Seitz mean phase divided by sqrt(m_a m_b), shape [n,m,q].
     * Accumulate supercell images s in order for each Cartesian matrix row.
     * Output [n,n,3,3,q] in eV/(Angstrom^2 amu), before Hermitian checks. */
    for (int64_t s = 0; s < m; ++s)
        if (index[s] < 0 || index[s] >= n) return -1;
    #pragma omp parallel TEAM(threads)
    {
        int64_t done = 0;
        CANVAS_FOR
        for (int64_t row = 0; row < 3*n; ++row) {
            int64_t a = row/3;
            for (int64_t s = 0; s < m; ++s) {
                const double *p = phase + (a*m+s)*2*q;
                for (int j = 0; j < 3; ++j) {
                    double k = ifc[(row*m+s)*3+j];
                    double *dest = out + ((a*n+index[s])*9+(row%3)*3+j)*2*q;
                    for (int64_t t = 0; t < 2*q; ++t) dest[t] += k*p[t];
                }
            }
            done += m*q;
        }
        work[omp_get_thread_num()] = done;
    }
    return 0;
}

int canvas_occupied(int threads, int64_t *work, int64_t n, const double *e,
                    const double *w, double *volume, double *moments, double *density)
{
    /* Only partial tetrahedra enter: e0 < w < e3. Ratios on crossed edges
     * remain defined for tied interior vertices. Barycentric moments have
     * unit total mass over a full simplex. Density is per frequency unit. */
    #pragma omp parallel TEAM(threads)
    {
        int64_t done = 0;
        CANVAS_FOR
        for (int64_t k = 0; k < n; ++k) {
            const double *v = e+4*k;
            double *p = moments+4*k;
            const double x = w[k];
            if (x < v[1] || x >= v[2]) {
                int high = x >= v[2];
                int z = high ? 3 : 0, step = high ? -1 : 1;
                double a = (x-v[z])/(v[z+step]-v[z]);
                double b = (x-v[z])/(v[z+2*step]-v[z]);
                double c = (x-v[z])/(v[z+3*step]-v[z]);
                double fraction = a*b*c;
                double center[4] = {4-(a+b+c), a, b, c};
                for (int j = 0; j < 4; ++j) {
                    double partial = fraction*(center[j]/4);
                    p[z+j*step] = high ? .25-partial : partial;
                }
                volume[k] = high ? 1-fraction : fraction;
                density[k] = 3*a*b/(v[3]-v[0]);
            } else {
                /* Three sub-simplexes for the central wedge (edges 02,03,13,12). */
                double a = (x-v[0])/(v[2]-v[0]), b = (x-v[0])/(v[3]-v[0]);
                double c = (x-v[1])/(v[3]-v[1]), d = (x-v[1])/(v[2]-v[1]);
                double f = a*b, g = a*c*(1-b), h = c*d*(1-a);
                volume[k] = f+g+h;
                p[0] = (f*(3-a-b)+g*(2-a-b)+h*(1-a))/4;
                p[1] = (f+g*(2-c)+h*(3-c-d))/4;
                p[2] = (f*a+g*a+h*(a+d))/4;
                p[3] = (f*b+g*(b+c)+h*c)/4;
                density[k] = 3*(b*(1-c)+c*(1-d))/(v[2]-v[0]);
            }
            ++done;
        }
        work[omp_get_thread_num()] = done;
    }
    return 0;
}

int canvas_gaussian(int threads, int64_t *work, int64_t nq, int64_t modes,
                    int64_t bins, const double *freq, const double *weight,
                    const double *grid, double denom, double norm, double *out)
{
    /* A(q,w)=sum_m P(q,m) exp[-(w-w_m)^2/(2 sigma^2)]/(sqrt(2 pi) sigma).
     * Signed frequencies in THz. Each column has one writer and no private
     * frequency-by-mode workspace. Skip the same nonpositive weights. */
    #pragma omp parallel TEAM(threads)
    {
        int64_t done = 0;
        CANVAS_FOR
        for (int64_t i = 0; i < nq; ++i) {
            for (int64_t j = i*modes; j < (i+1)*modes; ++j) {
                if (weight[j] <= 0) continue;
                double coefficient = norm * weight[j];
                for (int64_t k = 0; k < bins; ++k) {
                    double d = grid[k]-freq[j];
                    out[i*bins+k] += coefficient*exp(-(d*d)/denom);
                }
                ++done;
            }
        }
        work[omp_get_thread_num()] = done;
    }
    return 0;
}

int canvas_phase_product(int threads, int64_t *work, int64_t batch, int64_t images,
                         int64_t nq, int64_t cols, const double *cache,
                         const int64_t *first, const int64_t *second,
                         const int64_t *r1, const int64_t *r2, int64_t anchor,
                         double *out)
{
    /* Product exp[i(q1.R1 + q2.R2)] in the cell-periodic gauge. Changing
     * anchor replaces q1 or q2 by -q1-q2. Joint-image weights and the
     * complex amplitude reduction precede squaring in the existing caller. */
    for (int64_t j = 0; j < images; ++j)
        if (r1[j]<0 || r1[j]>=cols || r2[j]<0 || r2[j]>=cols) return -1;
    for (int64_t i = 0; i < batch; ++i)
        if (first[i]<0 || first[i]>=nq || second[i]<0 || second[i]>=nq) return -1;
    #pragma omp parallel TEAM(threads)
    {
        int64_t done = 0;
        CANVAS_FOR
        for (int64_t i = 0; i < batch; ++i) {
            const double *a = cache+2*cols*first[i], *b = cache+2*cols*second[i];
            for (int64_t j = 0; j < images; ++j) {
                int64_t u = 2*r1[j], v = 2*r2[j], k = 2*(i*images+j);
                double x=a[u], y=a[u+1], z=b[v], w=b[v+1];
                if (anchor == 1) {
                    x = a[u]*b[u]-a[u+1]*b[u+1];
                    y = -(a[u]*b[u+1]+a[u+1]*b[u]);
                } else if (anchor == 2) {
                    z = b[v]*a[v]-b[v+1]*a[v+1];
                    w = -(b[v]*a[v+1]+b[v+1]*a[v]);
                }
                out[k] = x*z-y*w;
                out[k+1] = x*w+y*z;
            }
            done += images;
        }
        work[omp_get_thread_num()] = done;
    }
    return 0;
}
