/* The two common C ABI calls avoid any platform-specific omp.h include path.
 * Arrays of counts are owned by a single invocation. Every thread writes
 * only its own slot, once after completing its share of the work. */
#ifndef _OPENMP
#error "The compiler did not enable OpenMP"
#endif
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

extern int omp_get_thread_num(void);
extern int omp_in_parallel(void);
#define TEAM(n) num_threads(n) if(!omp_in_parallel())

/* libgomp defaults schedule(runtime) to dynamic,1 on some installations.
 * Avoid a queue round-trip per element unless the user chose a schedule. */
#ifndef CANVAS_OMP_SCHEDULE
#define CANVAS_FOR _Pragma("omp for schedule(static)")
#elif defined(__GNUC__) && __GNUC__ >= 9 && !defined(__clang__)
/* Modern GCC otherwise requests the optional GOMP 5 nonmonotonic ABI.
 * The monotonic variant preserves the requested schedule and chunk size
 * with the older libgomp shipped by supported PyTorch wheels. */
#define CANVAS_FOR _Pragma("omp for schedule(monotonic:runtime)")
#else
#define CANVAS_FOR _Pragma("omp for schedule(runtime)")
#endif
