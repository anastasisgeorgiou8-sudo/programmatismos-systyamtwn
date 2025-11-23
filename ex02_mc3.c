// ex02_mc3.c
// Monte Carlo integration for 16 tasks with two-level parallelism
// and a shared task queue (dynamic distribution of tasks among P workers).

#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <sys/time.h>
#include <stdint.h>
#include <pthread.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double get_wtime(void) {
    struct timeval t; gettimeofday(&t, NULL);
    return (double)t.tv_sec + (double)t.tv_usec * 1.0e-6;
}

/* Integrands */
static inline double f_log1px2(double x)   { return log(1.0 + x*x); }
static inline double f_sqrt1px2(double x)  { return sqrt(1.0 + x*x); }
static inline double f_lnsqrt(double x)    { return log(x) * sqrt(x); }
static inline double f_exp_sin(double x)   { return exp(-x) * sin(x); }

/* Function IDs */
typedef enum { FID_LOG1PX2, FID_SQRT1PX2, FID_LNSQRT, FID_EXP_SIN } fid_t;

/* Exact references */
static int compute_ref(fid_t fid, double a, double b, double *ref_out) {
    switch (fid) {
        case FID_LOG1PX2: {
            double Fb =  b*log(1.0+b*b) - 2.0*b + 2.0*atan(b);
            double Fa =  a*log(1.0+a*a) - 2.0*a + 2.0*atan(a);
            *ref_out = Fb - Fa; return 1;
        }
        case FID_SQRT1PX2: {
            double Fb = 0.5 * ( b*sqrt(1.0+b*b) + asinh(b) );
            double Fa = 0.5 * ( a*sqrt(1.0+a*a) + asinh(a) );
            *ref_out = Fb - Fa; return 1;
        }
        case FID_LNSQRT: {
            if (a <= 0.0 || b <= 0.0) return 0;
            double Fb = pow(b,1.5) * ( (2.0/3.0)*log(b) - 4.0/9.0 );
            double Fa = pow(a,1.5) * ( (2.0/3.0)*log(a) - 4.0/9.0 );
            *ref_out = Fb - Fa; return 1;
        }
        case FID_EXP_SIN: {
            double F = -0.5 * exp(-b) * (sin(b) + cos(b))
                       +0.5 * exp(-a) * (sin(a) + cos(a));
            *ref_out = F; return 1;
        }
    }
    return 0;
}

/* Task description */
typedef struct {
    const char *name;
    fid_t fid;
    double (*f)(double);
    double a, b;
} task_t;

/* Internal Monte Carlo thread args */
typedef struct {
    double (*f)(double);
    double a;
    double width;
    unsigned long long start;
    unsigned long long end;
    long seed;
    double partial_sum;
} mc_thread_arg_t;

static void *mc_thread_func(void *arg) {
    mc_thread_arg_t *t = (mc_thread_arg_t *)arg;
    struct drand48_data rng;
    srand48_r(t->seed, &rng);

    double s = 0.0;
    for (unsigned long long i = t->start; i < t->end; ++i) {
        double u;
        drand48_r(&rng, &u);
        double xi = t->a + t->width * u;
        s += t->f(xi);
    }
    t->partial_sum = s;
    return NULL;
}

static double integrate_mc_mt(double (*f)(double), double a, double b,
                              unsigned long long n, int nthreads, int task_id) {
    const double width = b - a;
    if (n == 0) return 0.0;

    if (nthreads <= 1) {
        struct drand48_data rng;
        srand48_r((long)task_id, &rng);
        double s = 0.0;
        for (unsigned long long i = 0; i < n; ++i) {
            double u;
            drand48_r(&rng, &u);
            double xi = a + width * u;
            s += f(xi);
        }
        return (width / (double)n) * s;
    }

    pthread_t *threads = (pthread_t *)malloc(sizeof(pthread_t) * nthreads);
    mc_thread_arg_t *args = (mc_thread_arg_t *)malloc(sizeof(mc_thread_arg_t) * nthreads);
    if (!threads || !args) {
        perror("malloc");
        exit(EXIT_FAILURE);
    }

    for (int t = 0; t < nthreads; ++t) {
        unsigned long long start = (n * (unsigned long long)t)   / (unsigned long long)nthreads;
        unsigned long long end   = (n * (unsigned long long)(t+1)) / (unsigned long long)nthreads;

        args[t].f = f;
        args[t].a = a;
        args[t].width = width;
        args[t].start = start;
        args[t].end = end;
        args[t].seed = (long)(task_id * 1315423911u + (unsigned)t);
        args[t].partial_sum = 0.0;

        int rc = pthread_create(&threads[t], NULL, mc_thread_func, &args[t]);
        if (rc != 0) {
            fprintf(stderr, "pthread_create failed (%d)\n", rc);
            exit(EXIT_FAILURE);
        }
    }

    double total = 0.0;
    for (int t = 0; t < nthreads; ++t) {
        pthread_join(threads[t], NULL);
        total += args[t].partial_sum;
    }

    free(threads);
    free(args);

    return (width / (double)n) * total;
}

/* Mutexes for queue and printing */
static pthread_mutex_t task_mutex  = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t print_mutex = PTHREAD_MUTEX_INITIALIZER;

/* Shared task index for the queue */
static int next_task = 0;
static int ntasks_global = 0;

/* Args for queue-based workers */
typedef struct {
    const task_t *tasks;
    unsigned long long n;
    int nthreads;
} queue_worker_arg_t;

static void *queue_worker_func(void *arg) {
    queue_worker_arg_t *w = (queue_worker_arg_t *)arg;
    const double tiny = 1e-14;

    while (1) {
        int k;

        /* Get next task from the shared queue */
        pthread_mutex_lock(&task_mutex);
        if (next_task >= ntasks_global) {
            pthread_mutex_unlock(&task_mutex);
            break;  // no more tasks
        }
        k = next_task;
        next_task++;
        pthread_mutex_unlock(&task_mutex);

        const task_t *t = &w->tasks[k];

        double ref; int has_ref = compute_ref(t->fid, t->a, t->b, &ref);

        double t0 = get_wtime();
        double res = integrate_mc_mt(t->f, t->a, t->b, w->n, w->nthreads, k);
        double t1 = get_wtime();

        pthread_mutex_lock(&print_mutex);
        if (has_ref) {
            double abs_err = fabs(res - ref);
            if (fabs(ref) > tiny) {
                double rel_err = abs_err / fabs(ref);
                printf("[%-15s] [a=%.10g b=%.10g] n=%llu  Result=%.16f  Error=%e  Rel.Error=%e  Time=%.6f s\n",
                       t->name, t->a, t->b, (unsigned long long)w->n,
                       res, abs_err, rel_err, t1 - t0);
            } else {
                printf("[%-15s] [a=%.10g b=%.10g] n=%llu  Result=%.16f  Error=%e  Rel.Error=NA  Time=%.6f s\n",
                       t->name, t->a, t->b, (unsigned long long)w->n,
                       res, abs_err, t1 - t0);
            }
        } else {
            printf("[%-15s] [a=%.10g b=%.10g] n=%llu  Result=%.16f  Error=NA  Rel.Error=NA  Time=%.6f s\n",
                   t->name, t->a, t->b, (unsigned long long)w->n,
                   res, t1 - t0);
        }
        pthread_mutex_unlock(&print_mutex);
    }

    return NULL;
}

int main(int argc, char *argv[]) {
    unsigned long long n = 480000000ULL; // samples per task
    int P = 4;          // number of queue workers
    int nthreads = 2;   // internal threads per task

    /* Parse: [-n samples] [-P workers] [-T threads] */
    for (int i = 1; i < argc; ++i) {
        if ((strcmp(argv[i], "-n") == 0 || strcmp(argv[i], "--samples") == 0) && i+1 < argc) {
            n = strtoull(argv[++i], NULL, 10);
        } else if ((strcmp(argv[i], "-P") == 0 || strcmp(argv[i], "--workers") == 0) && i+1 < argc) {
            P = atoi(argv[++i]);
        } else if ((strcmp(argv[i], "-T") == 0 || strcmp(argv[i], "--threads") == 0) && i+1 < argc) {
            nthreads = atoi(argv[++i]);
        } else {
            fprintf(stderr, "Usage: %s [-n samples] [-P workers] [-T threads]\n", argv[0]);
            return EXIT_FAILURE;
        }
    }

    if (P < 1) P = 1;
    if (nthreads < 1) nthreads = 1;

    task_t tasks[] = {
            // 1) log(1+x^2)
            {"log1px2[0,1]",    FID_LOG1PX2,  f_log1px2,   0.0,   1.0},
            {"log1px2[0,3]",    FID_LOG1PX2,  f_log1px2,   0.0,   3.0},
            {"log1px2[-1,1]",   FID_LOG1PX2,  f_log1px2,  -1.0,   1.0},
            {"log1px2[2,5]",    FID_LOG1PX2,  f_log1px2,   2.0,   5.0},

            // 2) sqrt(1+x^2)
            {"sqrt1px2[0,1]",   FID_SQRT1PX2, f_sqrt1px2,  0.0,   1.0},
            {"sqrt1px2[0,5]",   FID_SQRT1PX2, f_sqrt1px2,  0.0,   5.0},
            {"sqrt1px2[1,3]",   FID_SQRT1PX2, f_sqrt1px2,  1.0,   3.0},
            {"sqrt1px2[-2,2]",  FID_SQRT1PX2, f_sqrt1px2, -2.0,   2.0},

            // 3) log(x)*sqrt(x)  (x>0)
            {"lnsqrt[1,2]",     FID_LNSQRT,   f_lnsqrt,    1.0,   2.0},
            {"lnsqrt[1,4]",     FID_LNSQRT,   f_lnsqrt,    1.0,   4.0},
            {"lnsqrt[2,3]",     FID_LNSQRT,   f_lnsqrt,    2.0,   3.0},
            {"lnsqrt[0.5,2]",   FID_LNSQRT,   f_lnsqrt,    0.5,   2.0},

            // 4) exp(-x)*sin(x)
            {"exp_sin[0,2]",    FID_EXP_SIN,  f_exp_sin,   0.0,   2.0},
            {"exp_sin[0,10]",   FID_EXP_SIN,  f_exp_sin,   0.0,  10.0},
            {"exp_sin[2,6]",    FID_EXP_SIN,  f_exp_sin,   2.0,   6.0},
            {"exp_sin[10,20]",  FID_EXP_SIN,  f_exp_sin,  10.0,  20.0}
    };
    const int ntasks = (int)(sizeof(tasks)/sizeof(tasks[0]));
    ntasks_global = ntasks;
    next_task = 0;

    printf("MC with queue-based 2-level parallelism: n=%llu samples per task, P=%d workers, T=%d inner threads\n",
           (unsigned long long)n, P, nthreads);

    pthread_t *threads = (pthread_t *)malloc(sizeof(pthread_t) * P);
    queue_worker_arg_t *args = (queue_worker_arg_t *)malloc(sizeof(queue_worker_arg_t) * P);
    if (!threads || !args) {
        perror("malloc");
        exit(EXIT_FAILURE);
    }

    for (int p = 0; p < P; ++p) {
        args[p].tasks = tasks;
        args[p].n = n;
        args[p].nthreads = nthreads;
    }

    double t0_all = get_wtime();

    for (int p = 0; p < P; ++p) {
        int rc = pthread_create(&threads[p], NULL, queue_worker_func, &args[p]);
        if (rc != 0) {
            fprintf(stderr, "pthread_create (queue worker) failed (%d)\n", rc);
            exit(EXIT_FAILURE);
        }
    }

    for (int p = 0; p < P; ++p) {
        pthread_join(threads[p], NULL);
    }

    double t1_all = get_wtime();
    printf("total time: %.6f s\n", t1_all - t0_all);

    free(threads);
    free(args);

    return 0;
}
