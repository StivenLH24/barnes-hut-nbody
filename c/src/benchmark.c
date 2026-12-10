#include "barnes_hut.h"
#include "initial_conditions.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <locale.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef BH_BENCHMARK_BUILD_FLAGS
#define BH_BENCHMARK_BUILD_FLAGS "not recorded"
#endif

typedef enum {
    BH_VARIANT_BOTH = 0,
    BH_VARIANT_SEQUENTIAL,
    BH_VARIANT_OPENMP
} BHVariantSelection;

typedef struct {
    const char *input_path;
    const char *csv_path;
    const char *thread_path;
    size_t expected_count;
    size_t repetitions;
    int threads;
    int skip_energy;
    BHVariantSelection variant;
    BHLeapfrogConfig config;
} BHBenchmarkOptions;

static void bh_usage(const char *program)
{
    (void)fprintf(stderr,
        "Usage: %s --input FILE --csv FILE [--n N] [options]\n"
        "  FILE contains BHIC 1 or seven columns: x y z vx vy vz mass\n"
        "  --dt X --steps N --theta X --epsilon X --G X\n"
        "  --threads N --schedule static|dynamic|guided\n"
        "  --thread-output FILE (OpenMP force diagnostics)\n"
        "  --skip-energy (omit initial and final direct energy)\n"
        "  --repetitions N --variant both|sequential|openmp\n",
        program);
}

static int bh_parse_size(const char *text, size_t *value)
{
    char *end;
    uintmax_t parsed;
    if (text == NULL || text[0] < '0' || text[0] > '9') {
        return 0;
    }
    errno = 0;
    parsed = strtoumax(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed == 0U ||
        parsed > (uintmax_t)SIZE_MAX) {
        return 0;
    }
    *value = (size_t)parsed;
    return 1;
}

static int bh_parse_threads(const char *text, int *value)
{
    size_t parsed;
    if (!bh_parse_size(text, &parsed) || parsed > (size_t)INT_MAX) {
        return 0;
    }
    *value = (int)parsed;
    return 1;
}

static int bh_parse_steps(const char *text, int64_t *value)
{
    char *end;
    intmax_t parsed;
    errno = 0;
    parsed = strtoimax(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed < 0 ||
        parsed > (intmax_t)INT64_MAX) {
        return 0;
    }
    *value = (int64_t)parsed;
    return 1;
}

static int bh_parse_double(const char *text, double *value)
{
    char *end;
    errno = 0;
    *value = strtod(text, &end);
    return errno == 0 && end != text && *end == '\0' && isfinite(*value);
}

static int bh_parse_options(int argc, char **argv, BHBenchmarkOptions *options)
{
    int index;
    options->input_path = NULL;
    options->csv_path = NULL;
    options->thread_path = NULL;
    options->expected_count = 0U;
    options->repetitions = 1U;
    options->threads = 1;
    options->skip_energy = 0;
    options->variant = BH_VARIANT_BOTH;
    options->config = bh_leapfrog_default_config();
    for (index = 1; index < argc; ++index) {
        const char *option = argv[index];
        const char *value;
        if (strcmp(option, "--skip-energy") == 0) {
            options->skip_energy = 1;
            continue;
        }
        if (index + 1 >= argc) {
            return 0;
        }
        value = argv[++index];
        if (strcmp(option, "--input") == 0) {
            options->input_path = value;
        } else if (strcmp(option, "--csv") == 0) {
            options->csv_path = value;
        } else if (strcmp(option, "--thread-output") == 0) {
            options->thread_path = value;
        } else if (strcmp(option, "--n") == 0) {
            if (!bh_parse_size(value, &options->expected_count)) return 0;
        } else if (strcmp(option, "--repetitions") == 0) {
            if (!bh_parse_size(value, &options->repetitions)) return 0;
        } else if (strcmp(option, "--threads") == 0) {
            if (!bh_parse_threads(value, &options->threads)) return 0;
        } else if (strcmp(option, "--steps") == 0) {
            if (!bh_parse_steps(value, &options->config.steps)) return 0;
        } else if (strcmp(option, "--dt") == 0) {
            if (!bh_parse_double(value, &options->config.dt)) return 0;
        } else if (strcmp(option, "--theta") == 0) {
            if (!bh_parse_double(value, &options->config.theta)) return 0;
        } else if (strcmp(option, "--epsilon") == 0) {
            if (!bh_parse_double(value, &options->config.epsilon)) return 0;
        } else if (strcmp(option, "--G") == 0) {
            if (!bh_parse_double(value, &options->config.G)) return 0;
        } else if (strcmp(option, "--schedule") == 0) {
            if (strcmp(value, "static") == 0) {
                options->config.schedule = BH_SCHEDULE_STATIC;
            } else if (strcmp(value, "dynamic") == 0) {
                options->config.schedule = BH_SCHEDULE_DYNAMIC;
            } else if (strcmp(value, "guided") == 0) {
                options->config.schedule = BH_SCHEDULE_GUIDED;
            } else {
                return 0;
            }
        } else if (strcmp(option, "--variant") == 0) {
            if (strcmp(value, "both") == 0) {
                options->variant = BH_VARIANT_BOTH;
            } else if (strcmp(value, "sequential") == 0) {
                options->variant = BH_VARIANT_SEQUENTIAL;
            } else if (strcmp(value, "openmp") == 0) {
                options->variant = BH_VARIANT_OPENMP;
            } else {
                return 0;
            }
        } else {
            return 0;
        }
    }
    return options->input_path != NULL && options->csv_path != NULL &&
           (options->thread_path == NULL ||
            (options->variant != BH_VARIANT_SEQUENTIAL &&
             strcmp(options->thread_path, options->csv_path) != 0)) &&
           options->config.dt > 0.0 &&
           options->config.theta >= 0.0 && options->config.epsilon > 0.0 &&
           options->config.G > 0.0 && options->config.steps >= 0;
}

static int bh_load_benchmark_input(
    const BHBenchmarkOptions *options, BHInitialConditions *initial, int *is_bhic
)
{
    const char *path = options->input_path;
    char prefix[4];
    size_t bytes;
    size_t error_line = 0U;
    int read_failed;
    BHInputStatus status;
    FILE *input = fopen(path, "rb");

    if (input == NULL) {
        (void)fprintf(stderr, "Cannot open input %s: %s\n", path, strerror(errno));
        return 0;
    }
    bytes = fread(prefix, 1U, sizeof(prefix), input);
    read_failed = ferror(input);
    if (fclose(input) != 0 || read_failed != 0) {
        (void)fprintf(stderr, "Cannot read input %s\n", path);
        return 0;
    }

    /* Reserve the BHIC header prefix even if its version or body is invalid. */
    *is_bhic = bytes == sizeof(prefix) && memcmp(prefix, "BHIC", sizeof(prefix)) == 0;
    status = *is_bhic
        ? bh_initial_conditions_load(path, 0U, initial)
        : bh_initial_conditions_load_seven_columns(
              path, &initial->particles, &initial->count, &error_line);
    if (status != BH_INPUT_OK) {
        const char *message = bh_input_status_string(status);
        if (error_line != 0U) {
            (void)fprintf(stderr, "Input error in %s, line %zu: %s\n",
                          path, error_line, message);
        } else if (!*is_bhic && status == BH_INPUT_FORMAT_ERROR) {
            (void)fprintf(stderr, "Input error in %s: no particles found\n", path);
        } else {
            (void)fprintf(stderr, "Input error in %s (%s): %s\n",
                          path, *is_bhic ? "BHIC 1" : "seven columns", message);
        }
        return 0;
    }
    if (options->expected_count != 0U && options->expected_count != initial->count) {
        (void)fprintf(stderr, "Input error: --n specifies %zu, but %s contains %zu particles\n",
                      options->expected_count, path, initial->count);
        return 0;
    }
    if (!*is_bhic) {
        const BHStatus bounds_status =
            bh_compute_spatial_bounds(initial->particles, initial->count, &initial->bounds);
        if (bounds_status != BH_STATUS_OK) {
            (void)fprintf(stderr, "Input bounds error in %s: %s\n",
                          path, bh_status_string(bounds_status));
            return 0;
        }
    }
    return 1;
}

static void bh_csv_string(FILE *file, const char *value)
{
    const unsigned char *character = (const unsigned char *)value;
    (void)fputc('"', file);
    while (*character != '\0') {
        if (*character == '"') {
            (void)fputc('"', file);
        }
        (void)fputc((int)*character, file);
        ++character;
    }
    (void)fputc('"', file);
}

static const char *bh_schedule_name(BHSchedule schedule)
{
    switch (schedule) {
        case BH_SCHEDULE_STATIC: return "static";
        case BH_SCHEDULE_DYNAMIC: return "dynamic";
        case BH_SCHEDULE_GUIDED: return "guided";
        default: return "invalid";
    }
}

static int bh_state_ids_valid(const BHParticle *particles, size_t count)
{
    size_t index;
    for (index = 0U; index < count; ++index) {
        size_t axis;
        if (particles[index].original_id != (uint64_t)index ||
            !isfinite(particles[index].mass)) {
            return 0;
        }
        for (axis = 0U; axis < 3U; ++axis) {
            if (!isfinite(particles[index].position[axis]) ||
                !isfinite(particles[index].velocity[axis])) {
                return 0;
            }
        }
    }
    return 1;
}

static BHStatus bh_measure_subphases(
    const BHParticle *initial,
    size_t count,
    const BHBenchmarkOptions *options,
    int parallel,
    BHForceDiagnostics *diagnostics,
    double *morton_seconds,
    double *octree_seconds,
    double *acceleration_seconds
)
{
    BHMortonParticle *ordered;
    BHAcceleration *accelerations;
    BHSpatialBounds bounds;
    BHOctree tree = {0};
    BHStatus status;
    double started;

    if (count > SIZE_MAX / sizeof(*ordered) ||
        count > SIZE_MAX / sizeof(*accelerations)) {
        return BH_STATUS_SIZE_OVERFLOW;
    }
    ordered = (BHMortonParticle *)malloc(count * sizeof(*ordered));
    accelerations = (BHAcceleration *)malloc(count * sizeof(*accelerations));
    if (ordered == NULL || accelerations == NULL) {
        free(ordered);
        free(accelerations);
        return BH_STATUS_ALLOCATION_FAILURE;
    }
    started = omp_get_wtime();
    status = bh_morton_sort(initial, count, ordered, &bounds);
    *morton_seconds = omp_get_wtime() - started;
    if (status != BH_STATUS_OK) goto cleanup;

    started = omp_get_wtime();
    status = parallel != 0
        ? bh_octree_build_openmp(ordered, count, &bounds, NULL, &tree)
        : bh_octree_build_sequential(ordered, count, &bounds, NULL, &tree);
    *octree_seconds = omp_get_wtime() - started;
    if (status != BH_STATUS_OK) goto cleanup;

    started = omp_get_wtime();
    if (diagnostics != NULL) {
        status = bh_compute_accelerations_openmp_diagnostic(
            &tree, options->config.theta, options->config.G, options->config.epsilon,
            options->config.schedule, accelerations, diagnostics);
    } else {
        status = parallel != 0
            ? bh_compute_accelerations_openmp(
              &tree, options->config.theta, options->config.G,
              options->config.epsilon, options->config.schedule, accelerations)
            : bh_compute_accelerations_barnes_hut(
              &tree, options->config.theta, options->config.G,
              options->config.epsilon, accelerations);
    }
    *acceleration_seconds = omp_get_wtime() - started;

cleanup:
    bh_octree_destroy(&tree);
    free(accelerations);
    free(ordered);
    return status;
}

static void bh_write_row(
    FILE *csv,
    const BHInitialConditions *initial,
    const BHBenchmarkOptions *options,
    int is_bhic,
    const char *variant,
    size_t repetition,
    int effective_threads,
    double morton_seconds,
    double octree_seconds,
    double acceleration_seconds,
    double integration_seconds,
    double energy_seconds,
    const BHEnergy *initial_energy,
    const BHEnergy *final_energy,
    BHStatus status,
    int exit_code
)
{
    const double drift = initial_energy->total == 0.0
        ? NAN : fabs(final_energy->total - initial_energy->total) /
                fabs(initial_energy->total);
    (void)fprintf(csv, "%zu,", initial->count);
    if (is_bhic) {
        (void)fprintf(csv, "%" PRId64, initial->seed);
    }
    (void)fputc(',', csv);
    bh_csv_string(csv, options->input_path);
    (void)fprintf(csv,
        ",%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%" PRId64
        ",%.17g,%.17g,%.17g,%s,%d,%d,%s,%zu,"
        "%.9f,%.9f,%.9f,%.9f,%.9f,"
        "%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%d,%d,",
        initial->bounds.lower[0], initial->bounds.lower[1], initial->bounds.lower[2],
        initial->bounds.upper[0], initial->bounds.upper[1], initial->bounds.upper[2],
        options->config.dt, options->config.steps, options->config.theta,
        options->config.epsilon, options->config.G, variant,
        options->threads, effective_threads, bh_schedule_name(options->config.schedule),
        repetition,
        morton_seconds, octree_seconds, acceleration_seconds,
        integration_seconds, energy_seconds,
        initial_energy->kinetic, initial_energy->potential, initial_energy->total,
        final_energy->kinetic, final_energy->potential, final_energy->total, drift,
        (int)status, exit_code);
    bh_csv_string(csv, __VERSION__);
    (void)fputc(',', csv);
    bh_csv_string(csv, BH_BENCHMARK_BUILD_FLAGS);
    (void)fprintf(csv, ",%s,", is_bhic ? "bhic1" : "file");
    bh_csv_string(csv, options->input_path);
    (void)fputc('\n', csv);
}

static BHStatus bh_allocate_thread_diagnostics(
    int64_t steps, size_t threads, BHForceDiagnostics **evaluations,
    BHForceThreadMetrics **metrics, size_t *count
)
{
    size_t index;
    if ((uintmax_t)steps > (uintmax_t)SIZE_MAX - 2U) {
        return BH_STATUS_SIZE_OVERFLOW;
    }
    *count = steps == 0 ? 1U : (size_t)steps + 2U;
    if (*count > SIZE_MAX / sizeof(**evaluations) ||
        *count > SIZE_MAX / sizeof(**metrics) / threads) {
        return BH_STATUS_SIZE_OVERFLOW;
    }
    *evaluations = calloc(*count, sizeof(**evaluations));
    *metrics = malloc(*count * threads * sizeof(**metrics));
    if (*evaluations == NULL || *metrics == NULL) {
        return BH_STATUS_ALLOCATION_FAILURE;
    }
    for (index = 0U; index < *count; ++index) {
        (*evaluations)[index].threads = *metrics + index * threads;
        (*evaluations)[index].capacity = threads;
    }
    return BH_STATUS_OK;
}

static void bh_write_thread_rows(
    FILE *csv, const BHInitialConditions *initial, const BHBenchmarkOptions *options,
    int is_bhic, size_t repetition, const BHForceDiagnostics *evaluations, size_t count
)
{
    size_t index;
    for (index = 0U; index < count; ++index) {
        const BHForceDiagnostics *evaluation = &evaluations[index];
        int thread;
        for (thread = 0; thread < evaluation->team_size; ++thread) {
            const BHForceThreadMetrics *metric = &evaluation->threads[thread];
            (void)fprintf(csv, "%zu,%zu,%s,%zu,%d,%d,%d,%zu,%.17g,%s,%.17g,%.17g,%.17g,"
                          "%.17g,%" PRId64 ",%s,",
                          initial->count, repetition, index == 0U ? "benchmark_initial" : "integration",
                          index == 0U ? 0U : index - 1U, thread, options->threads, evaluation->team_size,
                          metric->targets, metric->work_seconds, bh_schedule_name(options->config.schedule),
                          options->config.theta, options->config.epsilon, options->config.G,
                          options->config.dt, options->config.steps, is_bhic ? "bhic1" : "file");
            bh_csv_string(csv, options->input_path);
            (void)fputc(',', csv);
            if (is_bhic) {
                (void)fprintf(csv, "%" PRId64, initial->seed);
            }
            (void)fputc('\n', csv);
        }
    }
}

static int bh_run_variant(
    FILE *csv,
    FILE *thread_csv,
    const BHInitialConditions *initial,
    const BHBenchmarkOptions *options,
    int is_bhic,
    int parallel,
    size_t repetition
)
{
    BHParticle *work = NULL;
    BHForceDiagnostics *evaluations = NULL;
    BHForceThreadMetrics *thread_metrics = NULL;
    size_t evaluation_count = 0U;
    BHEnergy initial_energy = {NAN, NAN, NAN};
    BHEnergy final_energy = {NAN, NAN, NAN};
    BHStatus status;
    double morton_seconds = NAN;
    double octree_seconds = NAN;
    double acceleration_seconds = NAN;
    double integration_seconds = NAN;
    double energy_seconds = options->skip_energy ? NAN : 0.0;
    double started;
    int exit_code = 0;
    int effective_threads = parallel != 0 ? options->threads : 1;
    const char *variant = parallel != 0 ? "openmp" : "sequential";

    if (initial->count > SIZE_MAX / sizeof(*work)) {
        status = BH_STATUS_SIZE_OVERFLOW;
        goto failed;
    }
    work = (BHParticle *)malloc(initial->count * sizeof(*work));
    if (work == NULL) {
        status = BH_STATUS_ALLOCATION_FAILURE;
        goto failed;
    }
    if (thread_csv != NULL) {
        status = bh_allocate_thread_diagnostics(options->config.steps, (size_t)options->threads,
                                                &evaluations, &thread_metrics, &evaluation_count);
        if (status != BH_STATUS_OK) goto failed;
    }

    if (!options->skip_energy) {
        started = omp_get_wtime();
        status = bh_calculate_energy(initial->particles, initial->count,
            options->config.G, options->config.epsilon, &initial_energy);
        energy_seconds += omp_get_wtime() - started;
        if (status != BH_STATUS_OK) goto failed;
    }

    status = bh_measure_subphases(initial->particles, initial->count, options,
        parallel, evaluations, &morton_seconds, &octree_seconds, &acceleration_seconds);
    if (status != BH_STATUS_OK) goto failed;
    if (evaluations != NULL) {
        effective_threads = evaluations[0].team_size;
    }

    (void)memcpy(work, initial->particles, initial->count * sizeof(*work));
    started = omp_get_wtime();
    if (evaluations != NULL) {
        status = bh_integrate_leapfrog_openmp_diagnostic(
            work, initial->count, &options->config,
            evaluation_count > 1U ? evaluations + 1 : NULL, evaluation_count - 1U);
    } else {
        status = parallel != 0
            ? bh_integrate_leapfrog_openmp(work, initial->count, &options->config)
            : bh_integrate_leapfrog(work, initial->count, &options->config);
    }
    integration_seconds = omp_get_wtime() - started;
    if (status != BH_STATUS_OK) goto failed;
    if (!bh_state_ids_valid(work, initial->count)) {
        status = BH_STATUS_INVALID_ARGUMENT;
        goto failed;
    }
    if (!options->skip_energy) {
        started = omp_get_wtime();
        status = bh_calculate_energy(work, initial->count,
            options->config.G, options->config.epsilon, &final_energy);
        energy_seconds += omp_get_wtime() - started;
        if (status != BH_STATUS_OK) goto failed;
    }

    if (options->skip_energy && parallel != 0 && evaluations == NULL) {
        /* Probe the runtime team outside measured phases. Dynamic teams are disabled. */
        #pragma omp parallel
        {
            #pragma omp single
            effective_threads = omp_get_num_threads();
        }
    }

    if (thread_csv != NULL) {
        bh_write_thread_rows(thread_csv, initial, options, is_bhic, repetition,
                             evaluations, evaluation_count);
    }
    goto finish;

failed:
    exit_code = 1;
    (void)fprintf(stderr, "%s repetition %zu failed: %s\n",
                  variant, repetition, bh_status_string(status));
finish:
    bh_write_row(csv, initial, options, is_bhic, variant, repetition, effective_threads,
        morton_seconds, octree_seconds, acceleration_seconds, integration_seconds,
        energy_seconds, &initial_energy, &final_energy, status, exit_code);
    free(work);
    free(thread_metrics);
    free(evaluations);
    return exit_code;
}

int main(int argc, char **argv)
{
    BHBenchmarkOptions options;
    BHInitialConditions initial = {0};
    int is_bhic;
    FILE *csv;
    FILE *thread_csv = NULL;
    size_t repetition_index;
    int failed = 0;

    if (!bh_parse_options(argc, argv, &options)) {
        bh_usage(argv[0]);
        return 2;
    }
    (void)setlocale(LC_NUMERIC, "C");
    if (!bh_load_benchmark_input(&options, &initial, &is_bhic)) {
        bh_initial_conditions_destroy(&initial);
        return 2;
    }
    (void)omp_set_dynamic(0);
    omp_set_num_threads(options.threads);
    csv = fopen(options.csv_path, is_bhic && options.thread_path == NULL ? "w" : "wx");
    if (csv == NULL) {
        (void)fprintf(stderr, "Cannot open CSV output %s: %s\n",
                      options.csv_path, strerror(errno));
        bh_initial_conditions_destroy(&initial);
        return 2;
    }
    if (options.thread_path != NULL) {
        thread_csv = fopen(options.thread_path, "wx");
        if (thread_csv == NULL) {
            (void)fprintf(stderr, "Cannot open thread CSV output %s: %s\n",
                          options.thread_path, strerror(errno));
            (void)fclose(csv);
            bh_initial_conditions_destroy(&initial);
            return 2;
        }
        (void)fputs("N,repetition,phase,evaluation,thread_id,threads_requested,threads_effective,"
                    "targets,work_seconds,schedule,theta,epsilon,G,dt,steps,input_source,input_path,seed\n",
                    thread_csv);
    }
    (void)fprintf(csv,
        "N,seed,input_file,xmin,ymin,zmin,xmax,ymax,zmax,dt,steps,theta,epsilon,G,"
        "variant,threads_requested,threads_used,schedule,repetition,morton_seconds,"
        "octree_seconds,acceleration_seconds,"
        "integration_seconds,energy_seconds,kinetic_initial,potential_initial,"
        "total_initial,kinetic_final,potential_final,total_final,relative_energy_drift,"
        "status_code,exit_code,compiler,build_flags,input_source,input_path\n");
    for (repetition_index = 0U; repetition_index < options.repetitions;
         ++repetition_index) {
        const size_t repetition = repetition_index + 1U;
        if (options.variant != BH_VARIANT_OPENMP &&
            bh_run_variant(csv, NULL, &initial, &options, is_bhic, 0, repetition) != 0) {
            failed = 1;
        }
        if (options.variant != BH_VARIANT_SEQUENTIAL &&
            bh_run_variant(csv, thread_csv, &initial, &options, is_bhic, 1, repetition) != 0) {
            failed = 1;
        }
    }
    if (fclose(csv) != 0) failed = 1;
    if (thread_csv != NULL) {
        if (ferror(thread_csv) != 0) failed = 1;
        if (fclose(thread_csv) != 0) failed = 1;
    }
    bh_initial_conditions_destroy(&initial);
    return failed;
}
