#include "barnes_hut.h"
#include "initial_conditions.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int parse_double(const char *text, double *value)
{
    char *end;
    errno = 0;
    *value = strtod(text, &end);
    return errno == 0 && end != text && *end == '\0' && isfinite(*value);
}

static int parse_integer(const char *text, int64_t minimum, int64_t maximum, int64_t *value)
{
    char *end;
    intmax_t parsed;
    errno = 0;
    parsed = strtoimax(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed < minimum || parsed > maximum) {
        return 0;
    }
    *value = (int64_t)parsed;
    return 1;
}

static void emit_particle(const char *phase, const BHParticle *p)
{
    (void)printf("%s %" PRIu64 " %.17g %.17g %.17g %.17g %.17g %.17g %.17g",
                 phase, p->original_id, p->mass,
                 p->position[0], p->position[1], p->position[2],
                 p->velocity[0], p->velocity[1], p->velocity[2]);
}

static BHStatus emit_state(const char *phase, const BHParticle *particles,
                           size_t count, const BHLeapfrogConfig *config)
{
    BHMortonParticle *ordered;
    BHAcceleration *accelerations;
    BHSpatialBounds bounds;
    BHOctree tree = {0};
    BHStatus status;
    size_t index;
    if (count > SIZE_MAX / sizeof(*ordered) || count > SIZE_MAX / sizeof(*accelerations)) {
        return BH_STATUS_SIZE_OVERFLOW;
    }
    ordered = malloc(count * sizeof(*ordered));
    accelerations = malloc(count * sizeof(*accelerations));
    if (ordered == NULL || accelerations == NULL) {
        free(ordered);
        free(accelerations);
        return BH_STATUS_ALLOCATION_FAILURE;
    }
    status = bh_morton_sort(particles, count, ordered, &bounds);
    if (status == BH_STATUS_OK) {
        status = bh_octree_build_openmp(ordered, count, &bounds, NULL, &tree);
    }
    if (status == BH_STATUS_OK) {
        status = bh_compute_accelerations_openmp(
            &tree, config->theta, config->G, config->epsilon, config->schedule, accelerations);
    }
    if (status == BH_STATUS_OK) {
        for (index = 0U; index < count; ++index) {
            const double *a = accelerations[index].component;
            emit_particle(phase, &ordered[index].particle);
            (void)printf(" %.17g %.17g %.17g\n", a[0], a[1], a[2]);
        }
    }
    bh_octree_destroy(&tree);
    free(ordered);
    free(accelerations);
    return status;
}

static BHStatus emit_energy(int64_t step, const BHParticle *particles, size_t count, void *context)
{
    const BHLeapfrogConfig *config = context;
    BHEnergy energy;
    const BHStatus status = bh_calculate_energy(particles, count, config->G, config->epsilon, &energy);
    if (status == BH_STATUS_OK) {
        (void)printf("energy %" PRId64 " %.17g %.17g %.17g\n",
                     step, energy.kinetic, energy.potential, energy.total);
    }
    return status;
}

int main(int argc, char **argv)
{
    BHLeapfrogConfig config = bh_leapfrog_default_config();
    BHInputStatus input_status;
    BHStatus status;
    BHParticle *particles = NULL;
    size_t count = 0U;
    size_t error_line = 0U;
    int64_t threads;
    int64_t every = 0;

    if ((argc != 8 && argc != 9 && argc != 10) ||
        !parse_integer(argv[2], 1, INT_MAX, &threads) ||
        !parse_double(argv[3], &config.theta) || config.theta < 0.0 ||
        !parse_double(argv[4], &config.G) || config.G <= 0.0 ||
        !parse_double(argv[5], &config.epsilon) || config.epsilon <= 0.0 ||
        !parse_double(argv[6], &config.dt) || config.dt <= 0.0 ||
        !parse_integer(argv[7], 0, INT64_MAX, &config.steps) ||
        (argc == 9 && strcmp(argv[8], "--forces") != 0) ||
        (argc == 10 && (strcmp(argv[8], "--energy") != 0 ||
                        !parse_integer(argv[9], 1, INT64_MAX, &every)))) {
        (void)fputs("Usage: bh_cross_validation INPUT THREADS THETA G EPSILON DT STEPS"
                    " [--forces | --energy EVERY]\n", stderr);
        return EXIT_FAILURE;
    }
    input_status = bh_initial_conditions_load_seven_columns(argv[1], &particles, &count, &error_line);
    if (input_status != BH_INPUT_OK) {
        (void)fprintf(stderr, "Input %s, line %zu: %s\n", argv[1],
                      error_line, bh_input_status_string(input_status));
        free(particles);
        return EXIT_FAILURE;
    }

    omp_set_dynamic(0);
    omp_set_num_threads((int)threads);
    if (argc == 10) {
        status = emit_energy(0, particles, count, &config);
        if (status == BH_STATUS_OK) {
            status = bh_integrate_leapfrog_openmp_observed(
                particles, count, &config, every, emit_energy, &config);
        }
        if (status == BH_STATUS_OK) {
            size_t index;
            for (index = 0U; index < count; ++index) {
                emit_particle("state", &particles[index]);
                (void)putchar('\n');
            }
        }
    } else {
        status = emit_state("initial", particles, count, &config);
        if (status == BH_STATUS_OK && argc == 8) {
            status = bh_integrate_leapfrog_openmp(particles, count, &config);
            if (status == BH_STATUS_OK) {
                status = emit_state("final", particles, count, &config);
            }
        }
    }
    free(particles);
    if (status != BH_STATUS_OK) {
        (void)fprintf(stderr, "C/OpenMP validation: %s\n", bh_status_string(status));
        return EXIT_FAILURE;
    }
    return fflush(stdout) == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
