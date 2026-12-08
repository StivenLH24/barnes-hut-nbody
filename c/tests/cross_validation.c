#include "barnes_hut.h"
#include "initial_conditions.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_PARTICLES 16U

static int parse_double(const char *text, double *value)
{
    char *end;
    errno = 0;
    *value = strtod(text, &end);
    return errno == 0 && end != text && *end == '\0' && isfinite(*value);
}

static BHStatus emit_state(const char *phase, const BHParticle *particles,
                           size_t count, const BHLeapfrogConfig *config)
{
    BHMortonParticle ordered[MAX_PARTICLES];
    BHAcceleration accelerations[MAX_PARTICLES];
    BHSpatialBounds bounds;
    BHOctree tree = {0};
    BHStatus status = bh_morton_sort(particles, count, ordered, &bounds);
    size_t index;
    if (status == BH_STATUS_OK) {
        status = bh_octree_build_openmp(ordered, count, &bounds, NULL, &tree);
    }
    if (status == BH_STATUS_OK) {
        status = bh_compute_accelerations_openmp(
            &tree, config->theta, config->G, config->epsilon, config->schedule, accelerations);
    }
    if (status == BH_STATUS_OK) {
        for (index = 0U; index < count; ++index) {
            const BHParticle *p = &ordered[index].particle;
            const double *a = accelerations[index].component;
            (void)printf("%s %" PRIu64 " %.17g %.17g %.17g %.17g %.17g %.17g %.17g"
                         " %.17g %.17g %.17g\n",
                         phase, p->original_id, p->mass,
                         p->position[0], p->position[1], p->position[2],
                         p->velocity[0], p->velocity[1], p->velocity[2], a[0], a[1], a[2]);
        }
    }
    bh_octree_destroy(&tree);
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
    int threads;

    if (argc != 8 || (strcmp(argv[2], "1") != 0 && strcmp(argv[2], "2") != 0) ||
        !parse_double(argv[3], &config.theta) || config.theta < 0.0 ||
        !parse_double(argv[4], &config.G) || config.G <= 0.0 ||
        !parse_double(argv[5], &config.epsilon) || config.epsilon <= 0.0 ||
        !parse_double(argv[6], &config.dt) || config.dt <= 0.0 ||
        (strcmp(argv[7], "1") != 0 && strcmp(argv[7], "2") != 0)) {
        (void)fputs("Usage: bh_cross_validation INPUT THREADS THETA G EPSILON DT STEPS\n", stderr);
        return EXIT_FAILURE;
    }
    threads = argv[2][0] == '1' ? 1 : 2;
    config.steps = argv[7][0] == '1' ? 1 : 2;
    input_status = bh_initial_conditions_load_seven_columns(argv[1], &particles, &count, &error_line);
    if (input_status != BH_INPUT_OK || count > MAX_PARTICLES) {
        (void)fprintf(stderr, "Input %s, line %zu, count %zu: %s\n", argv[1],
                      error_line, count, count > MAX_PARTICLES ? "too many particles"
                      : bh_input_status_string(input_status));
        free(particles);
        return EXIT_FAILURE;
    }

    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    status = emit_state("initial", particles, count, &config);
    if (status == BH_STATUS_OK) {
        status = bh_integrate_leapfrog_openmp(particles, count, &config);
    }
    if (status == BH_STATUS_OK) {
        status = emit_state("final", particles, count, &config);
    }
    free(particles);
    if (status != BH_STATUS_OK) {
        (void)fprintf(stderr, "C/OpenMP validation: %s\n", bh_status_string(status));
        return EXIT_FAILURE;
    }
    return fflush(stdout) == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
