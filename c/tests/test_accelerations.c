#include "barnes_hut.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        (void)fprintf(stderr, "%s:%d: check failed: %s\n", \
                      __FILE__, __LINE__, #condition); \
        return 1; \
    } \
} while (0)

static BHParticle particle(double x, double y, double z, double mass, uint64_t id)
{
    BHParticle result = {
        .position = {x, y, z}, .velocity = {0.0, 0.0, 0.0},
        .mass = mass, .original_id = id
    };
    return result;
}

static long double relative_error(
    const BHAcceleration *actual,
    const BHAcceleration *expected,
    size_t count
)
{
    long double error_squared = 0.0L;
    long double expected_squared = 0.0L;
    size_t index;
    size_t axis;
    for (index = 0U; index < count; ++index) {
        for (axis = 0U; axis < 3U; ++axis) {
            const long double difference =
                (long double)actual[index].component[axis] -
                (long double)expected[index].component[axis];
            error_squared += difference * difference;
            expected_squared += (long double)expected[index].component[axis] *
                                (long double)expected[index].component[axis];
        }
    }
    if (expected_squared == 0.0L) {
        return error_squared == 0.0L ? 0.0L : INFINITY;
    }
    return sqrtl(error_squared / expected_squared);
}

static int close_accelerations(
    const BHAcceleration *left,
    const BHAcceleration *right,
    size_t count,
    double tolerance
)
{
    size_t index;
    size_t axis;
    for (index = 0U; index < count; ++index) {
        for (axis = 0U; axis < 3U; ++axis) {
            const double scale = fmax(1.0, fmax(fabs(left[index].component[axis]),
                                                fabs(right[index].component[axis])));
            if (fabs(left[index].component[axis] - right[index].component[axis]) >
                tolerance * scale) {
                return 0;
            }
        }
    }
    return 1;
}

static int make_tree(
    const BHParticle *particles,
    size_t count,
    BHMortonParticle **ordered_out,
    BHOctree *tree
)
{
    BHSpatialBounds bounds;
    BHMortonParticle *ordered = NULL;
    BHOctreeConfig config = bh_octree_default_config();
    if (count > 0U) {
        ordered = (BHMortonParticle *)malloc(count * sizeof(*ordered));
        if (ordered == NULL) {
            return 0;
        }
    }
    if (bh_morton_sort(particles, count, ordered, &bounds) != BH_STATUS_OK ||
        bh_octree_build_openmp(ordered, count, &bounds, &config, tree) != BH_STATUS_OK) {
        free(ordered);
        return 0;
    }
    *ordered_out = ordered;
    return 1;
}

static void sorted_to_input_order(
    const BHMortonParticle *ordered,
    const BHAcceleration *sorted,
    size_t count,
    BHAcceleration *input_order
)
{
    size_t index;
    for (index = 0U; index < count; ++index) {
        input_order[ordered[index].original_index] = sorted[index];
    }
}

static int test_python_direct_and_barnes_hut_references(void)
{
    const BHParticle particles[6] = {
        {{-10.0, -10.0, -10.0}, {0.0, 0.0, 0.0}, 1.0, 0U},
        {{10.0, 10.0, 10.0}, {0.0, 0.0, 0.0}, 1.0, 1U},
        {{10.1, 10.0, 10.0}, {0.0, 0.0, 0.0}, 2.0, 2U},
        {{10.0, 10.1, 10.0}, {0.0, 0.0, 0.0}, 1.5, 3U},
        {{10.0, 10.0, 10.2}, {0.0, 0.0, 0.0}, 0.5, 4U},
        {{-5.0, 7.0, -3.0}, {0.0, 0.0, 0.0}, 3.0, 5U}
    };
    const double python_direct[6][3] = {
        {0.003654771524832551, 0.007818016499539397, 0.004346880794146265},
        {150.85373075205857, 113.14264925042362, 9.8476119414114},
        {-120.15400738841231, 41.18344528572441, 7.0662065260328655},
        {54.90812173825672, -133.87873127264882, 7.066172459062978},
        {14.136060946483523, 10.604350885901919, -69.20075489495265},
        {0.0068053908714558325, -0.0004787907832146856, 0.005582294870193866}
    };
    const double python_bh[6][3] = {
        {0.0036547811991500924, 0.00781802568805377, 0.00434689907093464},
        {150.8537307520587, 113.14264925042373, 9.847611941411406},
        {-120.15400738841241, 41.18344528572444, 7.066206526032865},
        {54.908121738256746, -133.87873127264893, 7.066172459062977},
        {14.136060946483516, 10.604350885901914, -69.20075489495264},
        {0.006805454336440298, -0.0004788649701103463, 0.005582400456711278}
    };
    BHAcceleration expected_direct[6];
    BHAcceleration expected_bh[6];
    BHAcceleration actual_direct[6];
    BHAcceleration sorted_bh[6];
    BHAcceleration input_order_bh[6];
    BHOctree tree = {0};
    BHMortonParticle *ordered = NULL;
    size_t index;
    size_t axis;

    for (index = 0U; index < 6U; ++index) {
        for (axis = 0U; axis < 3U; ++axis) {
            expected_direct[index].component[axis] = python_direct[index][axis];
            expected_bh[index].component[axis] = python_bh[index][axis];
        }
    }
    CHECK(bh_compute_accelerations_direct(particles, 6U, 0.8, 0.02,
                                          actual_direct) == BH_STATUS_OK);
    CHECK(relative_error(actual_direct, expected_direct, 6U) < 2.0e-14L);
    CHECK(make_tree(particles, 6U, &ordered, &tree));
    CHECK(bh_compute_accelerations_barnes_hut(&tree, 0.0, 0.8, 0.02,
                                              sorted_bh) == BH_STATUS_OK);
    sorted_to_input_order(ordered, sorted_bh, 6U, input_order_bh);
    CHECK(relative_error(input_order_bh, expected_direct, 6U) < 2.0e-14L);
    CHECK(bh_compute_accelerations_barnes_hut(&tree, 0.7, 0.8, 0.02,
                                              sorted_bh) == BH_STATUS_OK);
    sorted_to_input_order(ordered, sorted_bh, 6U, input_order_bh);
    /* Python and C use distinct valid Morton/tree geometries; 1e-12 bounds
       their approximation difference at theta=0.7 for this fixed fixture. */
    CHECK(relative_error(input_order_bh, expected_bh, 6U) < 1.0e-12L);
    bh_octree_destroy(&tree);
    free(ordered);
    return 0;
}

static int test_theta_zero_and_openmp_schedules(void)
{
    BHParticle particles[48];
    BHAcceleration direct[48];
    BHAcceleration sequential[48];
    BHAcceleration parallel[48];
    BHOctree tree = {0};
    BHMortonParticle *ordered = NULL;
    size_t index;
    for (index = 0U; index < 48U; ++index) {
        const double x = (double)((index * 17U) % 31U) / 7.0 - 2.0;
        const double y = (double)((index * 11U) % 23U) / 5.0 - 1.0;
        const double z = (double)((index * 7U) % 19U) / 3.0 - 2.0;
        const double mass = index % 9U == 0U ? 0.0 : 0.25 + (double)(index % 5U);
        particles[index] = particle(x, y, z, mass, (uint64_t)(100U + index));
    }
    CHECK(bh_compute_accelerations_direct(particles, 48U, 1.3, 0.07, direct) ==
          BH_STATUS_OK);
    CHECK(make_tree(particles, 48U, &ordered, &tree));
    CHECK(bh_compute_accelerations_barnes_hut(&tree, 0.0, 1.3, 0.07, sequential) ==
          BH_STATUS_OK);
    sorted_to_input_order(ordered, sequential, 48U, parallel);
    CHECK(relative_error(parallel, direct, 48U) < 2.0e-14L);
    for (index = (size_t)BH_SCHEDULE_STATIC; index <= (size_t)BH_SCHEDULE_GUIDED;
         ++index) {
        CHECK(bh_compute_accelerations_openmp(
                  &tree, 0.0, 1.3, 0.07, (BHSchedule)index, parallel) == BH_STATUS_OK);
        CHECK(close_accelerations(parallel, sequential, 48U, 2.0e-14));
    }
    bh_octree_destroy(&tree);
    free(ordered);
    return 0;
}

static int test_edge_cases_and_validation(void)
{
    const BHParticle coincident[3] = {
        {{1.0, -2.0, 3.0}, {0.0, 0.0, 0.0}, 1.0, 1U},
        {{1.0, -2.0, 3.0}, {0.0, 0.0, 0.0}, 2.0, 2U},
        {{1.0, -2.0, 3.0}, {0.0, 0.0, 0.0}, 0.0, 3U}
    };
    const BHParticle one = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 2.0, 8U};
    BHAcceleration result[3];
    BHAcceleration single_result;
    BHParticle invalid[2] = {
        {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 1.0, 0U},
        {{1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 1.0, 1U}
    };
    BHOctree empty = {0};
    BHOctree tree = {0};
    BHMortonParticle *ordered = NULL;
    BHSpatialBounds bounds;
    CHECK(bh_compute_accelerations_direct(NULL, 0U, 1.0, 0.01, NULL) == BH_STATUS_OK);
    CHECK(bh_compute_accelerations_direct(&one, 1U, 1.0, 0.01,
                                          &single_result) == BH_STATUS_OK);
    CHECK(single_result.component[0] == 0.0 && single_result.component[1] == 0.0 &&
          single_result.component[2] == 0.0);
    CHECK(bh_compute_accelerations_direct(coincident, 3U, 1.0, 0.01, result) ==
          BH_STATUS_OK);
    CHECK(result[0].component[0] == 0.0 && result[1].component[1] == 0.0);
    CHECK(make_tree(coincident, 3U, &ordered, &tree));
    CHECK(bh_compute_accelerations_openmp(&tree, 50.0, 1.0, 0.01,
                                          BH_SCHEDULE_DYNAMIC, result) == BH_STATUS_OK);
    CHECK(result[0].component[0] == 0.0 && result[2].component[2] == 0.0);
    bh_octree_destroy(&tree);
    free(ordered);
    {
        BHMortonParticle bad_ordered[2];
        BHOctreeConfig config = bh_octree_default_config();
        CHECK(bh_morton_sort(invalid, 2U, bad_ordered, &bounds) == BH_STATUS_OK);
        CHECK(bh_octree_build_sequential(bad_ordered, 2U, &bounds, &config, &tree) ==
              BH_STATUS_OK);
        invalid[0].mass = -1.0;
        CHECK(bh_compute_accelerations_direct(invalid, 2U, 1.0, 0.01, result) ==
              BH_STATUS_INVALID_MASS);
        CHECK(bh_compute_accelerations_barnes_hut(&tree, -0.1, 1.0, 0.01, result) ==
              BH_STATUS_INVALID_ARGUMENT);
        CHECK(bh_compute_accelerations_openmp(&tree, 0.5, 1.0, 0.01,
                                              (BHSchedule)99, result) ==
              BH_STATUS_INVALID_ARGUMENT);
        bh_octree_destroy(&tree);
    }
    CHECK(bh_compute_accelerations_barnes_hut(&empty, 0.5, 1.0, 0.01, NULL) ==
          BH_STATUS_OK);
    invalid[0] = particle(0.0, 0.0, 0.0, 1.0, 0U);
    invalid[1] = particle(1.0e-200, 0.0, 0.0, 1.0, 1U);
    CHECK(bh_compute_accelerations_direct(invalid, 2U, 1.0, 1.0e-200, result) ==
          BH_STATUS_NONFINITE_VALUE);
    return 0;
}

static int test_thread_diagnostics(void)
{
    const BHParticle particles[2] = {
        {.position = {-0.3, 0.0, 0.0}, .mass = 0.5, .original_id = 0U},
        {.position = {0.7, 0.1, 0.0}, .mass = 0.5, .original_id = 1U}
    };
    BHMortonParticle ordered[2];
    BHSpatialBounds bounds;
    BHOctree tree = {0};
    BHAcceleration plain[2], observed[2];
    BHForceThreadMetrics metrics[4];
    BHForceDiagnostics diagnostics = {metrics, 4U, 0};
    const int previous_threads = omp_get_max_threads();
    const int previous_dynamic = omp_get_dynamic();
    CHECK(bh_morton_sort(particles, 2U, ordered, &bounds) == BH_STATUS_OK);
    CHECK(bh_octree_build_sequential(ordered, 2U, &bounds, NULL, &tree) == BH_STATUS_OK);
    omp_set_dynamic(0);
    for (int requested = 1; requested <= 4; requested *= 2) {
        int effective = 0;
        omp_set_num_threads(requested);
#pragma omp parallel
        {
#pragma omp single
            effective = omp_get_num_threads();
        }
        for (int policy = BH_SCHEDULE_STATIC; policy <= BH_SCHEDULE_GUIDED; ++policy) {
            const BHSchedule schedule = (BHSchedule)policy;
            size_t targets = 0U, idle = 0U;
            CHECK(bh_compute_accelerations_openmp(&tree, 0.5, 1.0, 0.01,
                                                  schedule, plain) == BH_STATUS_OK);
            CHECK(bh_compute_accelerations_openmp_diagnostic(&tree, 0.5, 1.0, 0.01,
                      schedule, observed, &diagnostics) == BH_STATUS_OK);
            CHECK(memcmp(plain, observed, sizeof(plain)) == 0);
            CHECK(diagnostics.team_size == effective);
            for (int thread = 0; thread < effective; ++thread) {
                CHECK(isfinite(metrics[thread].work_seconds) && metrics[thread].work_seconds >= 0.0);
                targets += metrics[thread].targets;
                if (metrics[thread].targets == 0U) ++idle;
            }
            CHECK(targets == 2U);
            CHECK(effective <= 2 || idle >= (size_t)effective - 2U);
        }
    }
    omp_set_num_threads(previous_threads);
    omp_set_dynamic(previous_dynamic);
    bh_octree_destroy(&tree);
    return 0;
}

int main(void)
{
    CHECK(test_python_direct_and_barnes_hut_references() == 0);
    CHECK(test_theta_zero_and_openmp_schedules() == 0);
    CHECK(test_edge_cases_and_validation() == 0);
    CHECK(test_thread_diagnostics() == 0);
    (void)puts("All C acceleration tests passed.");
    return 0;
}
