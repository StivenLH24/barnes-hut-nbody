#include "barnes_hut.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define BH_TRAVERSAL_STACK_CAPACITY (7U * BH_MORTON_BITS_PER_AXIS + 1U)

typedef struct {
    long double sum;
    long double correction;
} BHCompensatedSum;

static void bh_sum_add(BHCompensatedSum *sum, long double value)
{
    const long double combined = sum->sum + value;
    if (fabsl(sum->sum) >= fabsl(value)) {
        sum->correction += (sum->sum - combined) + value;
    } else {
        sum->correction += (value - combined) + sum->sum;
    }
    sum->sum = combined;
}

static int bh_valid_parameters(double theta, double G, double epsilon)
{
    return isfinite(theta) && theta >= 0.0 && isfinite(G) && G > 0.0 &&
           isfinite(epsilon) && epsilon > 0.0;
}

static BHStatus bh_validate_particle_array(const BHParticle *particles, size_t count)
{
    size_t index;
    for (index = 0U; index < count; ++index) {
        size_t axis;
        if (!isfinite(particles[index].mass)) {
            return BH_STATUS_NONFINITE_VALUE;
        }
        if (particles[index].mass < 0.0) {
            return BH_STATUS_INVALID_MASS;
        }
        for (axis = 0U; axis < 3U; ++axis) {
            if (!isfinite(particles[index].position[axis])) {
                return BH_STATUS_NONFINITE_VALUE;
            }
        }
    }
    return BH_STATUS_OK;
}

static BHStatus bh_source_acceleration(
    const double target[3],
    const double source[3],
    double mass,
    double G,
    double epsilon,
    double result[3]
)
{
    long double displacement[3];
    long double scale;
    long double normalized_squared;
    long double log_distance;
    size_t axis;

    for (axis = 0U; axis < 3U; ++axis) {
        displacement[axis] = (long double)source[axis] - (long double)target[axis];
        if (!isfinite(displacement[axis]) ||
            fabsl(displacement[axis]) > (long double)DBL_MAX) {
            return BH_STATUS_NONFINITE_VALUE;
        }
    }
    if (mass == 0.0) {
        result[0] = 0.0;
        result[1] = 0.0;
        result[2] = 0.0;
        return BH_STATUS_OK;
    }
    scale = (long double)epsilon;
    for (axis = 0U; axis < 3U; ++axis) {
        if (fabsl(displacement[axis]) > scale) {
            scale = fabsl(displacement[axis]);
        }
    }
    normalized_squared = ((long double)epsilon / scale) *
                         ((long double)epsilon / scale);
    for (axis = 0U; axis < 3U; ++axis) {
        const long double normalized = displacement[axis] / scale;
        normalized_squared += normalized * normalized;
    }
    log_distance = logl(scale) + 0.5L * logl(normalized_squared);
    for (axis = 0U; axis < 3U; ++axis) {
        long double log_magnitude;
        long double magnitude;
        if (displacement[axis] == 0.0L) {
            result[axis] = 0.0;
            continue;
        }
        log_magnitude = logl((long double)G) + logl((long double)mass) +
                        logl(fabsl(displacement[axis])) - 3.0L * log_distance;
        if (!isfinite(log_magnitude) || log_magnitude > logl((long double)DBL_MAX)) {
            return BH_STATUS_NONFINITE_VALUE;
        }
        magnitude = expl(log_magnitude);
        if (!isfinite(magnitude) || magnitude > (long double)DBL_MAX) {
            return BH_STATUS_NONFINITE_VALUE;
        }
        result[axis] = copysign((double)magnitude, (double)displacement[axis]);
        if (!isfinite(result[axis])) {
            return BH_STATUS_NONFINITE_VALUE;
        }
    }
    return BH_STATUS_OK;
}

BHStatus bh_compute_accelerations_direct(
    const BHParticle *particles,
    size_t count,
    double G,
    double epsilon,
    BHAcceleration *accelerations
)
{
    size_t target_index;
    BHStatus status;
    if ((count > 0U && (particles == NULL || accelerations == NULL)) ||
        !bh_valid_parameters(0.0, G, epsilon)) {
        return BH_STATUS_INVALID_ARGUMENT;
    }
    status = bh_validate_particle_array(particles, count);
    if (status != BH_STATUS_OK) {
        return status;
    }
    for (target_index = 0U; target_index < count; ++target_index) {
        BHCompensatedSum sums[3] = {{0.0L, 0.0L}, {0.0L, 0.0L}, {0.0L, 0.0L}};
        size_t source_index;
        size_t axis;
        for (source_index = 0U; source_index < count; ++source_index) {
            double contribution[3];
            if (source_index == target_index) {
                continue;
            }
            status = bh_source_acceleration(
                particles[target_index].position, particles[source_index].position,
                particles[source_index].mass, G, epsilon, contribution);
            if (status != BH_STATUS_OK) {
                return status;
            }
            for (axis = 0U; axis < 3U; ++axis) {
                bh_sum_add(&sums[axis], (long double)contribution[axis]);
            }
        }
        for (axis = 0U; axis < 3U; ++axis) {
            const long double value = sums[axis].sum + sums[axis].correction;
            if (!isfinite(value) || fabsl(value) > (long double)DBL_MAX) {
                return BH_STATUS_NONFINITE_VALUE;
            }
            accelerations[target_index].component[axis] = (double)value;
        }
    }
    return BH_STATUS_OK;
}

static BHStatus bh_validate_tree(const BHOctree *tree)
{
    size_t index;
    if (tree == NULL || (tree->particle_count > 0U && tree->particles == NULL) ||
        (tree->particle_count == 0U && tree->root != NULL)) {
        return BH_STATUS_INVALID_ARGUMENT;
    }
    if (tree->particle_count == 0U) {
        return BH_STATUS_OK;
    }
    if (tree->root == NULL || tree->root->start != 0U ||
        tree->root->end != tree->particle_count) {
        return BH_STATUS_INVALID_ARGUMENT;
    }
    for (index = 0U; index < tree->particle_count; ++index) {
        const BHParticle *particle = &tree->particles[index].particle;
        size_t axis;
        if (!isfinite(particle->mass)) {
            return BH_STATUS_NONFINITE_VALUE;
        }
        if (particle->mass < 0.0) {
            return BH_STATUS_INVALID_MASS;
        }
        for (axis = 0U; axis < 3U; ++axis) {
            if (!isfinite(particle->position[axis])) {
                return BH_STATUS_NONFINITE_VALUE;
            }
        }
    }
    return BH_STATUS_OK;
}

static int bh_accept_node(const BHOctreeNode *node, const double target[3], double theta)
{
    long double delta[3];
    long double distance;
    size_t axis;
    if (node->mass == 0.0) {
        return 0;
    }
    for (axis = 0U; axis < 3U; ++axis) {
        delta[axis] = (long double)node->center_of_mass[axis] -
                      (long double)target[axis];
    }
    distance = hypotl(hypotl(delta[0], delta[1]), delta[2]);
    if (distance == 0.0L) {
        return 0;
    }
    return ((long double)node->size / distance) < (long double)theta;
}

static BHStatus bh_compute_target(
    const BHOctree *tree,
    size_t target_index,
    double theta,
    double G,
    double epsilon,
    BHAcceleration *acceleration
)
{
    const BHParticle *target = &tree->particles[target_index].particle;
    const BHOctreeNode *stack[BH_TRAVERSAL_STACK_CAPACITY];
    size_t stack_size = 0U;
    BHCompensatedSum sums[3] = {{0.0L, 0.0L}, {0.0L, 0.0L}, {0.0L, 0.0L}};
    size_t axis;

    stack[stack_size++] = tree->root;
    while (stack_size > 0U) {
        const BHOctreeNode *node = stack[--stack_size];
        int leaf = 1;
        size_t child;
        if (node->mass == 0.0) {
            continue;
        }
        for (child = 0U; child < 8U; ++child) {
            if (node->children[child] != NULL) {
                leaf = 0;
                break;
            }
        }
        if (leaf != 0) {
            size_t source_index;
            for (source_index = node->start; source_index < node->end; ++source_index) {
                double contribution[3];
                BHStatus status;
                if (source_index == target_index) {
                    continue;
                }
                status = bh_source_acceleration(
                    target->position,
                    tree->particles[source_index].particle.position,
                    tree->particles[source_index].particle.mass,
                    G,
                    epsilon,
                    contribution);
                if (status != BH_STATUS_OK) {
                    return status;
                }
                for (axis = 0U; axis < 3U; ++axis) {
                    bh_sum_add(&sums[axis], (long double)contribution[axis]);
                }
            }
        } else if (!(target_index >= node->start && target_index < node->end) &&
                   bh_accept_node(node, target->position, theta) != 0) {
            double contribution[3];
            BHStatus status = bh_source_acceleration(
                target->position, node->center_of_mass, node->mass,
                G, epsilon, contribution);
            if (status != BH_STATUS_OK) {
                return status;
            }
            for (axis = 0U; axis < 3U; ++axis) {
                bh_sum_add(&sums[axis], (long double)contribution[axis]);
            }
        } else {
            /* Reverse push order so the traversal visits octants 0 through 7. */
            for (child = 8U; child > 0U; --child) {
                const BHOctreeNode *child_node = node->children[child - 1U];
                if (child_node != NULL) {
                    if (stack_size >= BH_TRAVERSAL_STACK_CAPACITY) {
                        return BH_STATUS_SIZE_OVERFLOW;
                    }
                    stack[stack_size++] = child_node;
                }
            }
        }
    }
    for (axis = 0U; axis < 3U; ++axis) {
        const long double value = sums[axis].sum + sums[axis].correction;
        if (!isfinite(value) || fabsl(value) > (long double)DBL_MAX) {
            return BH_STATUS_NONFINITE_VALUE;
        }
        acceleration->component[axis] = (double)value;
    }
    return BH_STATUS_OK;
}

#ifdef _OPENMP
static void bh_compute_tree_threads(
    const BHOctree *tree, double theta, double G, double epsilon,
    BHSchedule schedule, BHAcceleration *accelerations, BHStatus *target_status,
    BHForceDiagnostics *diagnostics
)
{
#pragma omp parallel
    {
        const int thread = omp_get_thread_num();
        size_t targets = 0U;
        const double started = omp_get_wtime();
        switch (schedule) {
        case BH_SCHEDULE_STATIC:
#pragma omp for schedule(static) nowait
            for (size_t index = 0U; index < tree->particle_count; ++index) {
                target_status[index] = bh_compute_target(
                    tree, index, theta, G, epsilon, &accelerations[index]);
                ++targets;
            }
            break;
        case BH_SCHEDULE_DYNAMIC:
#pragma omp for schedule(dynamic) nowait
            for (size_t index = 0U; index < tree->particle_count; ++index) {
                target_status[index] = bh_compute_target(
                    tree, index, theta, G, epsilon, &accelerations[index]);
                ++targets;
            }
            break;
        case BH_SCHEDULE_GUIDED:
#pragma omp for schedule(guided) nowait
            for (size_t index = 0U; index < tree->particle_count; ++index) {
                target_status[index] = bh_compute_target(
                    tree, index, theta, G, epsilon, &accelerations[index]);
                ++targets;
            }
            break;
        }
        const double elapsed = omp_get_wtime() - started;
        diagnostics->threads[thread] = (BHForceThreadMetrics){targets, elapsed};
        if (thread == 0) {
            diagnostics->team_size = omp_get_num_threads();
        }
        /* The parallel region's implicit join is the final synchronization. */
    }
}
#endif

static BHStatus bh_compute_tree(
    const BHOctree *tree,
    double theta,
    double G,
    double epsilon,
    BHSchedule schedule,
    BHAcceleration *accelerations,
    int parallel,
    BHForceDiagnostics *diagnostics
)
{
    BHStatus status;
    BHStatus *target_status = NULL;
    size_t index;
    if (tree == NULL || (tree->particle_count > 0U && accelerations == NULL) ||
        !bh_valid_parameters(theta, G, epsilon) ||
        schedule < BH_SCHEDULE_STATIC || schedule > BH_SCHEDULE_GUIDED) {
        return BH_STATUS_INVALID_ARGUMENT;
    }
    status = bh_validate_tree(tree);
    if (status != BH_STATUS_OK) {
        return status;
    }
    if (diagnostics != NULL) {
        diagnostics->team_size = 0;
#ifdef _OPENMP
        if (diagnostics->threads == NULL ||
            diagnostics->capacity < (size_t)omp_get_max_threads()) {
            return BH_STATUS_INVALID_ARGUMENT;
        }
#else
        return BH_STATUS_INVALID_ARGUMENT;
#endif
    }
    if (tree->particle_count == 0U) {
        return BH_STATUS_OK;
    }
    if (tree->particle_count > SIZE_MAX / sizeof(*target_status)) {
        return BH_STATUS_SIZE_OVERFLOW;
    }
    target_status = (BHStatus *)malloc(tree->particle_count * sizeof(*target_status));
    if (target_status == NULL) {
        return BH_STATUS_ALLOCATION_FAILURE;
    }
#ifdef _OPENMP
    if (diagnostics != NULL) {
        bh_compute_tree_threads(tree, theta, G, epsilon, schedule, accelerations,
                                target_status, diagnostics);
    } else if (parallel != 0) {
        switch (schedule) {
        case BH_SCHEDULE_STATIC:
#pragma omp parallel for schedule(static)
            for (index = 0U; index < tree->particle_count; ++index) {
                target_status[index] = bh_compute_target(
                    tree, index, theta, G, epsilon, &accelerations[index]);
            }
            break;
        case BH_SCHEDULE_DYNAMIC:
#pragma omp parallel for schedule(dynamic)
            for (index = 0U; index < tree->particle_count; ++index) {
                target_status[index] = bh_compute_target(
                    tree, index, theta, G, epsilon, &accelerations[index]);
            }
            break;
        case BH_SCHEDULE_GUIDED:
#pragma omp parallel for schedule(guided)
            for (index = 0U; index < tree->particle_count; ++index) {
                target_status[index] = bh_compute_target(
                    tree, index, theta, G, epsilon, &accelerations[index]);
            }
            break;
        }
    } else
#else
    (void)parallel;
#endif
    {
        for (index = 0U; index < tree->particle_count; ++index) {
            target_status[index] = bh_compute_target(
                tree, index, theta, G, epsilon, &accelerations[index]);
        }
    }
    status = BH_STATUS_OK;
    for (index = 0U; index < tree->particle_count; ++index) {
        if (target_status[index] != BH_STATUS_OK) {
            status = target_status[index];
            break;
        }
    }
    free(target_status);
    return status;
}

BHStatus bh_compute_accelerations_barnes_hut(
    const BHOctree *tree,
    double theta,
    double G,
    double epsilon,
    BHAcceleration *accelerations
)
{
    return bh_compute_tree(tree, theta, G, epsilon, BH_SCHEDULE_STATIC,
                           accelerations, 0, NULL);
}

BHStatus bh_compute_accelerations_openmp(
    const BHOctree *tree,
    double theta,
    double G,
    double epsilon,
    BHSchedule schedule,
    BHAcceleration *accelerations
)
{
    return bh_compute_tree(tree, theta, G, epsilon, schedule, accelerations, 1, NULL);
}

BHStatus bh_compute_accelerations_openmp_diagnostic(
    const BHOctree *tree, double theta, double G, double epsilon,
    BHSchedule schedule, BHAcceleration *accelerations, BHForceDiagnostics *diagnostics
)
{
    if (diagnostics == NULL) {
        return BH_STATUS_INVALID_ARGUMENT;
    }
    return bh_compute_tree(tree, theta, G, epsilon, schedule, accelerations, 1, diagnostics);
}
