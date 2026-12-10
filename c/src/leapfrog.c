#include "barnes_hut.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    long double sum;
    long double correction;
} BHLeapfrogSum;

static void bh_energy_sum_add(BHLeapfrogSum *sum, long double value)
{
    const long double combined = sum->sum + value;
    if (fabsl(sum->sum) >= fabsl(value)) {
        sum->correction += (sum->sum - combined) + value;
    } else {
        sum->correction += (value - combined) + sum->sum;
    }
    sum->sum = combined;
}

static int bh_valid_config(const BHLeapfrogConfig *config)
{
    return config != NULL && isfinite(config->dt) && config->dt > 0.0 &&
           isfinite(config->theta) && config->theta >= 0.0 &&
           isfinite(config->G) && config->G > 0.0 &&
           isfinite(config->epsilon) && config->epsilon > 0.0 &&
           config->steps >= 0 &&
           config->schedule >= BH_SCHEDULE_STATIC &&
           config->schedule <= BH_SCHEDULE_GUIDED;
}

static BHStatus bh_validate_leapfrog_particles(
    const BHParticle *particles,
    size_t count
)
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
            if (!isfinite(particles[index].position[axis]) ||
                !isfinite(particles[index].velocity[axis])) {
                return BH_STATUS_NONFINITE_VALUE;
            }
        }
    }
    return BH_STATUS_OK;
}

static BHStatus bh_compute_current_accelerations(
    const BHParticle *particles,
    size_t count,
    const BHLeapfrogConfig *config,
    int parallel,
    BHMortonParticle *ordered,
    BHAcceleration *sorted_acceleration,
    BHAcceleration *original_acceleration,
    BHForceDiagnostics *diagnostics
)
{
    BHSpatialBounds bounds;
    BHOctree tree = {0};
    BHStatus status;
    size_t index;

    status = bh_morton_sort(particles, count, ordered, &bounds);
    if (status != BH_STATUS_OK) {
        return status;
    }
    if (parallel != 0) {
        status = bh_octree_build_openmp(ordered, count, &bounds, NULL, &tree);
    } else {
        status = bh_octree_build_sequential(ordered, count, &bounds, NULL, &tree);
    }
    if (status != BH_STATUS_OK) {
        return status;
    }
    if (diagnostics != NULL) {
        status = bh_compute_accelerations_openmp_diagnostic(
            &tree, config->theta, config->G, config->epsilon,
            config->schedule, sorted_acceleration, diagnostics);
    } else if (parallel != 0) {
        status = bh_compute_accelerations_openmp(
            &tree, config->theta, config->G, config->epsilon,
            config->schedule, sorted_acceleration);
    } else {
        status = bh_compute_accelerations_barnes_hut(
            &tree, config->theta, config->G, config->epsilon,
            sorted_acceleration);
    }
    if (status == BH_STATUS_OK) {
        for (index = 0U; index < count; ++index) {
            original_acceleration[ordered[index].original_index] =
                sorted_acceleration[index];
        }
    }
    bh_octree_destroy(&tree);
    return status;
}

static BHStatus bh_kick_drift(
    BHParticle *particles,
    size_t count,
    const BHAcceleration *acceleration,
    double half_dt,
    double dt,
    BHStatus *particle_status,
    int parallel,
    BHSchedule schedule
)
{
    size_t index;
    BHStatus status = BH_STATUS_OK;

#ifdef _OPENMP
    if (parallel != 0) {
        switch (schedule) {
        case BH_SCHEDULE_STATIC:
#pragma omp parallel for schedule(static)
            for (index = 0U; index < count; ++index) {
                size_t axis;
                particle_status[index] = BH_STATUS_OK;
                for (axis = 0U; axis < 3U; ++axis) {
                    const double half_velocity = particles[index].velocity[axis] +
                        half_dt * acceleration[index].component[axis];
                    const double next_position = particles[index].position[axis] +
                        dt * half_velocity;
                    if (!isfinite(half_velocity) || !isfinite(next_position)) {
                        particle_status[index] = BH_STATUS_NONFINITE_VALUE;
                    } else {
                        particles[index].velocity[axis] = half_velocity;
                        particles[index].position[axis] = next_position;
                    }
                }
            }
            break;
        case BH_SCHEDULE_DYNAMIC:
#pragma omp parallel for schedule(dynamic)
            for (index = 0U; index < count; ++index) {
                size_t axis;
                particle_status[index] = BH_STATUS_OK;
                for (axis = 0U; axis < 3U; ++axis) {
                    const double half_velocity = particles[index].velocity[axis] +
                        half_dt * acceleration[index].component[axis];
                    const double next_position = particles[index].position[axis] +
                        dt * half_velocity;
                    if (!isfinite(half_velocity) || !isfinite(next_position)) {
                        particle_status[index] = BH_STATUS_NONFINITE_VALUE;
                    } else {
                        particles[index].velocity[axis] = half_velocity;
                        particles[index].position[axis] = next_position;
                    }
                }
            }
            break;
        case BH_SCHEDULE_GUIDED:
#pragma omp parallel for schedule(guided)
            for (index = 0U; index < count; ++index) {
                size_t axis;
                particle_status[index] = BH_STATUS_OK;
                for (axis = 0U; axis < 3U; ++axis) {
                    const double half_velocity = particles[index].velocity[axis] +
                        half_dt * acceleration[index].component[axis];
                    const double next_position = particles[index].position[axis] +
                        dt * half_velocity;
                    if (!isfinite(half_velocity) || !isfinite(next_position)) {
                        particle_status[index] = BH_STATUS_NONFINITE_VALUE;
                    } else {
                        particles[index].velocity[axis] = half_velocity;
                        particles[index].position[axis] = next_position;
                    }
                }
            }
            break;
        }
    } else
#else
    (void)parallel;
    (void)schedule;
#endif
    {
        for (index = 0U; index < count; ++index) {
            size_t axis;
            particle_status[index] = BH_STATUS_OK;
            for (axis = 0U; axis < 3U; ++axis) {
                const double half_velocity = particles[index].velocity[axis] +
                    half_dt * acceleration[index].component[axis];
                const double next_position = particles[index].position[axis] +
                    dt * half_velocity;
                if (!isfinite(half_velocity) || !isfinite(next_position)) {
                    particle_status[index] = BH_STATUS_NONFINITE_VALUE;
                } else {
                    particles[index].velocity[axis] = half_velocity;
                    particles[index].position[axis] = next_position;
                }
            }
        }
    }
    for (index = 0U; index < count; ++index) {
        if (particle_status[index] != BH_STATUS_OK) {
            status = particle_status[index];
            break;
        }
    }
    return status;
}

static BHStatus bh_final_kick(
    BHParticle *particles,
    size_t count,
    const BHAcceleration *acceleration,
    double half_dt,
    BHStatus *particle_status,
    int parallel,
    BHSchedule schedule
)
{
    size_t index;
    BHStatus status = BH_STATUS_OK;
#ifdef _OPENMP
    if (parallel != 0) {
        switch (schedule) {
        case BH_SCHEDULE_STATIC:
#pragma omp parallel for schedule(static)
            for (index = 0U; index < count; ++index) {
                size_t axis;
                particle_status[index] = BH_STATUS_OK;
                for (axis = 0U; axis < 3U; ++axis) {
                    const double value = particles[index].velocity[axis] +
                        half_dt * acceleration[index].component[axis];
                    if (!isfinite(value)) {
                        particle_status[index] = BH_STATUS_NONFINITE_VALUE;
                    } else {
                        particles[index].velocity[axis] = value;
                    }
                }
            }
            break;
        case BH_SCHEDULE_DYNAMIC:
#pragma omp parallel for schedule(dynamic)
            for (index = 0U; index < count; ++index) {
                size_t axis;
                particle_status[index] = BH_STATUS_OK;
                for (axis = 0U; axis < 3U; ++axis) {
                    const double value = particles[index].velocity[axis] +
                        half_dt * acceleration[index].component[axis];
                    if (!isfinite(value)) {
                        particle_status[index] = BH_STATUS_NONFINITE_VALUE;
                    } else {
                        particles[index].velocity[axis] = value;
                    }
                }
            }
            break;
        case BH_SCHEDULE_GUIDED:
#pragma omp parallel for schedule(guided)
            for (index = 0U; index < count; ++index) {
                size_t axis;
                particle_status[index] = BH_STATUS_OK;
                for (axis = 0U; axis < 3U; ++axis) {
                    const double value = particles[index].velocity[axis] +
                        half_dt * acceleration[index].component[axis];
                    if (!isfinite(value)) {
                        particle_status[index] = BH_STATUS_NONFINITE_VALUE;
                    } else {
                        particles[index].velocity[axis] = value;
                    }
                }
            }
            break;
        }
    } else
#else
    (void)parallel;
    (void)schedule;
#endif
    {
        for (index = 0U; index < count; ++index) {
            size_t axis;
            particle_status[index] = BH_STATUS_OK;
            for (axis = 0U; axis < 3U; ++axis) {
                const double value = particles[index].velocity[axis] +
                    half_dt * acceleration[index].component[axis];
                if (!isfinite(value)) {
                    particle_status[index] = BH_STATUS_NONFINITE_VALUE;
                } else {
                    particles[index].velocity[axis] = value;
                }
            }
        }
    }
    for (index = 0U; index < count; ++index) {
        if (particle_status[index] != BH_STATUS_OK) {
            status = particle_status[index];
            break;
        }
    }
    return status;
}

static BHStatus bh_integrate(
    BHParticle *particles,
    size_t count,
    const BHLeapfrogConfig *config,
    int parallel,
    int64_t every,
    BHLeapfrogObserver observer,
    void *context,
    BHForceDiagnostics *evaluations
)
{
    BHMortonParticle *ordered = NULL;
    BHAcceleration *sorted_acceleration = NULL;
    BHAcceleration *acceleration = NULL;
    BHStatus *particle_status = NULL;
    BHStatus status;
    int64_t step;
    const double half_dt = config == NULL ? 0.0 : 0.5 * config->dt;

    if ((count > 0U && particles == NULL) || !bh_valid_config(config)) {
        return BH_STATUS_INVALID_ARGUMENT;
    }
    status = bh_validate_leapfrog_particles(particles, count);
    if (status != BH_STATUS_OK || count == 0U || config->steps == 0U) {
        return status;
    }
    if (count > SIZE_MAX / sizeof(*ordered) ||
        count > SIZE_MAX / sizeof(*sorted_acceleration) ||
        count > SIZE_MAX / sizeof(*particle_status)) {
        return BH_STATUS_SIZE_OVERFLOW;
    }
    ordered = (BHMortonParticle *)malloc(count * sizeof(*ordered));
    sorted_acceleration = (BHAcceleration *)malloc(count * sizeof(*sorted_acceleration));
    acceleration = (BHAcceleration *)malloc(count * sizeof(*acceleration));
    particle_status = (BHStatus *)malloc(count * sizeof(*particle_status));
    if (ordered == NULL || sorted_acceleration == NULL || acceleration == NULL ||
        particle_status == NULL) {
        status = BH_STATUS_ALLOCATION_FAILURE;
        goto cleanup;
    }

    status = bh_compute_current_accelerations(
        particles, count, config, parallel, ordered, sorted_acceleration, acceleration,
        evaluations);
    if (status != BH_STATUS_OK) {
        goto cleanup;
    }
    for (step = 0U; step < config->steps; ++step) {
        status = bh_kick_drift(particles, count, acceleration, half_dt, config->dt,
                               particle_status, parallel, config->schedule);
        if (status != BH_STATUS_OK) {
            goto cleanup;
        }
        /* Re-sort and rebuild the borrowed tree for this new geometry. */
        status = bh_compute_current_accelerations(
            particles, count, config, parallel, ordered, sorted_acceleration,
            acceleration, evaluations == NULL ? NULL : &evaluations[(size_t)step + 1U]);
        if (status != BH_STATUS_OK) {
            goto cleanup;
        }
        status = bh_final_kick(particles, count, acceleration, half_dt,
                               particle_status, parallel, config->schedule);
        if (status != BH_STATUS_OK) {
            goto cleanup;
        }
        if (observer != NULL && ((step + 1) % every == 0 || step + 1 == config->steps)) {
            status = observer(step + 1, particles, count, context);
            if (status != BH_STATUS_OK) {
                goto cleanup;
            }
        }
    }
    status = bh_validate_leapfrog_particles(particles, count);

cleanup:
    free(particle_status);
    free(acceleration);
    free(sorted_acceleration);
    free(ordered);
    return status;
}

BHLeapfrogConfig bh_leapfrog_default_config(void)
{
    const BHLeapfrogConfig config = {
        .dt = 0.01,
        .theta = 0.5,
        .G = 1.0,
        .epsilon = 0.01,
        .steps = 1U,
        .schedule = BH_SCHEDULE_STATIC
    };
    return config;
}

BHStatus bh_integrate_leapfrog(
    BHParticle *particles,
    size_t count,
    const BHLeapfrogConfig *config
)
{
    return bh_integrate(particles, count, config, 0, 1, NULL, NULL, NULL);
}

BHStatus bh_integrate_leapfrog_openmp(
    BHParticle *particles,
    size_t count,
    const BHLeapfrogConfig *config
)
{
    return bh_integrate(particles, count, config, 1, 1, NULL, NULL, NULL);
}

BHStatus bh_integrate_leapfrog_openmp_diagnostic(
    BHParticle *particles, size_t count, const BHLeapfrogConfig *config,
    BHForceDiagnostics *evaluations, size_t evaluation_count
)
{
    if (!bh_valid_config(config) ||
        (count > 0U && config->steps > 0 &&
         (evaluations == NULL || (uintmax_t)config->steps >= (uintmax_t)evaluation_count))) {
        return BH_STATUS_INVALID_ARGUMENT;
    }
    return bh_integrate(particles, count, config, 1, 1, NULL, NULL, evaluations);
}

BHStatus bh_integrate_leapfrog_openmp_observed(
    BHParticle *particles, size_t count, const BHLeapfrogConfig *config,
    int64_t every, BHLeapfrogObserver observer, void *context
)
{
    if (every <= 0 || observer == NULL) {
        return BH_STATUS_INVALID_ARGUMENT;
    }
    return bh_integrate(particles, count, config, 1, every, observer, context, NULL);
}

static BHStatus bh_validate_energy_particles(const BHParticle *particles, size_t count)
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
            if (!isfinite(particles[index].position[axis]) ||
                !isfinite(particles[index].velocity[axis])) {
                return BH_STATUS_NONFINITE_VALUE;
            }
        }
    }
    return BH_STATUS_OK;
}

BHStatus bh_calculate_energy(
    const BHParticle *particles,
    size_t count,
    double G,
    double epsilon,
    BHEnergy *energy
)
{
    BHLeapfrogSum kinetic = {0.0L, 0.0L};
    BHLeapfrogSum potential = {0.0L, 0.0L};
    BHStatus status;
    size_t first;
    if ((count > 0U && particles == NULL) || energy == NULL ||
        !isfinite(G) || G <= 0.0 || !isfinite(epsilon) || epsilon <= 0.0) {
        return BH_STATUS_INVALID_ARGUMENT;
    }
    status = bh_validate_energy_particles(particles, count);
    if (status != BH_STATUS_OK) {
        return status;
    }
    for (first = 0U; first < count; ++first) {
        long double speed_squared = 0.0L;
        size_t axis;
        size_t second;
        for (axis = 0U; axis < 3U; ++axis) {
            const long double velocity = (long double)particles[first].velocity[axis];
            speed_squared += velocity * velocity;
        }
        bh_energy_sum_add(&kinetic,
            0.5L * (long double)particles[first].mass * speed_squared);
        for (second = first + 1U; second < count; ++second) {
            long double separation[3];
            long double distance;
            long double pair_potential;
            for (axis = 0U; axis < 3U; ++axis) {
                separation[axis] = (long double)particles[first].position[axis] -
                                   (long double)particles[second].position[axis];
            }
            distance = hypotl(hypotl(separation[0], separation[1]),
                              hypotl(separation[2], (long double)epsilon));
            pair_potential = -(long double)G *
                (long double)particles[first].mass *
                (long double)particles[second].mass / distance;
            if (!isfinite(pair_potential)) {
                return BH_STATUS_NONFINITE_VALUE;
            }
            bh_energy_sum_add(&potential, pair_potential);
        }
    }
    kinetic.sum += kinetic.correction;
    potential.sum += potential.correction;
    if (!isfinite(kinetic.sum) || !isfinite(potential.sum) ||
        fabsl(kinetic.sum) > (long double)DBL_MAX ||
        fabsl(potential.sum) > (long double)DBL_MAX ||
        fabsl(kinetic.sum + potential.sum) > (long double)DBL_MAX) {
        return BH_STATUS_NONFINITE_VALUE;
    }
    energy->kinetic = (double)kinetic.sum;
    energy->potential = (double)potential.sum;
    energy->total = energy->kinetic + energy->potential;
    if (!isfinite(energy->total)) {
        return BH_STATUS_NONFINITE_VALUE;
    }
    return BH_STATUS_OK;
}
