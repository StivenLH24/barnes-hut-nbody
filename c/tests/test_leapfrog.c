#include "barnes_hut.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <omp.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        (void)fprintf(stderr, "%s:%d: check failed: %s\n", \
                      __FILE__, __LINE__, #condition); \
        return 1; \
    } \
} while (0)

static const double PYTHON_POSITIONS_1[6][3] = {
    {-9.999979992690438, -10.000039984363948, -9.999939991306201},
    {10.000281707461504, 10.000306285298501, 10.000019695223882},
    {10.099799691985222, 10.000082366890572, 9.999954132413052},
    {10.000109816243477, 10.099712242537453, 10.000034132344918},
    {10.000088272121893, 10.000061208701771, 10.199861598490209},
    {-5.000039986389091, 7.00001999904227, -2.9999199888351993}
};

static const double PYTHON_VELOCITIES_1[6][3] = {
    {0.010007309531551005, -0.019984363962063045, 0.030008693782840143},
    {0.2928784616169806, 0.26720734203636576, 0.019626873762578892},
    {-0.22128267890880765, 0.0827981610872569, -0.015767479619767003},
    {0.1103283302315119, -0.27895850386881504, 0.024100046675338237},
    {0.05829251761249259, 0.041242656584051546, -0.1385683439546958},
    {-0.01998638902870454, 0.00999904227880319, 0.04001116477623678}
};

static const double PYTHON_POSITIONS_4[6][3] = {
    {-9.999919883048237, -10.000159749823716, -9.99975986089984},
    {10.004850317954004, 10.004012599712537, 10.000312176074583},
    {10.096230489314921, 10.001352283331297, 9.999991228283724},
    {10.00180027519055, 10.095541035169788, 10.000305728777068},
    {10.00069504070737, 10.000502153314251, 10.197772198390924},
    {-5.000159782222955, 7.000079984676671, -2.999679821364172}
};

static const double PYTHON_VELOCITIES_4[6][3] = {
    {0.010029237756290318, -0.019937456009276065, 0.030034774947987702},
    {1.2563778985602085, 0.9851693794311449, 0.07747258570841203},
    {-0.9901054545635106, 0.34902595497643085, 0.028948052293644708},
    {0.46418079269808404, -1.1343173799734194, 0.06664549735351445},
    {0.14473850274624542, 0.10640745450748343, -0.5610113700221552},
    {-0.0199455553627918, 0.009996169220246362, 0.04004465880930334}
};

static const uint64_t ORIGINAL_IDS[6] = {501U, 17U, 999U, 53U, 72U, 4U};

static BHParticle make_particle(
    double x, double y, double z,
    double vx, double vy, double vz,
    double mass, uint64_t id
)
{
    const BHParticle particle = {
        .position = {x, y, z}, .velocity = {vx, vy, vz},
        .mass = mass, .original_id = id
    };
    return particle;
}

static void make_reference_state(BHParticle particles[6])
{
    particles[0] = make_particle(-10.0, -10.0, -10.0, 0.01, -0.02, 0.03, 1.0, 501U);
    particles[1] = make_particle(10.0, 10.0, 10.0, -0.01, 0.04, 0.0, 1.0, 17U);
    particles[2] = make_particle(10.1, 10.0, 10.0, 0.02, 0.0, -0.03, 2.0, 999U);
    particles[3] = make_particle(10.0, 10.1, 10.0, 0.0, -0.01, 0.01, 1.5, 53U);
    particles[4] = make_particle(10.0, 10.0, 10.2, 0.03, 0.02, 0.0, 0.5, 72U);
    particles[5] = make_particle(-5.0, 7.0, -3.0, -0.02, 0.01, 0.04, 3.0, 4U);
}

static int state_matches_reference(
    const BHParticle particles[6],
    const double expected_positions[6][3],
    const double expected_velocities[6][3],
    double tolerance
)
{
    size_t index;
    size_t axis;
    for (index = 0U; index < 6U; ++index) {
        for (axis = 0U; axis < 3U; ++axis) {
            const double position_scale = fmax(1.0, fabs(expected_positions[index][axis]));
            const double velocity_scale = fmax(1.0, fabs(expected_velocities[index][axis]));
            if (fabs(particles[index].position[axis] - expected_positions[index][axis]) >
                    tolerance * position_scale ||
                fabs(particles[index].velocity[axis] - expected_velocities[index][axis]) >
                    tolerance * velocity_scale) {
                return 0;
            }
        }
    }
    return 1;
}

static int close_to(double left, double right)
{
    const double scale = fmax(1.0, fmax(fabs(left), fabs(right)));
    return fabs(left - right) <= 2.0e-14 * scale;
}

static int test_python_one_and_multiple_steps(void)
{
    BHParticle particles[6];
    BHLeapfrogConfig config = bh_leapfrog_default_config();
    size_t index;
    make_reference_state(particles);
    config.dt = 0.002;
    config.theta = 0.5;
    config.G = 0.8;
    config.epsilon = 0.02;
    config.steps = 1;
    CHECK(bh_integrate_leapfrog(particles, 6U, &config) == BH_STATUS_OK);
    CHECK(state_matches_reference(particles, PYTHON_POSITIONS_1,
                                  PYTHON_VELOCITIES_1, 2.0e-12));
    CHECK(particles[0].original_id == 501U && particles[1].original_id == 17U &&
          particles[2].original_id == 999U && particles[3].original_id == 53U &&
          particles[4].original_id == 72U && particles[5].original_id == 4U);

    make_reference_state(particles);
    config.steps = 4;
    CHECK(bh_integrate_leapfrog(particles, 6U, &config) == BH_STATUS_OK);
    CHECK(state_matches_reference(particles, PYTHON_POSITIONS_4,
                                  PYTHON_VELOCITIES_4, 2.0e-12));
    for (index = 0U; index < 6U; ++index) {
        CHECK(particles[index].original_id == ORIGINAL_IDS[index]);
    }
    return 0;
}

static int test_openmp_equivalence_and_zero_steps(void)
{
    BHParticle sequential[6];
    BHParticle parallel[6];
    BHLeapfrogConfig config = bh_leapfrog_default_config();
    size_t index;
    make_reference_state(sequential);
    (void)memcpy(parallel, sequential, sizeof(sequential));
    config.dt = 0.002;
    config.theta = 0.5;
    config.G = 0.8;
    config.epsilon = 0.02;
    config.steps = 0;
    CHECK(bh_integrate_leapfrog(sequential, 6U, &config) == BH_STATUS_OK);
    CHECK(memcmp(sequential, parallel, sizeof(sequential)) == 0);
    config.steps = 4;
    for (index = (size_t)BH_SCHEDULE_STATIC; index <= (size_t)BH_SCHEDULE_GUIDED;
         ++index) {
        make_reference_state(parallel);
        CHECK(bh_integrate_leapfrog_openmp(parallel, 6U, &config) == BH_STATUS_OK);
        make_reference_state(sequential);
        CHECK(bh_integrate_leapfrog(sequential, 6U, &config) == BH_STATUS_OK);
        CHECK(memcmp(sequential, parallel, sizeof(sequential)) == 0);
    }
    return 0;
}

static int test_energy_and_drift(void)
{
    BHParticle particles[6];
    BHLeapfrogConfig config = bh_leapfrog_default_config();
    BHEnergy initial;
    BHEnergy final;
    const double expected_initial = -53.31693292738857;
    const double expected_final = -53.29953832477682;
    make_reference_state(particles);
    CHECK(bh_calculate_energy(particles, 6U, 0.8, 0.02, &initial) == BH_STATUS_OK);
    CHECK(fabs(initial.total - expected_initial) < 2.0e-13);
    CHECK(fabs(initial.kinetic - 0.006475000000000001) < 2.0e-15);
    CHECK(fabs(initial.potential - (-53.32340792738857)) < 2.0e-13);
    config.dt = 0.002;
    config.theta = 0.5;
    config.G = 0.8;
    config.epsilon = 0.02;
    config.steps = 4;
    CHECK(bh_integrate_leapfrog(particles, 6U, &config) == BH_STATUS_OK);
    CHECK(bh_calculate_energy(particles, 6U, 0.8, 0.02, &final) == BH_STATUS_OK);
    CHECK(fabs(final.total - expected_final) < 2.0e-10);
    CHECK(fabs(final.kinetic - 3.6010284529469736) < 2.0e-10);
    CHECK(fabs(final.potential - (-56.900566777723796)) < 2.0e-10);
    CHECK(fabs(final.total - initial.total) / fabs(initial.total) < 4.0e-4);
    CHECK(close_to(final.total, final.kinetic + final.potential));
    return 0;
}

static int test_coincident_zero_mass_and_validation(void)
{
    BHParticle coincident[3] = {
        {{1.0, 1.0, 1.0}, {0.1, 0.0, 0.0}, 0.0, 3U},
        {{1.0, 1.0, 1.0}, {-0.1, 0.0, 0.0}, 2.0, 1U},
        {{1.0, 1.0, 1.0}, {0.0, 0.1, 0.0}, 1.0, 2U}
    };
    BHLeapfrogConfig config = bh_leapfrog_default_config();
    BHParticle invalid = make_particle(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1U);
    BHEnergy energy;
    size_t index;
    config.dt = 0.001;
    config.theta = 0.5;
    config.steps = 2;
    CHECK(bh_integrate_leapfrog_openmp(coincident, 3U, &config) == BH_STATUS_OK);
    CHECK(bh_calculate_energy(coincident, 3U, config.G, config.epsilon, &energy) ==
          BH_STATUS_OK);
    for (index = 0U; index < 3U; ++index) {
        CHECK(isfinite(coincident[index].position[0]));
        CHECK(isfinite(coincident[index].velocity[1]));
    }
    config.dt = 0.0;
    CHECK(bh_integrate_leapfrog(coincident, 3U, &config) == BH_STATUS_INVALID_ARGUMENT);
    config = bh_leapfrog_default_config();
    config.theta = -0.1;
    CHECK(bh_integrate_leapfrog(coincident, 3U, &config) == BH_STATUS_INVALID_ARGUMENT);
    config = bh_leapfrog_default_config();
    config.epsilon = NAN;
    CHECK(bh_integrate_leapfrog(coincident, 3U, &config) == BH_STATUS_INVALID_ARGUMENT);
    config = bh_leapfrog_default_config();
    config.G = 0.0;
    CHECK(bh_integrate_leapfrog(coincident, 3U, &config) == BH_STATUS_INVALID_ARGUMENT);
    config = bh_leapfrog_default_config();
    config.steps = -1;
    CHECK(bh_integrate_leapfrog(coincident, 3U, &config) == BH_STATUS_INVALID_ARGUMENT);
    config = bh_leapfrog_default_config();
    config.schedule = (BHSchedule)7;
    CHECK(bh_integrate_leapfrog_openmp(coincident, 3U, &config) ==
          BH_STATUS_INVALID_ARGUMENT);
    config = bh_leapfrog_default_config();
    invalid.mass = -1.0;
    CHECK(bh_integrate_leapfrog(&invalid, 1U, &config) == BH_STATUS_INVALID_MASS);
    return 0;
}

static int test_thread_diagnostics_preserve_leapfrog_state(void)
{
    BHParticle plain[6], observed[6];
    BHLeapfrogConfig config = bh_leapfrog_default_config();
    BHForceThreadMetrics metrics[3][2];
    BHForceDiagnostics evaluations[3] = {
        {metrics[0], 2U, 0}, {metrics[1], 2U, 0}, {metrics[2], 2U, 0},
    };
    const int previous_threads = omp_get_max_threads();
    omp_set_num_threads(2);
    config.steps = 2;
    make_reference_state(plain);
    (void)memcpy(observed, plain, sizeof(plain));
    CHECK(bh_integrate_leapfrog_openmp(plain, 6U, &config) == BH_STATUS_OK);
    CHECK(bh_integrate_leapfrog_openmp_diagnostic(observed, 6U, &config,
                                                 evaluations, 2U) == BH_STATUS_INVALID_ARGUMENT);
    CHECK(bh_integrate_leapfrog_openmp_diagnostic(observed, 6U, &config,
                                                 evaluations, 3U) == BH_STATUS_OK);
    CHECK(memcmp(plain, observed, sizeof(plain)) == 0);
    for (size_t evaluation = 0U; evaluation < 3U; ++evaluation) {
        size_t targets = 0U;
        CHECK(evaluations[evaluation].team_size > 0);
        for (int thread = 0; thread < evaluations[evaluation].team_size; ++thread) {
            targets += evaluations[evaluation].threads[thread].targets;
        }
        CHECK(targets == 6U);
    }
    omp_set_num_threads(previous_threads);
    return 0;
}

int main(void)
{
    CHECK(test_python_one_and_multiple_steps() == 0);
    CHECK(test_openmp_equivalence_and_zero_steps() == 0);
    CHECK(test_energy_and_drift() == 0);
    CHECK(test_coincident_zero_mass_and_validation() == 0);
    CHECK(test_thread_diagnostics_preserve_leapfrog_state() == 0);
    (void)puts("All C Leapfrog tests passed.");
    return 0;
}
