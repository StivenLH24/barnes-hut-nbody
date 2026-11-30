#include "barnes_hut.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        (void)fprintf(stderr, "%s:%d: check failed: %s\n", \
                      __FILE__, __LINE__, #condition); \
        return 1; \
    } \
} while (0)

static BHParticle make_particle(
    double x, double y, double z,
    double vx, double vy, double vz,
    double mass, uint64_t id
)
{
    BHParticle particle = {
        .position = {x, y, z},
        .velocity = {vx, vy, vz},
        .mass = mass,
        .original_id = id
    };
    return particle;
}

static int same_particle(const BHParticle *left, const BHParticle *right)
{
    size_t axis;

    if (left->mass != right->mass || left->original_id != right->original_id) {
        return 0;
    }
    for (axis = 0U; axis < 3U; ++axis) {
        if (left->position[axis] != right->position[axis] ||
            left->velocity[axis] != right->velocity[axis]) {
            return 0;
        }
    }
    return 1;
}

static int test_known_codes_and_domain_boundaries(void)
{
    const BHSpatialBounds bounds = {
        .lower = {0.0, 0.0, 0.0},
        .upper = {1.0, 1.0, 1.0}
    };
    const double x_middle[3] = {0.5, 0.0, 0.0};
    const double y_middle[3] = {0.0, 0.5, 0.0};
    const double z_middle[3] = {0.0, 0.0, 0.5};
    const double lower[3] = {0.0, 0.0, 0.0};
    const double upper[3] = {1.0, 1.0, 1.0};
    uint64_t code = UINT64_C(0);

    CHECK(bh_morton_encode(x_middle, &bounds, &code) == BH_STATUS_OK);
    CHECK(code == (UINT64_C(1) << 60U));
    CHECK(bh_morton_encode(y_middle, &bounds, &code) == BH_STATUS_OK);
    CHECK(code == (UINT64_C(1) << 61U));
    CHECK(bh_morton_encode(z_middle, &bounds, &code) == BH_STATUS_OK);
    CHECK(code == (UINT64_C(1) << 62U));
    CHECK(bh_morton_encode(lower, &bounds, &code) == BH_STATUS_OK);
    CHECK(code == UINT64_C(0));
    CHECK(bh_morton_encode(upper, &bounds, &code) == BH_STATUS_OK);
    CHECK(code == UINT64_C(0x7fffffffffffffff));
    return 0;
}

static int test_deterministic_lexicographic_sort_and_conservation(void)
{
    BHParticle input[6] = {
        make_particle(1.0, 1.0, 1.0, 0.1, 0.2, 0.3, 2.0, UINT64_C(91)),
        make_particle(0.0, 0.0, 0.0, -0.1, -0.2, -0.3, 1.0, UINT64_C(700)),
        make_particle(0.0, 0.0, 0.0, 0.4, 0.5, 0.6, 0.0, UINT64_C(23)),
        make_particle(0.0, 0.0, 0.0, 0.7, 0.8, 0.9, 3.0, UINT64_C(23)),
        make_particle(0.5, 0.5, 0.5, 1.1, 1.2, 1.3, 4.0, UINT64_C(305)),
        make_particle(0.5, 0.5, 0.5, 1.4, 1.5, 1.6, 5.0, UINT64_C(111))
    };
    BHParticle original[6];
    BHMortonParticle ordered[6];
    BHMortonParticle repeated[6];
    BHSpatialBounds bounds;
    BHSpatialBounds repeated_bounds;
    size_t index;

    (void)memcpy(original, input, sizeof(input));
    CHECK(bh_morton_sort(input, 6U, ordered, &bounds) == BH_STATUS_OK);
    CHECK(bh_morton_sort(input, 6U, repeated, &repeated_bounds) == BH_STATUS_OK);
    CHECK(memcmp(input, original, sizeof(input)) == 0);
    for (index = 0U; index < 6U; ++index) {
        CHECK(ordered[index].morton_code == repeated[index].morton_code);
        CHECK(ordered[index].original_index == repeated[index].original_index);
        CHECK(same_particle(&ordered[index].particle, &repeated[index].particle));
        CHECK(ordered[index].original_index < 6U);
        CHECK(same_particle(&ordered[index].particle,
                            &original[ordered[index].original_index]));
        if (index > 0U) {
            const BHMortonParticle *previous = &ordered[index - 1U];
            const BHMortonParticle *current = &ordered[index];
            CHECK(previous->morton_code < current->morton_code ||
                  (previous->morton_code == current->morton_code &&
                   (previous->particle.original_id < current->particle.original_id ||
                    (previous->particle.original_id == current->particle.original_id &&
                     previous->original_index < current->original_index))));
        }
    }
    CHECK(ordered[0].particle.original_id == UINT64_C(23));
    CHECK(ordered[1].particle.original_id == UINT64_C(23));
    CHECK(ordered[0].original_index == 2U);
    CHECK(ordered[1].original_index == 3U);
    return 0;
}

static int test_coincident_and_quantization_collisions(void)
{
    BHParticle coincident[3] = {
        make_particle(4.0, -2.0, 8.0, 0.0, 0.0, 0.0, 1.0, UINT64_C(50)),
        make_particle(4.0, -2.0, 8.0, 1.0, 2.0, 3.0, 2.0, UINT64_C(10)),
        make_particle(4.0, -2.0, 8.0, -1.0, -2.0, -3.0, 3.0, UINT64_C(30))
    };
    BHMortonParticle ordered[3];
    BHSpatialBounds bounds;

    CHECK(bh_morton_sort(coincident, 3U, ordered, &bounds) == BH_STATUS_OK);
    CHECK(bounds.lower[0] == 4.0 && bounds.upper[0] == 4.0);
    CHECK(bounds.lower[1] == -2.0 && bounds.upper[1] == -2.0);
    CHECK(bounds.lower[2] == 8.0 && bounds.upper[2] == 8.0);
    CHECK(ordered[0].morton_code == 0U);
    CHECK(ordered[0].morton_code == ordered[1].morton_code);
    CHECK(ordered[1].morton_code == ordered[2].morton_code);
    CHECK(ordered[0].particle.original_id == UINT64_C(10));
    CHECK(ordered[1].particle.original_id == UINT64_C(30));
    CHECK(ordered[2].particle.original_id == UINT64_C(50));
    return 0;
}

static int test_degenerate_axes_and_out_of_bounds(void)
{
    const BHSpatialBounds bounds = {
        .lower = {5.0, -1.0, -2.0},
        .upper = {5.0, 1.0, -2.0}
    };
    const double center[3] = {5.0, 0.0, -2.0};
    const double outside[3] = {nextafter(5.0, INFINITY), 0.0, -2.0};
    uint64_t code = UINT64_MAX;

    CHECK(bh_morton_encode(center, &bounds, &code) == BH_STATUS_OK);
    CHECK(code == (UINT64_C(1) << 61U));
    CHECK(bh_morton_encode(outside, &bounds, &code) == BH_STATUS_OUT_OF_BOUNDS);
    return 0;
}

static int test_empty_and_single_particle(void)
{
    const BHParticle single =
        make_particle(-3.0, 2.0, 7.0, 0.25, -0.5, 1.0, 1.25, UINT64_C(9999));
    BHMortonParticle ordered;
    BHSpatialBounds bounds;

    CHECK(bh_morton_sort(NULL, 0U, NULL, &bounds) == BH_STATUS_OK);
    CHECK(bounds.lower[0] == 0.0 && bounds.upper[2] == 0.0);
    CHECK(bh_morton_sort(&single, 1U, &ordered, &bounds) == BH_STATUS_OK);
    CHECK(ordered.morton_code == 0U);
    CHECK(ordered.original_index == 0U);
    CHECK(same_particle(&ordered.particle, &single));
    return 0;
}

static int test_invalid_data_and_extreme_span(void)
{
    BHParticle invalid = make_particle(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1U);
    BHMortonParticle ordered;
    BHSpatialBounds bounds;
    const BHSpatialBounds wide_bounds = {
        .lower = {-1.7976931348623157e308, 0.0, 0.0},
        .upper = {1.7976931348623157e308, 0.0, 0.0}
    };
    const double wide_middle[3] = {0.0, 0.0, 0.0};
    uint64_t code = UINT64_C(99);

    invalid.position[0] = NAN;
    CHECK(bh_morton_sort(&invalid, 1U, &ordered, &bounds) ==
          BH_STATUS_NONFINITE_VALUE);
    invalid = make_particle(0.0, 0.0, 0.0, 0.0, INFINITY, 0.0, 1.0, 1U);
    CHECK(bh_morton_sort(&invalid, 1U, &ordered, &bounds) ==
          BH_STATUS_NONFINITE_VALUE);
    invalid = make_particle(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1U);
    CHECK(bh_morton_sort(&invalid, 1U, &ordered, &bounds) == BH_STATUS_INVALID_MASS);
    CHECK(bh_morton_sort(NULL, 1U, &ordered, &bounds) == BH_STATUS_INVALID_ARGUMENT);
    CHECK(bh_morton_encode(wide_middle, &wide_bounds, &code) == BH_STATUS_OK);
    CHECK(code == (UINT64_C(1) << 60U));
    return 0;
}

int main(void)
{
    CHECK(test_known_codes_and_domain_boundaries() == 0);
    CHECK(test_deterministic_lexicographic_sort_and_conservation() == 0);
    CHECK(test_coincident_and_quantization_collisions() == 0);
    CHECK(test_degenerate_axes_and_out_of_bounds() == 0);
    CHECK(test_empty_and_single_particle() == 0);
    CHECK(test_invalid_data_and_extreme_span() == 0);
    (void)puts("All C Morton tests passed.");
    return 0;
}
