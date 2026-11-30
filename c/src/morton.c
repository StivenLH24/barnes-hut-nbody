#include "barnes_hut.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

enum {
    BH_COORDINATE_LIMIT = (1U << BH_MORTON_BITS_PER_AXIS) - 1U
};

typedef struct {
    BHMortonParticle value;
} BHSortEntry;

static int bh_is_finite_particle(const BHParticle *particle)
{
    size_t axis;

    for (axis = 0U; axis < 3U; ++axis) {
        if (!isfinite(particle->position[axis]) ||
            !isfinite(particle->velocity[axis])) {
            return 0;
        }
    }
    return isfinite(particle->mass);
}

static BHStatus bh_validate_bounds(const BHSpatialBounds *bounds)
{
    size_t axis;

    if (bounds == NULL) {
        return BH_STATUS_INVALID_ARGUMENT;
    }
    for (axis = 0U; axis < 3U; ++axis) {
        if (!isfinite(bounds->lower[axis]) || !isfinite(bounds->upper[axis])) {
            return BH_STATUS_NONFINITE_VALUE;
        }
        if (bounds->lower[axis] > bounds->upper[axis]) {
            return BH_STATUS_INVALID_ARGUMENT;
        }
    }
    return BH_STATUS_OK;
}

BHStatus bh_compute_spatial_bounds(
    const BHParticle *particles,
    size_t count,
    BHSpatialBounds *bounds
)
{
    size_t particle_index;
    size_t axis;

    if (bounds == NULL || (count > 0U && particles == NULL)) {
        return BH_STATUS_INVALID_ARGUMENT;
    }
    for (axis = 0U; axis < 3U; ++axis) {
        bounds->lower[axis] = 0.0;
        bounds->upper[axis] = 0.0;
    }
    if (count == 0U) {
        return BH_STATUS_OK;
    }

    for (axis = 0U; axis < 3U; ++axis) {
        if (!isfinite(particles[0].position[axis])) {
            return BH_STATUS_NONFINITE_VALUE;
        }
        bounds->lower[axis] = particles[0].position[axis];
        bounds->upper[axis] = particles[0].position[axis];
    }
    for (particle_index = 1U; particle_index < count; ++particle_index) {
        for (axis = 0U; axis < 3U; ++axis) {
            const double coordinate = particles[particle_index].position[axis];
            if (!isfinite(coordinate)) {
                return BH_STATUS_NONFINITE_VALUE;
            }
            if (coordinate < bounds->lower[axis]) {
                bounds->lower[axis] = coordinate;
            }
            if (coordinate > bounds->upper[axis]) {
                bounds->upper[axis] = coordinate;
            }
        }
    }
    return BH_STATUS_OK;
}

static BHStatus bh_quantize_coordinate(
    double coordinate,
    double lower,
    double upper,
    uint32_t *quantized
)
{
    double span;
    double offset;
    double normalized;
    double scaled;

    if (quantized == NULL) {
        return BH_STATUS_INVALID_ARGUMENT;
    }
    if (!isfinite(coordinate) || !isfinite(lower) || !isfinite(upper)) {
        return BH_STATUS_NONFINITE_VALUE;
    }
    if (lower > upper) {
        return BH_STATUS_INVALID_ARGUMENT;
    }
    if (coordinate < lower || coordinate > upper) {
        return BH_STATUS_OUT_OF_BOUNDS;
    }
    if (lower == upper) {
        *quantized = 0U;
        return BH_STATUS_OK;
    }
    if (coordinate == lower) {
        *quantized = 0U;
        return BH_STATUS_OK;
    }
    if (coordinate == upper) {
        *quantized = (uint32_t)BH_COORDINATE_LIMIT;
        return BH_STATUS_OK;
    }

    span = upper - lower;
    offset = coordinate - lower;
    if (!isfinite(span) || !isfinite(offset)) {
        /* Halving first handles a finite domain whose full span overflows. */
        span = (upper * 0.5) - (lower * 0.5);
        offset = (coordinate * 0.5) - (lower * 0.5);
    }
    if (!isfinite(span) || !isfinite(offset) || span <= 0.0) {
        return BH_STATUS_NONFINITE_VALUE;
    }
    normalized = offset / span;
    if (!isfinite(normalized) || normalized < 0.0 || normalized > 1.0) {
        return BH_STATUS_OUT_OF_BOUNDS;
    }

    scaled = floor(normalized * (double)(UINT32_C(1) << BH_MORTON_BITS_PER_AXIS));
    if (scaled >= (double)(BH_COORDINATE_LIMIT + 1U)) {
        *quantized = (uint32_t)BH_COORDINATE_LIMIT;
    } else {
        *quantized = (uint32_t)scaled;
    }
    return BH_STATUS_OK;
}

BHStatus bh_morton_encode(
    const double position[3],
    const BHSpatialBounds *bounds,
    uint64_t *morton_code
)
{
    uint32_t coordinate[3];
    uint64_t code = UINT64_C(0);
    BHStatus status;
    size_t axis;
    size_t bit;

    if (position == NULL || bounds == NULL || morton_code == NULL) {
        return BH_STATUS_INVALID_ARGUMENT;
    }
    status = bh_validate_bounds(bounds);
    if (status != BH_STATUS_OK) {
        return status;
    }
    for (axis = 0U; axis < 3U; ++axis) {
        status = bh_quantize_coordinate(
            position[axis], bounds->lower[axis], bounds->upper[axis],
            &coordinate[axis]
        );
        if (status != BH_STATUS_OK) {
            return status;
        }
    }

    for (bit = 0U; bit < BH_MORTON_BITS_PER_AXIS; ++bit) {
        for (axis = 0U; axis < 3U; ++axis) {
            const uint64_t bit_value =
                (uint64_t)((coordinate[axis] >> bit) & UINT32_C(1));
            const size_t destination_bit = (3U * bit) + axis;
            code |= bit_value << destination_bit;
        }
    }
    *morton_code = code;
    return BH_STATUS_OK;
}

static int bh_compare_sort_entries(const void *left_pointer, const void *right_pointer)
{
    const BHSortEntry *left = (const BHSortEntry *)left_pointer;
    const BHSortEntry *right = (const BHSortEntry *)right_pointer;

    if (left->value.morton_code < right->value.morton_code) {
        return -1;
    }
    if (left->value.morton_code > right->value.morton_code) {
        return 1;
    }
    if (left->value.particle.original_id < right->value.particle.original_id) {
        return -1;
    }
    if (left->value.particle.original_id > right->value.particle.original_id) {
        return 1;
    }
    if (left->value.original_index < right->value.original_index) {
        return -1;
    }
    if (left->value.original_index > right->value.original_index) {
        return 1;
    }
    return 0;
}

BHStatus bh_morton_sort(
    const BHParticle *input,
    size_t count,
    BHMortonParticle *ordered,
    BHSpatialBounds *bounds_out
)
{
    BHSortEntry *entries;
    BHStatus status;
    size_t index;

    if (bounds_out == NULL || (count > 0U && (input == NULL || ordered == NULL))) {
        return BH_STATUS_INVALID_ARGUMENT;
    }
    if (count > SIZE_MAX / sizeof(*entries) ||
        count > SIZE_MAX / sizeof(*ordered)) {
        return BH_STATUS_SIZE_OVERFLOW;
    }
    status = bh_compute_spatial_bounds(input, count, bounds_out);
    if (status != BH_STATUS_OK) {
        return status;
    }
    for (index = 0U; index < count; ++index) {
        if (!bh_is_finite_particle(&input[index])) {
            return BH_STATUS_NONFINITE_VALUE;
        }
        if (input[index].mass < 0.0) {
            return BH_STATUS_INVALID_MASS;
        }
    }
    if (count == 0U) {
        return BH_STATUS_OK;
    }

    entries = (BHSortEntry *)malloc(count * sizeof(*entries));
    if (entries == NULL) {
        return BH_STATUS_ALLOCATION_FAILURE;
    }
    for (index = 0U; index < count; ++index) {
        entries[index].value.particle = input[index];
        entries[index].value.original_index = index;
        status = bh_morton_encode(
            input[index].position, bounds_out, &entries[index].value.morton_code
        );
        if (status != BH_STATUS_OK) {
            free(entries);
            return status;
        }
    }

    qsort(entries, count, sizeof(*entries), bh_compare_sort_entries);
    for (index = 0U; index < count; ++index) {
        ordered[index] = entries[index].value;
    }
    free(entries);
    return BH_STATUS_OK;
}

const char *bh_status_string(BHStatus status)
{
    switch (status) {
    case BH_STATUS_OK:
        return "ok";
    case BH_STATUS_INVALID_ARGUMENT:
        return "invalid argument";
    case BH_STATUS_NONFINITE_VALUE:
        return "non-finite value";
    case BH_STATUS_INVALID_MASS:
        return "negative mass";
    case BH_STATUS_OUT_OF_BOUNDS:
        return "position outside spatial bounds";
    case BH_STATUS_SIZE_OVERFLOW:
        return "allocation size overflow";
    case BH_STATUS_ALLOCATION_FAILURE:
        return "allocation failure";
    default:
        return "unknown status";
    }
}
