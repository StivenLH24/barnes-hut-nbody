#ifndef BH_INITIAL_CONDITIONS_H
#define BH_INITIAL_CONDITIONS_H

#include "barnes_hut.h"

typedef enum {
    BH_INPUT_OK = 0,
    BH_INPUT_INVALID_ARGUMENT,
    BH_INPUT_IO_ERROR,
    BH_INPUT_FORMAT_ERROR,
    BH_INPUT_ALLOCATION_FAILURE
} BHInputStatus;

typedef struct {
    BHParticle *particles;
    size_t count;
    int64_t seed;
    BHSpatialBounds bounds;
} BHInitialConditions;

/*
 * expected_count == 0 accepts any positive file count. Initialize conditions
 * to {0} before the first load; destroy successful loads before reusing it.
 */
BHInputStatus bh_initial_conditions_load(
    const char *path,
    size_t expected_count,
    BHInitialConditions *conditions
);

/*
 * Read unheadered ASCII rows x y z vx vy vz mass from path, with LF or
 * CRLF line endings and an optional final newline. Blank lines are ignored.
 * Fields are whitespace-separated finite decimal doubles (including scientific
 * notation), with nonnegative mass and at least one particle.
 *
 * On BH_INPUT_OK, particles and count receive the array and its length.
 * IDs are zero-based in file order. The caller owns the array and frees it
 * with free(). Both output pointers are required and their values are
 * unchanged on failure. Do not use an output slot owning a live allocation.
 * An optional, distinct error_line output receives the one-based physical
 * line for a malformed row, or zero otherwise for valid arguments.
 */
BHInputStatus bh_initial_conditions_load_seven_columns(
    const char *path,
    BHParticle **particles,
    size_t *count,
    size_t *error_line
);

void bh_initial_conditions_destroy(BHInitialConditions *conditions);
const char *bh_input_status_string(BHInputStatus status);

#endif
