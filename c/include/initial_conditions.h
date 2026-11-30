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

void bh_initial_conditions_destroy(BHInitialConditions *conditions);
const char *bh_input_status_string(BHInputStatus status);

#endif
