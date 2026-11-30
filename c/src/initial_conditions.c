#include "initial_conditions.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BH_INPUT_LINE_CAPACITY 512U

static int bh_read_line(FILE *file, char line[BH_INPUT_LINE_CAPACITY])
{
    size_t length;
    if (fgets(line, (int)BH_INPUT_LINE_CAPACITY, file) == NULL) {
        return 0;
    }
    length = strlen(line);
    if (length > 0U && line[length - 1U] != '\n' && !feof(file)) {
        return -1;
    }
    while (length > 0U && (line[length - 1U] == '\n' || line[length - 1U] == '\r')) {
        line[--length] = '\0';
    }
    return 1;
}

static int bh_only_space(const char *text)
{
    while (*text != '\0') {
        if (isspace((unsigned char)*text) == 0) {
            return 0;
        }
        ++text;
    }
    return 1;
}

static int bh_parse_size_line(const char *line, const char *key, size_t *value)
{
    char *end;
    uintmax_t parsed;
    const size_t key_length = strlen(key);
    if (strncmp(line, key, key_length) != 0 || line[key_length] != ' ') {
        return 0;
    }
    errno = 0;
    parsed = strtoumax(line + key_length + 1U, &end, 10);
    if (errno != 0 || end == line + key_length + 1U || !bh_only_space(end) ||
        parsed == 0U || parsed > (uintmax_t)SIZE_MAX) {
        return 0;
    }
    *value = (size_t)parsed;
    return 1;
}

static int bh_parse_seed(const char *line, int64_t *seed)
{
    char *end;
    intmax_t parsed;
    if (strncmp(line, "SEED ", 5U) != 0) {
        return 0;
    }
    errno = 0;
    parsed = strtoimax(line + 5U, &end, 10);
    if (errno != 0 || end == line + 5U || !bh_only_space(end) ||
        parsed < (intmax_t)INT64_MIN || parsed > (intmax_t)INT64_MAX) {
        return 0;
    }
    *seed = (int64_t)parsed;
    return 1;
}

static int bh_parse_bounds(const char *line, BHSpatialBounds *bounds)
{
    int consumed = 0;
    const int fields = sscanf(
        line,
        "BOUNDS %lf %lf %lf %lf %lf %lf %n",
        &bounds->lower[0], &bounds->lower[1], &bounds->lower[2],
        &bounds->upper[0], &bounds->upper[1], &bounds->upper[2], &consumed);
    size_t axis;
    if (fields != 6 || consumed <= 0 || !bh_only_space(line + (size_t)consumed)) {
        return 0;
    }
    for (axis = 0U; axis < 3U; ++axis) {
        if (!isfinite(bounds->lower[axis]) || !isfinite(bounds->upper[axis]) ||
            bounds->lower[axis] > bounds->upper[axis]) {
            return 0;
        }
    }
    return 1;
}

static int bh_parse_particle(const char *line, size_t expected_id, BHParticle *particle)
{
    int consumed = 0;
    uint64_t id;
    const int fields = sscanf(
        line,
        "%" SCNu64 " %lf %lf %lf %lf %lf %lf %lf %n",
        &id,
        &particle->position[0], &particle->position[1], &particle->position[2],
        &particle->velocity[0], &particle->velocity[1], &particle->velocity[2],
        &particle->mass, &consumed);
    size_t axis;
    if (fields != 8 || consumed <= 0 || !bh_only_space(line + (size_t)consumed) ||
        (uintmax_t)id != (uintmax_t)expected_id) {
        return 0;
    }
    particle->original_id = id;
    if (!isfinite(particle->mass) || particle->mass < 0.0) {
        return 0;
    }
    for (axis = 0U; axis < 3U; ++axis) {
        if (!isfinite(particle->position[axis]) || !isfinite(particle->velocity[axis])) {
            return 0;
        }
    }
    return 1;
}

static int bh_position_in_bounds(const BHParticle *particle, const BHSpatialBounds *bounds)
{
    size_t axis;
    for (axis = 0U; axis < 3U; ++axis) {
        if (particle->position[axis] < bounds->lower[axis] ||
            particle->position[axis] > bounds->upper[axis]) {
            return 0;
        }
    }
    return 1;
}

BHInputStatus bh_initial_conditions_load(
    const char *path,
    size_t expected_count,
    BHInitialConditions *conditions
)
{
    FILE *file;
    char line[BH_INPUT_LINE_CAPACITY];
    size_t count = 0U;
    size_t index;
    int line_status;
    BHInitialConditions parsed = {0};
    BHInputStatus status = BH_INPUT_FORMAT_ERROR;
    double expected_mass;

    if (path == NULL || conditions == NULL) {
        return BH_INPUT_INVALID_ARGUMENT;
    }
    file = fopen(path, "r");
    if (file == NULL) {
        return BH_INPUT_IO_ERROR;
    }
#define READ_REQUIRED_LINE() do { \
    line_status = bh_read_line(file, line); \
    if (line_status != 1) { status = line_status == 0 ? BH_INPUT_FORMAT_ERROR : BH_INPUT_FORMAT_ERROR; goto cleanup; } \
} while (0)
    READ_REQUIRED_LINE();
    if (strcmp(line, "BHIC 1") != 0) {
        goto cleanup;
    }
    READ_REQUIRED_LINE();
    if (!bh_parse_size_line(line, "N", &count) ||
        count > SIZE_MAX / sizeof(*parsed.particles) ||
        (expected_count > 0U && count != expected_count)) {
        goto cleanup;
    }
    READ_REQUIRED_LINE();
    if (!bh_parse_seed(line, &parsed.seed)) {
        goto cleanup;
    }
    READ_REQUIRED_LINE();
    if (!bh_parse_bounds(line, &parsed.bounds)) {
        goto cleanup;
    }
    READ_REQUIRED_LINE();
    if (strcmp(line, "DATA") != 0) {
        goto cleanup;
    }
    parsed.particles = (BHParticle *)malloc(count * sizeof(*parsed.particles));
    if (parsed.particles == NULL) {
        status = BH_INPUT_ALLOCATION_FAILURE;
        goto cleanup;
    }
    expected_mass = 1.0 / (double)count;
    for (index = 0U; index < count; ++index) {
        READ_REQUIRED_LINE();
        if (!bh_parse_particle(line, index, &parsed.particles[index]) ||
            parsed.particles[index].mass != expected_mass ||
            parsed.particles[index].velocity[0] != 0.0 ||
            parsed.particles[index].velocity[1] != 0.0 ||
            parsed.particles[index].velocity[2] != 0.0 ||
            !bh_position_in_bounds(&parsed.particles[index], &parsed.bounds)) {
            goto cleanup;
        }
    }
    READ_REQUIRED_LINE();
    if (strcmp(line, "END") != 0) {
        goto cleanup;
    }
    while ((line_status = bh_read_line(file, line)) == 1) {
        if (!bh_only_space(line)) {
            goto cleanup;
        }
    }
    if (line_status < 0 || ferror(file) != 0) {
        status = BH_INPUT_IO_ERROR;
        goto cleanup;
    }
    *conditions = parsed;
    conditions->count = count;
    parsed.particles = NULL;
    status = BH_INPUT_OK;

cleanup:
    free(parsed.particles);
    if (fclose(file) != 0 && status == BH_INPUT_OK) {
        bh_initial_conditions_destroy(conditions);
        status = BH_INPUT_IO_ERROR;
    }
    return status;
#undef READ_REQUIRED_LINE
}

void bh_initial_conditions_destroy(BHInitialConditions *conditions)
{
    if (conditions == NULL) {
        return;
    }
    free(conditions->particles);
    conditions->particles = NULL;
    conditions->count = 0U;
    conditions->seed = 0;
}

const char *bh_input_status_string(BHInputStatus status)
{
    switch (status) {
    case BH_INPUT_OK: return "ok";
    case BH_INPUT_INVALID_ARGUMENT: return "invalid argument";
    case BH_INPUT_IO_ERROR: return "input/output error";
    case BH_INPUT_FORMAT_ERROR: return "invalid initial-condition format";
    case BH_INPUT_ALLOCATION_FAILURE: return "allocation failure";
    default: return "unknown input status";
    }
}
