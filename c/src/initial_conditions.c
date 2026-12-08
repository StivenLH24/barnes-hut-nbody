#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#else
#define _GNU_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L

#include "initial_conditions.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <locale.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#if defined(__APPLE__)
#include <xlocale.h>
#endif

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

static int bh_decimal_digit(char character)
{
    return character >= '0' && character <= '9';
}

static int bh_parse_decimal_field(char **cursor, locale_t numeric_locale, double *value)
{
    char *start = *cursor;
    char *read;
    char *write;
    char *end;
    char separator;

    while (isspace((unsigned char)*start) != 0) {
        ++start;
    }
    write = start;
    /* Match Python's ASCII decimal syntax, including digit separators. */
    for (read = start; *read != '\0' && isspace((unsigned char)*read) == 0; ++read) {
        if (*read == '_' && read > start &&
            bh_decimal_digit(read[-1]) && bh_decimal_digit(read[1])) {
            continue;
        }
        if (strchr("0123456789.eE+-", (unsigned char)*read) == NULL) {
            return 0;
        }
        *write++ = *read;
    }
    separator = *write;
    *write = '\0';
    *value = strtod_l(start, &end, numeric_locale);
    if (end == start || *end != '\0' || !isfinite(*value)) {
        return 0;
    }
    *write = separator;
    *cursor = read;
    return 1;
}

BHInputStatus bh_initial_conditions_load_seven_columns(
    const char *path,
    BHParticle **particles,
    size_t *count,
    size_t *error_line
)
{
    FILE *file;
    locale_t numeric_locale;
    char *line = NULL;
    size_t line_capacity = 0U;
    size_t line_number = 0U;
    BHParticle *parsed = NULL;
    size_t length = 0U;
    size_t capacity = 0U;
    const size_t max_capacity = SIZE_MAX / sizeof(*parsed);
    BHInputStatus status = BH_INPUT_OK;

    if (path == NULL || particles == NULL || count == NULL || count == error_line) {
        return BH_INPUT_INVALID_ARGUMENT;
    }
    if (error_line != NULL) {
        *error_line = 0U;
    }
    file = fopen(path, "r");
    if (file == NULL) {
        return BH_INPUT_IO_ERROR;
    }
    numeric_locale = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
    if (numeric_locale == (locale_t)0) {
        (void)fclose(file);
        return BH_INPUT_ALLOCATION_FAILURE;
    }

    for (;;) {
        ssize_t bytes;
        char *cursor;
        BHParticle particle = {0};
        double *fields[] = {
            &particle.position[0], &particle.position[1], &particle.position[2],
            &particle.velocity[0], &particle.velocity[1], &particle.velocity[2],
            &particle.mass
        };
        size_t field;

        errno = 0;
        bytes = getline(&line, &line_capacity, file);
        if (bytes < 0) {
            if (errno == ENOMEM) {
                status = BH_INPUT_ALLOCATION_FAILURE;
            } else if (ferror(file) != 0 || feof(file) == 0) {
                status = BH_INPUT_IO_ERROR;
            } else if (length == 0U) {
                status = BH_INPUT_FORMAT_ERROR;
            }
            break;
        }
        if (ferror(file) != 0) {
            status = BH_INPUT_IO_ERROR;
            break;
        }
        ++line_number;
        cursor = line;
        if (memchr(line, '\0', (size_t)bytes) != NULL) {
            field = 0U;
        } else {
            if (bh_only_space(line)) {
                continue;
            }
            for (field = 0U; field < 7U; ++field) {
                if (!bh_parse_decimal_field(&cursor, numeric_locale, fields[field])) {
                    break;
                }
            }
        }
        if (field != 7U || !bh_only_space(cursor) || particle.mass < 0.0) {
            if (error_line != NULL) {
                *error_line = line_number;
            }
            status = BH_INPUT_FORMAT_ERROR;
            break;
        }
        if (length == capacity) {
            size_t next_capacity;
            BHParticle *grown;
            if (capacity == max_capacity) {
                status = BH_INPUT_ALLOCATION_FAILURE;
                break;
            }
            if (capacity == 0U) {
                next_capacity = max_capacity < 8U ? max_capacity : 8U;
            } else if (capacity > max_capacity / 2U) {
                next_capacity = max_capacity;
            } else {
                next_capacity = capacity * 2U;
            }
            grown = realloc(parsed, next_capacity * sizeof(*parsed));
            if (grown == NULL) {
                status = BH_INPUT_ALLOCATION_FAILURE;
                break;
            }
            parsed = grown;
            capacity = next_capacity;
        }
        particle.original_id = (uint64_t)length;
        parsed[length++] = particle;
    }

    free(line);
    freelocale(numeric_locale);
    if (fclose(file) != 0 && status == BH_INPUT_OK) {
        status = BH_INPUT_IO_ERROR;
    }
    if (status == BH_INPUT_OK) {
        *particles = parsed;
        *count = length;
    } else {
        free(parsed);
    }
    return status;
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
