#define _POSIX_C_SOURCE 200809L

#include "initial_conditions.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        (void)fprintf(stderr, "%s:%d: check failed: %s\n", \
                      __FILE__, __LINE__, #condition); \
        return 1; \
    } \
} while (0)

static int write_temp_file(char path[], const char *contents)
{
    const int descriptor = mkstemp(path);
    FILE *file;
    if (descriptor < 0) {
        return 0;
    }
    file = fdopen(descriptor, "w");
    if (file == NULL) {
        (void)close(descriptor);
        (void)unlink(path);
        return 0;
    }
    if (fputs(contents, file) == EOF || fclose(file) != 0) {
        (void)unlink(path);
        return 0;
    }
    return 1;
}

static int test_valid_load_and_state_preservation(void)
{
    char path[] = "/tmp/bh_initial_conditions_XXXXXX";
    const char contents[] =
        "BHIC 1\n"
        "N 2\n"
        "SEED 1729\n"
        "BOUNDS 0 0 0 1 1 1\n"
        "DATA\n"
        "0 0.125 0.25 0.5 0 0 0 0.5\n"
        "1 0.875 0.75 0.25 0 0 0 0.5\n"
        "END\n";
    BHInitialConditions state = {0};
    CHECK(write_temp_file(path, contents));
    CHECK(bh_initial_conditions_load(path, 2U, &state) == BH_INPUT_OK);
    CHECK(state.count == 2U && state.seed == 1729);
    CHECK(state.bounds.lower[0] == 0.0 && state.bounds.upper[2] == 1.0);
    CHECK(state.particles[0].original_id == 0U && state.particles[1].original_id == 1U);
    CHECK(state.particles[0].position[0] == 0.125);
    CHECK(state.particles[1].position[1] == 0.75);
    CHECK(state.particles[0].velocity[0] == 0.0);
    CHECK(state.particles[1].mass == 0.5);
    bh_initial_conditions_destroy(&state);
    CHECK(state.particles == NULL && state.count == 0U);
    CHECK(unlink(path) == 0);
    return 0;
}

static int test_rejects_truncated_and_invalid_files(void)
{
    const char *invalid_contents[] = {
        "BHIC 1\nN 2\nSEED 1729\nBOUNDS 0 0 0 1 1 1\nDATA\n"
        "0 0.1 0.2 0.3 0 0 0 0.5\n",
        "BHIC 2\nN 1\nSEED 4\nBOUNDS 0 0 0 1 1 1\nDATA\n"
        "0 0.1 0.2 0.3 0 0 0 1\nEND\n",
        "BHIC 1\nN 1\nSEED 4\nBOUNDS 0 0 0 1 1 1\nDATA\n"
        "1 0.1 0.2 0.3 0 0 0 1\nEND\n",
        "BHIC 1\nN 1\nSEED 4\nBOUNDS 0 0 0 1 1 1\nDATA\n"
        "0 nan 0.2 0.3 0 0 0 1\nEND\n",
        "BHIC 1\nN 1\nSEED 4\nBOUNDS 0 0 0 1 1 1\nDATA\n"
        "0 0.1 0.2 0.3 0 0 0 0.5\nEND\n",
        "BHIC 1\nN 1\nSEED 4\nBOUNDS 0 0 0 1 1 1\nDATA\n"
        "0 0.1 0.2 0.3 0 0 0 1\nEND\nTRAILING\n"
    };
    size_t index;
    for (index = 0U; index < sizeof(invalid_contents) / sizeof(invalid_contents[0]);
         ++index) {
        char path[] = "/tmp/bh_initial_conditions_bad_XXXXXX";
        BHInitialConditions state = {0};
        CHECK(write_temp_file(path, invalid_contents[index]));
        CHECK(bh_initial_conditions_load(path, 0U, &state) == BH_INPUT_FORMAT_ERROR);
        CHECK(state.particles == NULL);
        CHECK(unlink(path) == 0);
    }
    return 0;
}

int main(void)
{
    CHECK(test_valid_load_and_state_preservation() == 0);
    CHECK(test_rejects_truncated_and_invalid_files() == 0);
    (void)puts("All C initial-condition tests passed.");
    return 0;
}
