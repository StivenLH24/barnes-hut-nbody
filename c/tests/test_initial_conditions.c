#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif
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

static int test_seven_columns_single_particle(void)
{
    char path[] = "/tmp/bh_initial_conditions_XXXXXX";
    BHParticle *particles = NULL;
    size_t count = 0U;
    size_t line = 99U;
    BHInputStatus status;

    CHECK(write_temp_file(path, "\r\n \t\r\n-2\t3 4 5e-1 -6 7E+1 0"));
    status = bh_initial_conditions_load_seven_columns(path, &particles, &count, &line);
    CHECK(unlink(path) == 0);
    CHECK(status == BH_INPUT_OK && count == 1U && line == 0U);
    CHECK(particles[0].original_id == 0U && particles[0].mass == 0.0);
    CHECK(particles[0].position[0] == -2.0 && particles[0].position[1] == 3.0 &&
          particles[0].position[2] == 4.0);
    CHECK(particles[0].velocity[0] == 0.5 && particles[0].velocity[1] == -6.0 &&
          particles[0].velocity[2] == 70.0);
    free(particles);
    return 0;
}

static int test_seven_columns_grows_and_preserves_order(void)
{
    char path[] = "/tmp/bh_initial_conditions_XXXXXX";
    /* The first row exceeds the BHIC line buffer, and nine rows exceed the
     * seven-column reader's initial particle capacity. */
    char contents[1024];
    BHParticle *particles = NULL;
    size_t count = 0U;
    size_t index;
    BHInputStatus status;
    const int written = snprintf(
        contents, sizeof(contents), "%600s%s", "",
        "9 0 0 0 0 0 8\n8 0 0 0 0 0 7\n7 0 0 0 0 0 6\n"
        "6 0 0 0 0 0 5\n5 0 0 0 0 0 4\n4 0 0 0 0 0 3\n"
        "3 0 0 0 0 0 2\n2 0 0 0 0 0 1\n1 0 0 0 0 0 0");
    CHECK(written > 0 && (size_t)written < sizeof(contents));
    CHECK(write_temp_file(path, contents));
    status = bh_initial_conditions_load_seven_columns(path, &particles, &count, NULL);
    CHECK(unlink(path) == 0);
    CHECK(status == BH_INPUT_OK && count == 9U);
    for (index = 0U; index < count; ++index) {
        CHECK(particles[index].original_id == (uint64_t)index);
        CHECK(particles[index].position[0] == (double)(9U - index));
        CHECK(particles[index].mass == (double)(8U - index));
    }
    free(particles);
    return 0;
}

static int test_seven_columns_rejects_invalid_rows(void)
{
    const char *rows[] = {
        "0 0 0 0 0 1", "0 0 0 0 0 0 1 2", "text 0 0 0 0 0 1",
        "0 0 0 0 0 0 1junk", "0 0 0 0 0 0+1",
        "nan 0 0 0 0 0 1", "0 inf 0 0 0 0 1", "0 0 -inf 0 0 0 1",
        "0 0 0 1e999 0 0 1", "0 0 0 0 0 0 -1", "0x1p0 0 0 0 0 0 1",
        "0 0 0 0 0 0 1 # comment", "0,0,0,0,0,0,1", "x y z vx vy vz mass"
    };
    size_t index;
    for (index = 0U; index < sizeof(rows) / sizeof(rows[0]); ++index) {
        char path[] = "/tmp/bh_initial_conditions_XXXXXX";
        char contents[128];
        BHParticle *particles = NULL;
        size_t count = 99U;
        size_t line = 0U;
        BHInputStatus status;
        const int written = snprintf(contents, sizeof(contents), "0 0 0 0 0 0 1\n\t\n%s\n", rows[index]);
        CHECK(written > 0 && (size_t)written < sizeof(contents));
        CHECK(write_temp_file(path, contents));
        status = bh_initial_conditions_load_seven_columns(path, &particles, &count, &line);
        CHECK(unlink(path) == 0);
        CHECK(status == BH_INPUT_FORMAT_ERROR && line == 3U);
        CHECK(particles == NULL && count == 99U);
    }
    return 0;
}

static int test_seven_columns_rejects_empty_and_reports_io_failure(void)
{
    const char *empty_files[] = {"", "\n \t\r\n"};
    size_t index;
    for (index = 0U; index < sizeof(empty_files) / sizeof(empty_files[0]); ++index) {
        char path[] = "/tmp/bh_initial_conditions_XXXXXX";
        BHParticle *particles = NULL;
        size_t count = 0U;
        size_t line = 99U;
        BHInputStatus status;
        CHECK(write_temp_file(path, empty_files[index]));
        status = bh_initial_conditions_load_seven_columns(path, &particles, &count, &line);
        CHECK(unlink(path) == 0);
        CHECK(status == BH_INPUT_FORMAT_ERROR && line == 0U);
        CHECK(particles == NULL && count == 0U);
        CHECK(bh_initial_conditions_load_seven_columns(path, &particles, &count, &line)
              == BH_INPUT_IO_ERROR);
        CHECK(particles == NULL && count == 0U && line == 0U);
    }
    {
        char directory[] = "/tmp/bh_initial_conditions_dir_XXXXXX";
        BHParticle *particles = NULL;
        size_t count = 0U;
        BHInputStatus status;
        CHECK(mkdtemp(directory) != NULL);
        status = bh_initial_conditions_load_seven_columns(directory, &particles, &count, NULL);
        CHECK(rmdir(directory) == 0);
        CHECK(status == BH_INPUT_IO_ERROR && particles == NULL && count == 0U);
    }
    return 0;
}

static int print_seven_column_particles(const char *path)
{
    BHParticle *particles = NULL;
    size_t count = 0U;
    size_t index;
    CHECK(bh_initial_conditions_load_seven_columns(path, &particles, &count, NULL)
          == BH_INPUT_OK);
    for (index = 0U; index < count; ++index) {
        const BHParticle *particle = &particles[index];
        (void)printf("%.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
                     particle->position[0], particle->position[1], particle->position[2],
                     particle->velocity[0], particle->velocity[1], particle->velocity[2],
                     particle->mass);
    }
    free(particles);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc == 2) {
        return print_seven_column_particles(argv[1]);
    }
    CHECK(argc == 1);
    CHECK(test_valid_load_and_state_preservation() == 0);
    CHECK(test_rejects_truncated_and_invalid_files() == 0);
    CHECK(test_seven_columns_single_particle() == 0);
    CHECK(test_seven_columns_grows_and_preserves_order() == 0);
    CHECK(test_seven_columns_rejects_invalid_rows() == 0);
    CHECK(test_seven_columns_rejects_empty_and_reports_io_failure() == 0);
    (void)puts("All C initial-condition tests passed.");
    return 0;
}
