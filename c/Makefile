CC = gcc-16
CPPFLAGS = -Iinclude
CFLAGS = -std=c11 -O3 -Wall -Wextra -Wpedantic -Werror -Wconversion -Wshadow -Wstrict-prototypes -fopenmp -fno-fast-math
LDLIBS = -lm

MORTON_TEST_BINARY = ../build/test_morton
OCTREE_TEST_BINARY = ../build/test_octree
ACCELERATION_TEST_BINARY = ../build/test_accelerations
LEAPFROG_TEST_BINARY = ../build/test_leapfrog
INPUT_TEST_BINARY = ../build/test_initial_conditions
CROSS_VALIDATION_BINARY = ../build/bh_cross_validation
BENCHMARK_BINARY = ../build/bh_benchmark
MORTON_SOURCES = src/morton.c
OCTREE_SOURCES = src/morton.c src/octree.c
ACCELERATION_SOURCES = src/morton.c src/octree.c src/accelerations.c
LEAPFROG_SOURCES = src/morton.c src/octree.c src/accelerations.c src/leapfrog.c
BENCHMARK_SOURCES = src/morton.c src/octree.c src/accelerations.c src/leapfrog.c src/initial_conditions.c src/benchmark.c
INPUT_SOURCES = src/initial_conditions.c
PYTHON ?= python3

.PHONY: all test test-python clean

all: test


$(MORTON_TEST_BINARY): $(MORTON_SOURCES) tests/test_morton.c include/barnes_hut.h
	mkdir -p ../build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(MORTON_SOURCES) tests/test_morton.c $(LDLIBS) -o $(MORTON_TEST_BINARY)

$(OCTREE_TEST_BINARY): $(OCTREE_SOURCES) tests/test_octree.c include/barnes_hut.h
	mkdir -p ../build
	$(CC) $(CPPFLAGS) -DBH_OCTREE_TEST_HOOKS $(CFLAGS) $(OCTREE_SOURCES) tests/test_octree.c $(LDLIBS) -o $(OCTREE_TEST_BINARY)

$(ACCELERATION_TEST_BINARY): $(ACCELERATION_SOURCES) tests/test_accelerations.c include/barnes_hut.h
	mkdir -p ../build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(ACCELERATION_SOURCES) tests/test_accelerations.c $(LDLIBS) -o $(ACCELERATION_TEST_BINARY)

$(LEAPFROG_TEST_BINARY): $(LEAPFROG_SOURCES) tests/test_leapfrog.c include/barnes_hut.h
	mkdir -p ../build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LEAPFROG_SOURCES) tests/test_leapfrog.c $(LDLIBS) -o $(LEAPFROG_TEST_BINARY)

$(INPUT_TEST_BINARY): $(INPUT_SOURCES) tests/test_initial_conditions.c include/initial_conditions.h include/barnes_hut.h
	mkdir -p ../build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(INPUT_SOURCES) tests/test_initial_conditions.c $(LDLIBS) -o $(INPUT_TEST_BINARY)

$(CROSS_VALIDATION_BINARY): $(LEAPFROG_SOURCES) $(INPUT_SOURCES) tests/cross_validation.c include/initial_conditions.h include/barnes_hut.h
	mkdir -p ../build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LEAPFROG_SOURCES) $(INPUT_SOURCES) tests/cross_validation.c $(LDLIBS) -o $(CROSS_VALIDATION_BINARY)

$(BENCHMARK_BINARY): $(BENCHMARK_SOURCES) include/initial_conditions.h include/barnes_hut.h
	mkdir -p ../build
	$(CC) $(CPPFLAGS) $(CFLAGS) -DBH_BENCHMARK_BUILD_FLAGS='"$(CFLAGS)"' $(BENCHMARK_SOURCES) $(LDLIBS) -o $(BENCHMARK_BINARY)

test: $(MORTON_TEST_BINARY) $(OCTREE_TEST_BINARY) $(ACCELERATION_TEST_BINARY) $(LEAPFROG_TEST_BINARY) $(INPUT_TEST_BINARY) $(BENCHMARK_BINARY)
	$(MORTON_TEST_BINARY)
	$(OCTREE_TEST_BINARY)
	$(ACCELERATION_TEST_BINARY)
	$(LEAPFROG_TEST_BINARY)
	$(INPUT_TEST_BINARY)
	cd .. && $(PYTHON) -m unittest tests.test_c_benchmark_runner -v

test-python: $(BENCHMARK_BINARY)
	cd .. && $(PYTHON) -m unittest tests.test_c_benchmark_runner -v

clean:
	rm -f $(MORTON_TEST_BINARY) $(OCTREE_TEST_BINARY) $(ACCELERATION_TEST_BINARY) $(LEAPFROG_TEST_BINARY) $(INPUT_TEST_BINARY) $(BENCHMARK_BINARY) $(CROSS_VALIDATION_BINARY)
