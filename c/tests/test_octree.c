#include "barnes_hut.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <omp.h>

size_t bh_octree_test_task_count = 0U;

#define CHECK(condition) do { \
    if (!(condition)) { \
        (void)fprintf(stderr, "%s:%d: check failed: %s\n", \
                      __FILE__, __LINE__, #condition); \
        return 1; \
    } \
} while (0)

static BHParticle particle(double x, double y, double z, double mass, uint64_t id)
{
    BHParticle result = {
        .position = {x, y, z},
        .velocity = {0.125 * x, -0.25 * y, 0.5 * z},
        .mass = mass,
        .original_id = id
    };
    return result;
}

static int close_enough(double left, double right)
{
    const double scale = fmax(1.0, fmax(fabs(left), fabs(right)));
    return fabs(left - right) <= 2.0e-13 * scale;
}

static int same_tree(const BHOctreeNode *left, const BHOctreeNode *right)
{
    size_t axis;
    size_t child;
    if (left == NULL || right == NULL) {
        return left == right;
    }
    if (left->start != right->start || left->end != right->end ||
        left->depth != right->depth || left->mass != right->mass ||
        left->size != right->size) {
        return 0;
    }
    for (axis = 0U; axis < 3U; ++axis) {
        if (left->lower[axis] != right->lower[axis] ||
            left->upper[axis] != right->upper[axis] ||
            left->center[axis] != right->center[axis] ||
            left->center_of_mass[axis] != right->center_of_mass[axis]) {
            return 0;
        }
    }
    for (child = 0U; child < 8U; ++child) {
        if (!same_tree(left->children[child], right->children[child])) {
            return 0;
        }
    }
    return 1;
}

static int validate_node(
    const BHOctreeNode *node,
    const BHMortonParticle *ordered,
    size_t count,
    unsigned int *seen
)
{
    size_t index;
    size_t child;
    size_t cursor;
    long double expected_mass = 0.0L;
    long double moment[3] = {0.0L, 0.0L, 0.0L};
    if (node == NULL || node->start >= node->end || node->end > count) {
        return 0;
    }
    for (index = node->start; index < node->end; ++index) {
        const BHParticle *source = &ordered[index].particle;
        expected_mass += (long double)source->mass;
        moment[0] += (long double)source->mass * (long double)source->position[0];
        moment[1] += (long double)source->mass * (long double)source->position[1];
        moment[2] += (long double)source->mass * (long double)source->position[2];
    }
    if (!close_enough(node->mass, (double)expected_mass)) {
        return 0;
    }
    for (index = 0U; index < 3U; ++index) {
        const double expected_com = expected_mass == 0.0L
            ? node->center[index] : (double)(moment[index] / expected_mass);
        if (!close_enough(node->center_of_mass[index], expected_com)) {
            return 0;
        }
    }
    if (bh_octree_node_is_leaf(node) != 0) {
        for (index = node->start; index < node->end; ++index) {
            ++seen[index];
        }
        return 1;
    }
    cursor = node->start;
    for (child = 0U; child < 8U; ++child) {
        const BHOctreeNode *child_node = node->children[child];
        if (child_node != NULL) {
            if (child_node->start != cursor || child_node->depth != node->depth + 1U ||
                !validate_node(child_node, ordered, count, seen)) {
                return 0;
            }
            cursor = child_node->end;
        }
    }
    return cursor == node->end;
}

static int build_pair(
    const BHParticle *particles,
    size_t count,
    BHOctreeConfig config,
    BHOctree *sequential,
    BHOctree *parallel,
    BHMortonParticle **ordered_out
)
{
    BHMortonParticle *ordered = NULL;
    BHSpatialBounds bounds;
    BHStatus status;
    if (count > 0U) {
        ordered = (BHMortonParticle *)malloc(count * sizeof(*ordered));
        if (ordered == NULL) {
            return 0;
        }
    }
    status = bh_morton_sort(particles, count, ordered, &bounds);
    if (status != BH_STATUS_OK ||
        bh_octree_build_sequential(ordered, count, &bounds, &config, sequential) !=
            BH_STATUS_OK ||
        bh_octree_build_openmp(ordered, count, &bounds, &config, parallel) !=
            BH_STATUS_OK) {
        free(ordered);
        return 0;
    }
    *ordered_out = ordered;
    return 1;
}

static int test_empty_and_single(void)
{
    BHSpatialBounds bounds = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    const BHParticle one = particle(3.0, -2.0, 8.0, 4.0, UINT64_C(77));
    BHMortonParticle ordered;
    BHOctree empty_tree = {0};
    BHOctree single_tree = {0};
    BHOctreeConfig config = bh_octree_default_config();
    CHECK(bh_octree_build_sequential(NULL, 0U, &bounds, &config, &empty_tree) ==
          BH_STATUS_OK);
    CHECK(empty_tree.root == NULL && empty_tree.particle_count == 0U);
    CHECK(bh_morton_sort(&one, 1U, &ordered, &bounds) == BH_STATUS_OK);
    CHECK(bh_octree_build_sequential(&ordered, 1U, &bounds, &config, &single_tree) ==
          BH_STATUS_OK);
    CHECK(single_tree.root != NULL && single_tree.root->start == 0U &&
          single_tree.root->end == 1U && single_tree.root->mass == 4.0);
    CHECK(single_tree.root->center_of_mass[0] == 3.0);
    bh_octree_destroy(&empty_tree);
    bh_octree_destroy(&single_tree);
    return 0;
}

static int test_tree_case(const BHParticle *particles, size_t count, size_t leaf_size)
{
    BHOctree sequential = {0};
    BHOctree parallel = {0};
    BHOctreeConfig config = bh_octree_default_config();
    BHMortonParticle *ordered = NULL;
    unsigned int *seen = NULL;
    size_t index;
    config.max_leaf_size = leaf_size;
    config.task_threshold = 1U;
    CHECK(build_pair(particles, count, config, &sequential, &parallel, &ordered));
    CHECK(same_tree(sequential.root, parallel.root));
    CHECK(sequential.particle_count == count && parallel.particle_count == count);
    if (count > 0U) {
        seen = (unsigned int *)calloc(count, sizeof(*seen));
        CHECK(seen != NULL);
        CHECK(validate_node(sequential.root, ordered, count, seen));
        for (index = 0U; index < count; ++index) {
            CHECK(seen[index] == 1U);
        }
        free(seen);
    } else {
        CHECK(sequential.root == NULL && parallel.root == NULL);
    }
    bh_octree_destroy(&sequential);
    bh_octree_destroy(&parallel);
    free(ordered);
    return 0;
}

static int test_uniform_concentrated_and_zero_mass(void)
{
    BHParticle uniform[216];
    BHParticle concentrated[96];
    BHParticle zero_mass[12];
    size_t index;
    for (index = 0U; index < 216U; ++index) {
        const size_t x = index % 6U;
        const size_t y = (index / 6U) % 6U;
        const size_t z = index / 36U;
        uniform[index] = particle((double)x / 5.0, (double)y / 5.0,
                                  (double)z / 5.0,
                                  0.5 + (double)(index % 7U),
                                  (uint64_t)(1000U + index));
    }
    for (index = 0U; index < 96U; ++index) {
        const double delta = (double)(index % 13U) * 1.0e-10;
        concentrated[index] = particle(0.25 + delta, -0.5 + delta,
                                       0.75 - delta, 1.0, (uint64_t)index);
    }
    for (index = 0U; index < 12U; ++index) {
        zero_mass[index] = particle(2.0, -3.0, 4.0, 0.0, (uint64_t)(50U + index));
    }
    CHECK(test_tree_case(uniform, 216U, 1U) == 0);
    CHECK(test_tree_case(concentrated, 96U, 1U) == 0);
    CHECK(test_tree_case(zero_mass, 12U, 1U) == 0);
    return 0;
}

static int test_coincident_and_repeated_codes(void)
{
    BHParticle coincident[20];
    BHParticle quantization_collision[12];
    BHMortonParticle ordered[12];
    BHSpatialBounds bounds;
    BHOctree tree = {0};
    BHOctreeConfig config = bh_octree_default_config();
    size_t index;
    for (index = 0U; index < 20U; ++index) {
        coincident[index] = particle(1.0, 1.0, 1.0, 1.0, (uint64_t)(20U - index));
    }
    CHECK(test_tree_case(coincident, 20U, 1U) == 0);
    for (index = 0U; index < 11U; ++index) {
        const double offset = (double)index * 1.0e-9;
        quantization_collision[index] = particle(offset, offset, offset, 1.0,
                                                 (uint64_t)index);
    }
    quantization_collision[11] = particle(1.0, 1.0, 1.0, 1.0, UINT64_C(11));
    CHECK(bh_morton_sort(quantization_collision, 12U, ordered, &bounds) ==
          BH_STATUS_OK);
    CHECK(ordered[0].morton_code == ordered[10].morton_code);
    CHECK(ordered[0].particle.position[0] != ordered[10].particle.position[0]);
    CHECK(bh_octree_build_sequential(ordered, 12U, &bounds, &config, &tree) ==
          BH_STATUS_OK);
    CHECK(tree.root->children[0] != NULL);
    CHECK(bh_octree_node_is_leaf(tree.root->children[0]) != 0);
    CHECK(tree.root->children[0]->end - tree.root->children[0]->start == 11U);
    bh_octree_destroy(&tree);
    return 0;
}

static int count_nodes(const BHOctreeNode *node)
{
    size_t child;
    int count = 1;
    for (child = 0U; child < 8U; ++child) {
        if (node->children[child] != NULL) {
            count += count_nodes(node->children[child]);
        }
    }
    return count;
}

static int test_sequential_suppresses_openmp_tasks(void)
{
    BHParticle particles[216];
    BHMortonParticle ordered[216];
    BHSpatialBounds bounds;
    BHOctreeConfig config = bh_octree_default_config();
    BHOctree sequential = {0};
    BHOctree parallel = {0};
    BHStatus sequential_status = BH_STATUS_INVALID_ARGUMENT;
    size_t index;

    for (index = 0U; index < 216U; ++index) {
        const size_t x = index % 6U;
        const size_t y = (index / 6U) % 6U;
        const size_t z = index / 36U;
        particles[index].position[0] = (double)x / 5.0;
        particles[index].position[1] = (double)y / 5.0;
        particles[index].position[2] = (double)z / 5.0;
        particles[index].velocity[0] = 0.0;
        particles[index].velocity[1] = 0.0;
        particles[index].velocity[2] = 0.0;
        particles[index].mass = 1.0;
        particles[index].original_id = (uint64_t)index;
    }
    config.task_threshold = 1U;
    CHECK(bh_morton_sort(particles, 216U, ordered, &bounds) == BH_STATUS_OK);

    bh_octree_test_task_count = 0U;
#pragma omp parallel default(none) shared(sequential_status, ordered, bounds, config, sequential)
    {
#pragma omp single
        sequential_status = bh_octree_build_sequential(
            ordered, 216U, &bounds, &config, &sequential);
    }
    CHECK(sequential_status == BH_STATUS_OK);
    CHECK(bh_octree_test_task_count == 0U);

    bh_octree_test_task_count = 0U;
    CHECK(bh_octree_build_openmp(ordered, 216U, &bounds, &config, &parallel) ==
          BH_STATUS_OK);
    CHECK(bh_octree_test_task_count > 0U);
    CHECK(same_tree(sequential.root, parallel.root));
    CHECK(count_nodes(sequential.root) == count_nodes(parallel.root));
    bh_octree_destroy(&sequential);
    bh_octree_destroy(&parallel);
    return 0;
}

static int test_validation(void)
{
    const BHParticle values[2] = {
        {.position = {0.0, 0.0, 0.0}, .velocity = {0.0, 0.0, 0.0},
         .mass = 1.0, .original_id = 1U},
        {.position = {1.0, 1.0, 1.0}, .velocity = {0.0, 0.0, 0.0},
         .mass = 1.0, .original_id = 2U}
    };
    BHMortonParticle ordered[2];
    BHSpatialBounds bounds;
    BHOctree tree = {0};
    BHOctreeConfig config = bh_octree_default_config();
    CHECK(bh_morton_sort(values, 2U, ordered, &bounds) == BH_STATUS_OK);
    ordered[0].morton_code ^= UINT64_C(1);
    CHECK(bh_octree_build_sequential(ordered, 2U, &bounds, &config, &tree) ==
          BH_STATUS_INVALID_ARGUMENT);
    ordered[0].morton_code ^= UINT64_C(1);
    ordered[0].particle.mass = -1.0;
    CHECK(bh_octree_build_sequential(ordered, 2U, &bounds, &config, &tree) ==
          BH_STATUS_INVALID_MASS);
    return 0;
}

int main(void)
{
    CHECK(test_empty_and_single() == 0);
    CHECK(test_uniform_concentrated_and_zero_mass() == 0);
    CHECK(test_coincident_and_repeated_codes() == 0);
    CHECK(test_sequential_suppresses_openmp_tasks() == 0);
    CHECK(test_validation() == 0);
    (void)puts("All C octree tests passed.");
    return 0;
}
