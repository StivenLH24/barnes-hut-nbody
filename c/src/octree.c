#include "barnes_hut.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    const BHMortonParticle *particles;
    BHOctreeConfig config;
} BHBuildContext;

static void bh_destroy_node(BHOctreeNode *node);

static int bh_bounds_valid(const BHSpatialBounds *bounds)
{
    size_t axis;
    for (axis = 0U; axis < 3U; ++axis) {
        if (!isfinite(bounds->lower[axis]) || !isfinite(bounds->upper[axis]) ||
            bounds->lower[axis] > bounds->upper[axis]) {
            return 0;
        }
    }
    return 1;
}

static BHStatus bh_validate_input(
    const BHMortonParticle *ordered,
    size_t count,
    const BHSpatialBounds *bounds,
    const BHOctreeConfig *config
)
{
    size_t index;
    if ((count > 0U && ordered == NULL) || bounds == NULL || config == NULL) {
        return BH_STATUS_INVALID_ARGUMENT;
    }
    if (!bh_bounds_valid(bounds) || config->max_depth > BH_MORTON_BITS_PER_AXIS ||
        config->max_leaf_size == 0U || config->task_threshold == 0U) {
        return BH_STATUS_INVALID_ARGUMENT;
    }
    for (index = 0U; index < count; ++index) {
        const BHMortonParticle *entry = &ordered[index];
        uint64_t encoded;
        size_t axis;
        BHStatus status;
        if (!isfinite(entry->particle.mass)) {
            return BH_STATUS_NONFINITE_VALUE;
        }
        if (entry->particle.mass < 0.0) {
            return BH_STATUS_INVALID_MASS;
        }
        for (axis = 0U; axis < 3U; ++axis) {
            if (!isfinite(entry->particle.position[axis]) ||
                !isfinite(entry->particle.velocity[axis])) {
                return BH_STATUS_NONFINITE_VALUE;
            }
        }
        status = bh_morton_encode(entry->particle.position, bounds, &encoded);
        if (status != BH_STATUS_OK) {
            return status;
        }
        if (encoded != entry->morton_code) {
            return BH_STATUS_INVALID_ARGUMENT;
        }
        if (index > 0U) {
            const BHMortonParticle *previous = &ordered[index - 1U];
            if (previous->morton_code > entry->morton_code ||
                (previous->morton_code == entry->morton_code &&
                 (previous->particle.original_id > entry->particle.original_id ||
                  (previous->particle.original_id == entry->particle.original_id &&
                   previous->original_index > entry->original_index)))) {
                return BH_STATUS_INVALID_ARGUMENT;
            }
        }
    }
    return BH_STATUS_OK;
}

static double bh_midpoint(double lower, double upper)
{
    return lower * 0.5 + upper * 0.5;
}

static BHStatus bh_set_geometry(BHOctreeNode *node, const BHSpatialBounds *bounds)
{
    long double max_span = 0.0L;
    size_t axis;
    for (axis = 0U; axis < 3U; ++axis) {
        const long double span =
            (long double)bounds->upper[axis] - (long double)bounds->lower[axis];
        node->lower[axis] = bounds->lower[axis];
        node->upper[axis] = bounds->upper[axis];
        node->center[axis] = bh_midpoint(bounds->lower[axis], bounds->upper[axis]);
        if (span > max_span) {
            max_span = span;
        }
    }
    if (max_span > (long double)DBL_MAX) {
        return BH_STATUS_NONFINITE_VALUE;
    }
    node->size = (double)max_span;
    if (node->size == 0.0) {
        node->size = 1.0;
    }
    return BH_STATUS_OK;
}

static int bh_node_is_terminal(
    const BHBuildContext *context,
    size_t start,
    size_t end,
    size_t depth
)
{
    return end - start <= context->config.max_leaf_size ||
           depth >= context->config.max_depth ||
           depth >= BH_MORTON_BITS_PER_AXIS ||
           context->particles[start].morton_code ==
               context->particles[end - 1U].morton_code;
}

static BHStatus bh_aggregate_leaf(const BHBuildContext *context, BHOctreeNode *node)
{
    long double mass = 0.0L;
    long double moment[3] = {0.0L, 0.0L, 0.0L};
    size_t index;
    size_t axis;
    for (index = node->start; index < node->end; ++index) {
        const BHParticle *particle = &context->particles[index].particle;
        mass += (long double)particle->mass;
        for (axis = 0U; axis < 3U; ++axis) {
            moment[axis] += (long double)particle->mass *
                            (long double)particle->position[axis];
        }
    }
    if (!isfinite(mass) || mass > (long double)DBL_MAX) {
        return BH_STATUS_NONFINITE_VALUE;
    }
    node->mass = (double)mass;
    for (axis = 0U; axis < 3U; ++axis) {
        if (mass == 0.0L) {
            node->center_of_mass[axis] = node->center[axis];
        } else {
            const long double coordinate = moment[axis] / mass;
            if (!isfinite(coordinate) || fabsl(coordinate) > (long double)DBL_MAX) {
                return BH_STATUS_NONFINITE_VALUE;
            }
            node->center_of_mass[axis] = (double)coordinate;
        }
    }
    return BH_STATUS_OK;
}

static BHStatus bh_aggregate_internal(BHOctreeNode *node)
{
    long double mass = 0.0L;
    long double moment[3] = {0.0L, 0.0L, 0.0L};
    size_t child_index;
    size_t axis;
    for (child_index = 0U; child_index < 8U; ++child_index) {
        const BHOctreeNode *child = node->children[child_index];
        if (child != NULL) {
            mass += (long double)child->mass;
            for (axis = 0U; axis < 3U; ++axis) {
                moment[axis] += (long double)child->mass *
                                (long double)child->center_of_mass[axis];
            }
        }
    }
    if (!isfinite(mass) || mass > (long double)DBL_MAX) {
        return BH_STATUS_NONFINITE_VALUE;
    }
    node->mass = (double)mass;
    for (axis = 0U; axis < 3U; ++axis) {
        if (mass == 0.0L) {
            node->center_of_mass[axis] = node->center[axis];
        } else {
            const long double coordinate = moment[axis] / mass;
            if (!isfinite(coordinate) || fabsl(coordinate) > (long double)DBL_MAX) {
                return BH_STATUS_NONFINITE_VALUE;
            }
            node->center_of_mass[axis] = (double)coordinate;
        }
    }
    return BH_STATUS_OK;
}

static void bh_child_bounds(
    const BHSpatialBounds *parent,
    unsigned int octant,
    BHSpatialBounds *child
)
{
    size_t axis;
    for (axis = 0U; axis < 3U; ++axis) {
        const double midpoint = bh_midpoint(parent->lower[axis], parent->upper[axis]);
        if (((octant >> axis) & 1U) == 0U) {
            child->lower[axis] = parent->lower[axis];
            child->upper[axis] = midpoint;
        } else {
            child->lower[axis] = midpoint;
            child->upper[axis] = parent->upper[axis];
        }
    }
}

static BHStatus bh_build_node(
    const BHBuildContext *context,
    size_t start,
    size_t end,
    size_t depth,
    const BHSpatialBounds *bounds,
    BHOctreeNode **node_out,
    int allow_tasks
)
{
    BHOctreeNode *node;
    BHStatus status;
    unsigned int octant;
    size_t cursor;
#ifdef _OPENMP
    BHStatus child_status[8];
    size_t child_start[8];
    size_t child_end[8];
    BHSpatialBounds child_geometry[8];
#endif

    *node_out = NULL;
    node = (BHOctreeNode *)calloc(1U, sizeof(*node));
    if (node == NULL) {
        return BH_STATUS_ALLOCATION_FAILURE;
    }
    node->start = start;
    node->end = end;
    node->depth = depth;
    status = bh_set_geometry(node, bounds);
    if (status != BH_STATUS_OK) {
        free(node);
        return status;
    }
    if (bh_node_is_terminal(context, start, end, depth)) {
        status = bh_aggregate_leaf(context, node);
        if (status != BH_STATUS_OK) {
            free(node);
            return status;
        }
        *node_out = node;
        return BH_STATUS_OK;
    }

    cursor = start;
#ifdef _OPENMP
    for (octant = 0U; octant < 8U; ++octant) {
        child_status[octant] = BH_STATUS_OK;
        child_start[octant] = cursor;
        child_end[octant] = cursor;
    }
#pragma omp taskgroup
#endif
    {
        for (octant = 0U; octant < 8U; ++octant) {
            size_t end_of_child = cursor;
            const unsigned int shift = 60U - (3U * (unsigned int)depth);
            BHSpatialBounds geometry;
            BHOctreeNode *child = NULL;

            while (end_of_child < end &&
                   (unsigned int)((context->particles[end_of_child].morton_code >>
                                   shift) & UINT64_C(7)) == octant) {
                ++end_of_child;
            }
            if (end_of_child == cursor) {
                continue;
            }
            bh_child_bounds(bounds, octant, &geometry);
#ifdef _OPENMP
            child_start[octant] = cursor;
            child_end[octant] = end_of_child;
            child_geometry[octant] = geometry;
            if (allow_tasks != 0 &&
                end_of_child - cursor >= context->config.task_threshold) {
#ifdef BH_OCTREE_TEST_HOOKS
                extern size_t bh_octree_test_task_count;
#pragma omp atomic update
                bh_octree_test_task_count++;
#endif
#pragma omp task default(none) firstprivate(octant) \
    shared(context, node, child_status, child_start, child_end, child_geometry, depth)
                {
                    child_status[octant] = bh_build_node(
                        context, child_start[octant], child_end[octant], depth + 1U,
                        &child_geometry[octant], &node->children[octant], 1);
                }
            } else
#endif
            {
                status = bh_build_node(context, cursor, end_of_child, depth + 1U,
                                       &geometry, &child, allow_tasks);
                node->children[octant] = child;
#ifdef _OPENMP
                child_status[octant] = status;
#else
                if (status != BH_STATUS_OK) {
                    bh_destroy_node(node);
                    return status;
                }
#endif
            }
            cursor = end_of_child;
        }
    }
#ifdef _OPENMP
    for (octant = 0U; octant < 8U; ++octant) {
        if (child_status[octant] != BH_STATUS_OK) {
            bh_destroy_node(node);
            return child_status[octant];
        }
    }
#endif
    if (cursor != end) {
        bh_destroy_node(node);
        return BH_STATUS_INVALID_ARGUMENT;
    }
    status = bh_aggregate_internal(node);
    if (status != BH_STATUS_OK) {
        bh_destroy_node(node);
        return status;
    }
    *node_out = node;
    return BH_STATUS_OK;
}

BHOctreeConfig bh_octree_default_config(void)
{
    const BHOctreeConfig config = {
        .max_depth = BH_MORTON_BITS_PER_AXIS,
        .max_leaf_size = 1U,
        .task_threshold = 512U
    };
    return config;
}

static BHStatus bh_build(
    const BHMortonParticle *ordered,
    size_t count,
    const BHSpatialBounds *spatial_bounds,
    const BHOctreeConfig *config,
    BHOctree *out_tree,
    int parallel
)
{
    const BHOctreeConfig effective_config =
        config == NULL ? bh_octree_default_config() : *config;
    BHBuildContext context;
    BHStatus status;
    if (out_tree == NULL || spatial_bounds == NULL) {
        return BH_STATUS_INVALID_ARGUMENT;
    }
    status = bh_validate_input(ordered, count, spatial_bounds, &effective_config);
    if (status != BH_STATUS_OK) {
        return status;
    }
    out_tree->particles = ordered;
    out_tree->particle_count = count;
    out_tree->spatial_bounds = *spatial_bounds;
    out_tree->config = effective_config;
    out_tree->root = NULL;
    if (count == 0U) {
        return BH_STATUS_OK;
    }
    context.particles = ordered;
    context.config = effective_config;
#ifdef _OPENMP
    if (parallel != 0 && count >= effective_config.task_threshold) {
#pragma omp parallel default(none) shared(context, out_tree, status, spatial_bounds, count)
        {
#pragma omp single
            status = bh_build_node(&context, 0U, count, 0U, spatial_bounds,
                                   &out_tree->root, 1);
        }
    } else
#else
    (void)parallel;
#endif
    {
        status = bh_build_node(&context, 0U, count, 0U, spatial_bounds,
                               &out_tree->root, 0);
    }
    if (status != BH_STATUS_OK) {
        bh_octree_destroy(out_tree);
    }
    return status;
}

BHStatus bh_octree_build_sequential(
    const BHMortonParticle *ordered,
    size_t count,
    const BHSpatialBounds *spatial_bounds,
    const BHOctreeConfig *config,
    BHOctree *out_tree
)
{
    return bh_build(ordered, count, spatial_bounds, config, out_tree, 0);
}

BHStatus bh_octree_build_openmp(
    const BHMortonParticle *ordered,
    size_t count,
    const BHSpatialBounds *spatial_bounds,
    const BHOctreeConfig *config,
    BHOctree *out_tree
)
{
    return bh_build(ordered, count, spatial_bounds, config, out_tree, 1);
}

static void bh_destroy_node(BHOctreeNode *node)
{
    size_t child;
    if (node == NULL) {
        return;
    }
    for (child = 0U; child < 8U; ++child) {
        bh_destroy_node(node->children[child]);
    }
    free(node);
}

void bh_octree_destroy(BHOctree *tree)
{
    if (tree == NULL) {
        return;
    }
    bh_destroy_node(tree->root);
    tree->root = NULL;
    tree->particles = NULL;
    tree->particle_count = 0U;
}

int bh_octree_node_is_leaf(const BHOctreeNode *node)
{
    size_t child;
    if (node == NULL) {
        return 0;
    }
    for (child = 0U; child < 8U; ++child) {
        if (node->children[child] != NULL) {
            return 0;
        }
    }
    return 1;
}
