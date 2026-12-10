#ifndef BARNES_HUT_H
#define BARNES_HUT_H

#include <stddef.h>
#include <stdint.h>

#define BH_MORTON_BITS_PER_AXIS 21U
#define BH_MORTON_CODE_BITS 63U

typedef struct {
    double position[3];
    double velocity[3];
    double mass;
    uint64_t original_id;
} BHParticle;

typedef struct {
    double component[3];
} BHAcceleration;

typedef enum {
    BH_SCHEDULE_STATIC = 0,
    BH_SCHEDULE_DYNAMIC,
    BH_SCHEDULE_GUIDED
} BHSchedule;

typedef struct {
    double dt;
    double theta;
    double G;
    double epsilon;
    int64_t steps;
    BHSchedule schedule;
} BHLeapfrogConfig;

typedef struct {
    double kinetic;
    double potential;
    double total;
} BHEnergy;

typedef struct {
    double lower[3];
    double upper[3];
} BHSpatialBounds;

typedef struct {
    uint64_t morton_code;
    size_t original_index;
    BHParticle particle;
} BHMortonParticle;

typedef struct BHOctreeNode {
    double lower[3];
    double upper[3];
    double center[3];
    double size;
    struct BHOctreeNode *children[8];
    size_t start;
    size_t end;
    size_t depth;
    double mass;
    double center_of_mass[3];
} BHOctreeNode;

typedef struct {
    size_t max_depth;
    size_t max_leaf_size;
    size_t task_threshold;
} BHOctreeConfig;

typedef struct {
    /* Borrowed pointer: ordered particles must outlive the tree. */
    const BHMortonParticle *particles;
    size_t particle_count;
    BHSpatialBounds spatial_bounds;
    BHOctreeConfig config;
    BHOctreeNode *root;
} BHOctree;

typedef enum {
    BH_STATUS_OK = 0,
    BH_STATUS_INVALID_ARGUMENT,
    BH_STATUS_NONFINITE_VALUE,
    BH_STATUS_INVALID_MASS,
    BH_STATUS_OUT_OF_BOUNDS,
    BH_STATUS_SIZE_OVERFLOW,
    BH_STATUS_ALLOCATION_FAILURE
} BHStatus;

/* Calcula límites exactos de las posiciones; para count == 0 usa límites 0. */
BHStatus bh_compute_spatial_bounds(
    const BHParticle *particles,
    size_t count,
    BHSpatialBounds *bounds
);

/* Codifica una posición dentro de bounds con intercalado x,y,z desde el bit 0. */
BHStatus bh_morton_encode(
    const double position[3],
    const BHSpatialBounds *bounds,
    uint64_t *morton_code
);

/*
 * Copia y ordena las partículas por (código Morton, original_id, índice de
 * entrada). La entrada no se modifica. Para count == 0 se permiten punteros
 * de partículas NULL; bounds_out sigue siendo obligatorio. Para count > 0,
 * input y ordered deben ser arreglos distintos y válidos.
 */
BHStatus bh_morton_sort(
    const BHParticle *input,
    size_t count,
    BHMortonParticle *ordered,
    BHSpatialBounds *bounds_out
);

const char *bh_status_string(BHStatus status);

BHOctreeConfig bh_octree_default_config(void);

/* out_tree must point to a zero-initialized or previously destroyed object. */
BHStatus bh_octree_build_sequential(
    const BHMortonParticle *ordered,
    size_t count,
    const BHSpatialBounds *spatial_bounds,
    const BHOctreeConfig *config,
    BHOctree *out_tree
);

/* Same tree and reduction order as the sequential reference; subtrees at or
 * above task_threshold may be built as OpenMP tasks. */
BHStatus bh_octree_build_openmp(
    const BHMortonParticle *ordered,
    size_t count,
    const BHSpatialBounds *spatial_bounds,
    const BHOctreeConfig *config,
    BHOctree *out_tree
);

void bh_octree_destroy(BHOctree *tree);

int bh_octree_node_is_leaf(const BHOctreeNode *node);

/* Gravedad Plummer. Output follows input particle order; velocities are unused. */
BHStatus bh_compute_accelerations_direct(
    const BHParticle *particles,
    size_t count,
    double G,
    double epsilon,
    BHAcceleration *accelerations
);

/* Barns-Hut output follows the Morton-sorted array borrowed by tree. */
BHStatus bh_compute_accelerations_barnes_hut(
    const BHOctree *tree,
    double theta,
    double G,
    double epsilon,
    BHAcceleration *accelerations
);

/* OpenMP over independent targets; schedule selects static, dynamic, or guided. */
BHStatus bh_compute_accelerations_openmp(
    const BHOctree *tree,
    double theta,
    double G,
    double epsilon,
    BHSchedule schedule,
    BHAcceleration *accelerations
);

typedef struct {
    size_t targets;
    double work_seconds;
} BHForceThreadMetrics;

/* Caller provides at least omp_get_max_threads() entries. The first team_size
 * entries contain metrics in thread ID order after a successful evaluation. */
typedef struct {
    BHForceThreadMetrics *threads;
    size_t capacity;
    int team_size;
} BHForceDiagnostics;

BHStatus bh_compute_accelerations_openmp_diagnostic(
    const BHOctree *tree, double theta, double G, double epsilon,
    BHSchedule schedule, BHAcceleration *accelerations, BHForceDiagnostics *diagnostics
);

BHLeapfrogConfig bh_leapfrog_default_config(void);

/* Mutates particles in their original array order; IDs travel with each state. */
BHStatus bh_integrate_leapfrog(
    BHParticle *particles,
    size_t count,
    const BHLeapfrogConfig *config
);

/* OpenMP counterpart; schedule also controls target force evaluation. */
BHStatus bh_integrate_leapfrog_openmp(
    BHParticle *particles,
    size_t count,
    const BHLeapfrogConfig *config
);

/* For nonempty states with steps > 0, provide steps+1 buffers, starting at
 * the initial force evaluation. Zero-step runs perform no evaluations. */
BHStatus bh_integrate_leapfrog_openmp_diagnostic(
    BHParticle *particles, size_t count, const BHLeapfrogConfig *config,
    BHForceDiagnostics *evaluations, size_t evaluation_count
);

/* Called after a complete step. The particle array is borrowed and read-only. */
typedef BHStatus (*BHLeapfrogObserver)(
    int64_t step, const BHParticle *particles, size_t count, void *context
);

/* Invoke observer at multiples of every and at the final step. */
BHStatus bh_integrate_leapfrog_openmp_observed(
    BHParticle *particles, size_t count, const BHLeapfrogConfig *config,
    int64_t every, BHLeapfrogObserver observer, void *context
);

/* Pairwise Plummer potential and kinetic energy; values are returned in units
 * consistent with the input mass, length, velocity, G, and epsilon units. */
BHStatus bh_calculate_energy(
    const BHParticle *particles,
    size_t count,
    double G,
    double epsilon,
    BHEnergy *energy
);

#endif
