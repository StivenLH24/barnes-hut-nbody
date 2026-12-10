
#include <cuda_runtime.h>

#include <iostream>
#include <fstream>
#include <vector>
#include <iomanip>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <algorithm>

#define CUDA_CHECK(call) do {                         \
    cudaError_t err = (call);                         \
    if (err != cudaSuccess) {                         \
        std::cerr << cudaGetErrorString(err)           \
                  << " at line " << __LINE__           \
                  << std::endl;                       \
        std::exit(EXIT_FAILURE);                      \
    }                                                 \
} while (0)

constexpr int STACK_SIZE = 160;


// ========================================
// ESTRUCTURAS DE DATOS
// ========================================

struct Node {

    double com_x;
    double com_y;
    double com_z;

    double mass;
    double size;

    int32_t children[8];

    int32_t begin;
    int32_t end;

    int32_t is_leaf;
    int32_t depth;
};

struct Particle {

    double x, y, z;
    double vx, vy, vz;
    double mass;
};

struct TraversalStats {

    int visited_nodes;
    int direct_interactions;
    int accepted_nodes;
    int max_stack;
    int error;
};

static_assert(sizeof(Node) == 88);
static_assert(sizeof(Particle) == 56);


// ========================================
// CONTRIBUCIÓN GRAVITACIONAL
// ========================================

__device__ inline void accumulate_force(
    double dx,
    double dy,
    double dz,
    double mass,
    double G,
    double eps2,
    double& ax,
    double& ay,
    double& az
) {

    double r2 =
        dx*dx + dy*dy + dz*dz + eps2;

    double inv_r = 1.0 / sqrt(r2);

    double factor =
        G * mass * inv_r * inv_r * inv_r;

    ax += dx * factor;
    ay += dy * factor;
    az += dz * factor;
}


// ========================================
// KERNEL BARNES-HUT
// ========================================

__global__ void barnes_hut_acceleration(
    const Particle* particles,
    const Node* nodes,
    double3* accelerations,
    TraversalStats* stats,
    int n,
    int num_nodes,
    double G,
    double eps2,
    double theta2
) {

    int i = blockIdx.x * blockDim.x
          + threadIdx.x;

    if (i >= n) return;

    const Particle& target = particles[i];

    double ax = 0.0;
    double ay = 0.0;
    double az = 0.0;

    int stack[STACK_SIZE];

    int top = 0;

    // La raíz siempre ocupa el índice cero
    stack[top++] = 0;

    TraversalStats local_stats{};

    local_stats.max_stack = 1;

    while (top > 0) {

        // Extraer nodo
        int node_index = stack[--top];

        if (node_index < 0 ||
            node_index >= num_nodes) {

            local_stats.error = 1;
            break;
        }

        const Node& node = nodes[node_index];

        local_stats.visited_nodes++;

        // --------------------------------
        // CASO 1: NODO HOJA
        // --------------------------------

        if (node.is_leaf) {

            if (node.begin < 0 ||
                node.end > n ||
                node.begin >= node.end) {

                local_stats.error = 2;
                break;
            }

            for (int j = node.begin;
                 j < node.end; j++) {

                // Excluir autointeracción
                if (i == j) continue;

                const Particle& source =
                    particles[j];

                accumulate_force(
                    source.x - target.x,
                    source.y - target.y,
                    source.z - target.z,
                    source.mass,
                    G,
                    eps2,
                    ax, ay, az
                );

                local_stats.direct_interactions++;
            }

            continue;
        }

        // --------------------------------
        // CASO 2: NODO INTERNO
        // --------------------------------

        double dx = node.com_x - target.x;
        double dy = node.com_y - target.y;
        double dz = node.com_z - target.z;

        double distance2 =
            dx*dx + dy*dy + dz*dz;

        bool contains_target =
            node.begin <= i && i < node.end;

        bool accept_node =
            !contains_target &&
            distance2 > 0.0 &&
            node.size * node.size
                < theta2 * distance2;

        if (accept_node) {

            accumulate_force(
                dx, dy, dz,
                node.mass,
                G,
                eps2,
                ax, ay, az
            );

            local_stats.accepted_nodes++;

        } else {

            // ----------------------------
            // CASO 3: ABRIR NODO INTERNO
            // ----------------------------

            // Insertar en orden inverso
            // para visitar octantes 0..7

            for (int k = 7; k >= 0; k--) {

                int child = node.children[k];

                if (child == -1) continue;

                if (top >= STACK_SIZE) {

                    local_stats.error = 3;
                    break;
                }

                stack[top++] = child;

                if (top > local_stats.max_stack) {

                    local_stats.max_stack = top;
                }
            }

            if (local_stats.error != 0) break;
        }
    }

    // Cada hilo escribe exclusivamente
    // en la posición de su partícula

    accelerations[i] =
        make_double3(ax, ay, az);

    stats[i] = local_stats;
}


// ========================================
// LECTURA DE ARCHIVOS BINARIOS
// ========================================

template <typename T>
std::vector<T> read_binary(const char* path) {

    std::ifstream file(
        path,
        std::ios::binary | std::ios::ate
    );

    if (!file) {

        throw std::runtime_error(
            "Cannot open binary file"
        );
    }

    std::streamsize bytes = file.tellg();

    if (bytes <= 0 ||
        bytes % sizeof(T) != 0) {

        throw std::runtime_error(
            "Invalid binary file size"
        );
    }

    file.seekg(0, std::ios::beg);

    std::vector<T> data(
        static_cast<size_t>(bytes) / sizeof(T)
    );

    if (!file.read(
        reinterpret_cast<char*>(data.data()),
        bytes
    )) {

        throw std::runtime_error(
            "Binary read failed"
        );
    }

    return data;
}


// ========================================
// PROGRAMA PRINCIPAL
// ========================================

int main(int argc, char** argv) {

    if (argc != 9) {

        std::cerr
            << "Usage: barnes_hut "
            << "particles.bin nodes.bin "
            << "output.txt stats.txt "
            << "theta epsilon G block_size\n";

        return 1;
    }

    try {

        auto particles =
            read_binary<Particle>(argv[1]);

        auto nodes =
            read_binary<Node>(argv[2]);

        double theta = std::stod(argv[5]);
        double epsilon = std::stod(argv[6]);
        double G = std::stod(argv[7]);

        int threads = std::stoi(argv[8]);

        if (!std::isfinite(theta) ||
            theta < 0.0 ||
            !std::isfinite(epsilon) ||
            epsilon <= 0.0 ||
            !std::isfinite(G) ||
            G <= 0.0 ||
            threads <= 0 ||
            threads > 1024) {

            throw std::runtime_error(
                "Invalid simulation parameters"
            );
        }

        int n =
            static_cast<int>(particles.size());

        int num_nodes =
            static_cast<int>(nodes.size());

        if (nodes[0].begin != 0 ||
            nodes[0].end != n) {

            throw std::runtime_error(
                "Invalid root interval"
            );
        }

        int blocks =
            (n + threads - 1) / threads;

        Particle* d_particles = nullptr;
        Node* d_nodes = nullptr;

        double3* d_acc = nullptr;

        TraversalStats* d_stats = nullptr;

        CUDA_CHECK(cudaMalloc(
            &d_particles,
            n * sizeof(Particle)
        ));

        CUDA_CHECK(cudaMalloc(
            &d_nodes,
            num_nodes * sizeof(Node)
        ));

        CUDA_CHECK(cudaMalloc(
            &d_acc,
            n * sizeof(double3)
        ));

        CUDA_CHECK(cudaMalloc(
            &d_stats,
            n * sizeof(TraversalStats)
        ));

        CUDA_CHECK(cudaMemcpy(
            d_particles,
            particles.data(),
            n * sizeof(Particle),
            cudaMemcpyHostToDevice
        ));

        CUDA_CHECK(cudaMemcpy(
            d_nodes,
            nodes.data(),
            num_nodes * sizeof(Node),
            cudaMemcpyHostToDevice
        ));

        cudaEvent_t start, stop;

        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        // Calentamiento
        barnes_hut_acceleration<<<blocks, threads>>>(
            d_particles,
            d_nodes,
            d_acc,
            d_stats,
            n,
            num_nodes,
            G,
            epsilon * epsilon,
            theta * theta
        );

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        // Medición del recorrido
        CUDA_CHECK(cudaEventRecord(start));

        barnes_hut_acceleration<<<blocks, threads>>>(
            d_particles,
            d_nodes,
            d_acc,
            d_stats,
            n,
            num_nodes,
            G,
            epsilon * epsilon,
            theta * theta
        );

        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float kernel_ms = 0.0f;

        CUDA_CHECK(cudaEventElapsedTime(
            &kernel_ms,
            start,
            stop
        ));

        std::vector<double3> accelerations(n);

        std::vector<TraversalStats> stats(n);

        CUDA_CHECK(cudaMemcpy(
            accelerations.data(),
            d_acc,
            n * sizeof(double3),
            cudaMemcpyDeviceToHost
        ));

        CUDA_CHECK(cudaMemcpy(
            stats.data(),
            d_stats,
            n * sizeof(TraversalStats),
            cudaMemcpyDeviceToHost
        ));

        uint64_t total_visited = 0;
        uint64_t total_direct = 0;
        uint64_t total_accepted = 0;

        int max_stack = 0;
        int errors = 0;

        for (int i = 0; i < n; i++) {

            const auto& s = stats[i];

            total_visited += s.visited_nodes;
            total_direct += s.direct_interactions;
            total_accepted += s.accepted_nodes;

            max_stack = std::max(
                max_stack,
                s.max_stack
            );

            if (s.error != 0 ||
                !std::isfinite(accelerations[i].x) ||
                !std::isfinite(accelerations[i].y) ||
                !std::isfinite(accelerations[i].z)) {

                errors++;
            }
        }

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));

        CUDA_CHECK(cudaFree(d_particles));
        CUDA_CHECK(cudaFree(d_nodes));
        CUDA_CHECK(cudaFree(d_acc));
        CUDA_CHECK(cudaFree(d_stats));

        if (errors > 0) {

            std::cerr
                << "Traversal errors: "
                << errors << "\n";

            return 2;
        }

        // Exportar aceleraciones
        std::ofstream output(argv[3]);

        if (!output) {

            throw std::runtime_error(
                "Cannot open output file"
            );
        }

        output << std::setprecision(17);

        for (const auto& a : accelerations) {

            output << a.x << " "
                   << a.y << " "
                   << a.z << "\n";
        }

        // Exportar estadísticas por partícula
        std::ofstream stats_output(argv[4]);

        if (!stats_output) {

            throw std::runtime_error(
                "Cannot open stats file"
            );
        }

        for (const auto& s : stats) {

            stats_output
                << s.visited_nodes << " "
                << s.direct_interactions << " "
                << s.accepted_nodes << " "
                << s.max_stack << " "
                << s.error << "\n";
        }

        output.close();
        stats_output.close();

        if (!output || !stats_output) {

            throw std::runtime_error(
                "Output write failed"
            );
        }

        std::cout << std::setprecision(10);

        std::cout << "Particles: "
                  << n << "\n";

        std::cout << "Nodes: "
                  << num_nodes << "\n";

        std::cout << "Theta: "
                  << theta << "\n";

        std::cout << "Blocks: "
                  << blocks << "\n";

        std::cout << "Threads per block: "
                  << threads << "\n";

        std::cout << "Kernel time: "
                  << kernel_ms << " ms\n";

        std::cout << "Visited nodes: "
                  << total_visited << "\n";

        std::cout << "Direct interactions: "
                  << total_direct << "\n";

        std::cout << "Accepted aggregates: "
                  << total_accepted << "\n";

        std::cout << "Total force evaluations: "
                  << total_direct + total_accepted
                  << "\n";

        std::cout << "Maximum stack usage: "
                  << max_stack << "\n";

        std::cout << "Traversal errors: "
                  << errors << "\n";

    } catch (const std::exception& e) {

        std::cerr << e.what() << "\n";

        return 1;
    }

    return 0;
}
