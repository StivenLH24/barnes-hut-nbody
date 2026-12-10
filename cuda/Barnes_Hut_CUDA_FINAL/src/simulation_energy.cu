
// Reutilizar el kernel Barnes-Hut validado.
// Renombramos temporalmente el main anterior.

#define main barnes_hut_standalone_main
#include "barnes_hut.cu"
#undef main

#include "production_kernel.cuh"
#include "energy_diagnostics.hpp"


#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/sequence.h>
#include <thrust/tuple.h>
#include <thrust/iterator/zip_iterator.h>

#include <chrono>
#include <sstream>
#include <limits>

using Clock = std::chrono::steady_clock;

constexpr int MORTON_BITS = 21;

constexpr uint32_t MORTON_MAX =
    (1u << MORTON_BITS) - 1;


// ========================================
// TEMPORIZACIÓN
// ========================================

double elapsed_ms(Clock::time_point start) {

    return std::chrono::duration<double, std::milli>(
        Clock::now() - start
    ).count();
}

struct Timings {

    double bounds = 0;
    double sorting = 0;
    double tree_build = 0;
    double traversal = 0;
    double integration = 0;
    double transfers = 0;
    double diagnostics = 0;
};

struct GpuTimer {

    cudaEvent_t start, stop;

    GpuTimer() {

        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
    }

    template <typename Function>
    double measure(Function operation) {

        CUDA_CHECK(cudaEventRecord(start));

        operation();

        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float ms = 0;

        CUDA_CHECK(cudaEventElapsedTime(
            &ms, start, stop
        ));

        return ms;
    }

    ~GpuTimer() {

        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }
};


// ========================================
// LECTURA DE PARTÍCULAS
// ========================================

std::vector<Particle> load_particles(
    const char* path
) {

    std::ifstream input(path);

    if (!input) {

        throw std::runtime_error(
            "Cannot open input file"
        );
    }

    std::vector<Particle> particles;

    std::string line;

    while (std::getline(input, line)) {

        if (line.find_first_not_of(
            " \t\r\n"
        ) == std::string::npos) continue;

        std::istringstream row(line);

        Particle p{};

        if (!(row >> p.x >> p.y >> p.z
                  >> p.vx >> p.vy >> p.vz
                  >> p.mass)) {

            throw std::runtime_error(
                "Invalid particle record"
            );
        }

        std::string extra;

        if (row >> extra) {

            throw std::runtime_error(
                "Expected exactly seven columns"
            );
        }

        if (!std::isfinite(p.x) ||
            !std::isfinite(p.y) ||
            !std::isfinite(p.z) ||
            !std::isfinite(p.vx) ||
            !std::isfinite(p.vy) ||
            !std::isfinite(p.vz) ||
            !std::isfinite(p.mass) ||
            p.mass <= 0.0) {

            throw std::runtime_error(
                "Invalid particle values"
            );
        }

        particles.push_back(p);
    }

    if (particles.empty()) {

        throw std::runtime_error(
            "Empty particle distribution"
        );
    }

    if (particles.size() >
        static_cast<size_t>(
            std::numeric_limits<int>::max()
        )) {

        throw std::runtime_error(
            "Too many particles"
        );
    }

    return particles;
}


// ========================================
// LÍMITES DEL CUBO RAÍZ
// ========================================

struct Bounds {

    double3 origin;
    double side;
};

Bounds compute_bounds(
    const std::vector<Particle>& particles
) {

    double3 lower = make_double3(
        particles[0].x,
        particles[0].y,
        particles[0].z
    );

    double3 upper = lower;

    for (const auto& p : particles) {

        lower.x = std::min(lower.x, p.x);
        lower.y = std::min(lower.y, p.y);
        lower.z = std::min(lower.z, p.z);

        upper.x = std::max(upper.x, p.x);
        upper.y = std::max(upper.y, p.y);
        upper.z = std::max(upper.z, p.z);
    }

    double side = std::max({
        upper.x - lower.x,
        upper.y - lower.y,
        upper.z - lower.z,
        1e-12
    });

    side *= 1.0 + 1e-9;

    return {
        make_double3(
            (lower.x + upper.x)*0.5 - side*0.5,
            (lower.y + upper.y)*0.5 - side*0.5,
            (lower.z + upper.z)*0.5 - side*0.5
        ),
        side
    };
}


// ========================================
// MORTON EN GPU
// ========================================

__device__ uint32_t quantize_position(
    double value,
    double origin,
    double side
) {

    double u = (value - origin) / side;

    u = fmin(1.0, fmax(0.0, u));

    return static_cast<uint32_t>(
        u * MORTON_MAX
    );
}

__device__ uint64_t encode_morton(
    uint32_t x,
    uint32_t y,
    uint32_t z
) {

    uint64_t key = 0;

    for (int bit = 0; bit < MORTON_BITS; bit++) {

        key |= uint64_t((x >> bit) & 1u)
               << (3 * bit);

        key |= uint64_t((y >> bit) & 1u)
               << (3 * bit + 1);

        key |= uint64_t((z >> bit) & 1u)
               << (3 * bit + 2);
    }

    return key;
}

__global__ void generate_keys(
    const Particle* particles,
    uint64_t* keys,
    int n,
    Bounds bounds
) {

    int i = blockIdx.x * blockDim.x
          + threadIdx.x;

    if (i >= n) return;

    const Particle& p = particles[i];

    keys[i] = encode_morton(
        quantize_position(
            p.x, bounds.origin.x, bounds.side
        ),
        quantize_position(
            p.y, bounds.origin.y, bounds.side
        ),
        quantize_position(
            p.z, bounds.origin.z, bounds.side
        )
    );
}


// ========================================
// CONSTRUCTOR DEL OCTREE EN C++
// ========================================

int build_node(
    std::vector<Node>& nodes,
    const std::vector<Particle>& particles,
    const std::vector<uint64_t>& keys,
    int begin,
    int end,
    int depth,
    double root_size
) {

    int index = static_cast<int>(nodes.size());

    Node node{};

    for (int k = 0; k < 8; k++) {

        node.children[k] = -1;
    }

    node.begin = begin;
    node.end = end;
    node.depth = depth;

    node.size =
        root_size
        * double(1u << (MORTON_BITS - depth))
        / double(MORTON_MAX);

    nodes.push_back(node);

    int count = end - begin;

    double mass = 0.0;
    double wx = 0.0;
    double wy = 0.0;
    double wz = 0.0;

    // Nodo hoja
    if (count == 1 || depth >= MORTON_BITS) {

        node.is_leaf = 1;

        for (int i = begin; i < end; i++) {

            const auto& p = particles[i];

            mass += p.mass;

            wx += p.mass * p.x;
            wy += p.mass * p.y;
            wz += p.mass * p.z;
        }

    } else {

        // Nodo interno
        node.is_leaf = 0;

        int shift =
            3 * (MORTON_BITS - depth - 1);

        int cursor = begin;

        while (cursor < end) {

            int octant =
                int((keys[cursor] >> shift) & 7u);

            int child_begin = cursor++;

            while (cursor < end &&
                   int((keys[cursor] >> shift) & 7u)
                   == octant) {

                cursor++;
            }

            int child = build_node(
                nodes,
                particles,
                keys,
                child_begin,
                cursor,
                depth + 1,
                root_size
            );

            node.children[octant] = child;

            const Node& c = nodes[child];

            mass += c.mass;

            wx += c.mass * c.com_x;
            wy += c.mass * c.com_y;
            wz += c.mass * c.com_z;
        }
    }

    node.mass = mass;

    node.com_x = wx / mass;
    node.com_y = wy / mass;
    node.com_z = wz / mass;

    nodes[index] = node;

    return index;
}


// ========================================
// INTEGRACIÓN LEAPFROG
// ========================================

__global__ void kick_drift(
    Particle* particles,
    const double3* accelerations,
    int n,
    double dt
) {

    int i = blockIdx.x * blockDim.x
          + threadIdx.x;

    if (i >= n) return;

    Particle& p = particles[i];

    double3 a = accelerations[i];

    // Primer kick
    p.vx += 0.5 * dt * a.x;
    p.vy += 0.5 * dt * a.y;
    p.vz += 0.5 * dt * a.z;

    // Drift
    p.x += dt * p.vx;
    p.y += dt * p.vy;
    p.z += dt * p.vz;
}

__global__ void final_kick(
    Particle* particles,
    const double3* accelerations,
    int n,
    double dt
) {

    int i = blockIdx.x * blockDim.x
          + threadIdx.x;

    if (i >= n) return;

    Particle& p = particles[i];

    double3 a = accelerations[i];

    p.vx += 0.5 * dt * a.x;
    p.vy += 0.5 * dt * a.y;
    p.vz += 0.5 * dt * a.z;
}


// ========================================
// SIMULACIÓN COMPLETA
// ========================================

int main(int argc, char** argv) {

    if (argc != 9) {

        std::cerr
            << "Usage: simulation "
            << "input.txt output.txt "
            << "steps dt theta epsilon G block_size\n";

        return 1;
    }

    try {

        auto h_particles = load_particles(argv[1]);

        int steps = std::stoi(argv[3]);

        double dt = std::stod(argv[4]);
        double theta = std::stod(argv[5]);
        double epsilon = std::stod(argv[6]);
        double G = std::stod(argv[7]);

        int threads = std::stoi(argv[8]);

        if (steps < 0 ||
            !std::isfinite(dt) || dt <= 0 ||
            !std::isfinite(theta) || theta < 0 ||
            !std::isfinite(epsilon) || epsilon <= 0 ||
            !std::isfinite(G) || G <= 0 ||
            threads <= 0 || threads > 1024) {

            throw std::runtime_error(
                "Invalid simulation parameters"
            );
        }

        int n = static_cast<int>(h_particles.size());

        int blocks = (n + threads - 1) / threads;

        Timings times;

        GpuTimer timer;

        auto total_start = Clock::now();

        // Buffers reutilizables

        thrust::device_vector<Particle> d_particles(n);

        thrust::device_vector<uint64_t> d_keys(n);

        thrust::device_vector<int> d_ids(n);

        thrust::device_vector<Node> d_nodes;

        thrust::device_vector<double3> d_acc(n);

        thrust::device_vector<int> d_stats(n);

        std::vector<uint64_t> h_keys(n);

        std::vector<Node> h_nodes;

        std::vector<int> h_ids(n);

        std::vector<int> h_stats(n);

        h_nodes.reserve(2ull * n);

        d_nodes.reserve(2ull * n);

        auto ptr_particles =
            thrust::raw_pointer_cast(d_particles.data());

        auto ptr_keys =
            thrust::raw_pointer_cast(d_keys.data());

        auto ptr_acc =
            thrust::raw_pointer_cast(d_acc.data());

        auto ptr_stats =
            thrust::raw_pointer_cast(d_stats.data());

        // Transferencia inicial CPU -> GPU

        auto start = Clock::now();

        CUDA_CHECK(cudaMemcpy(
            ptr_particles,
            h_particles.data(),
            n * sizeof(Particle),
            cudaMemcpyHostToDevice
        ));

        thrust::sequence(d_ids.begin(), d_ids.end());

        CUDA_CHECK(cudaDeviceSynchronize());

        times.transfers += elapsed_ms(start);

        int force_calls = 0;
        int maximum_depth = 0;
        int maximum_nodes = 0;
        int maximum_stack = -1;

        uint64_t total_evaluations = 0;

        // ====================================
        // RECALCULAR ACELERACIONES
        // ====================================

        auto calculate_accelerations = [&]() {

            // 1. Recuperar posiciones actuales

            auto phase = Clock::now();

            CUDA_CHECK(cudaMemcpy(
                h_particles.data(),
                ptr_particles,
                n * sizeof(Particle),
                cudaMemcpyDeviceToHost
            ));

            times.transfers += elapsed_ms(phase);

            // 2. Límites espaciales

            phase = Clock::now();

            for (const auto& p : h_particles) {

                if (!std::isfinite(p.x) ||
                    !std::isfinite(p.y) ||
                    !std::isfinite(p.z) ||
                    !std::isfinite(p.vx) ||
                    !std::isfinite(p.vy) ||
                    !std::isfinite(p.vz)) {

                    throw std::runtime_error(
                        "Non-finite particle state"
                    );
                }
            }

            Bounds bounds = compute_bounds(h_particles);

            times.bounds += elapsed_ms(phase);

            // 3. Generar claves y ordenar partículas

            times.sorting += timer.measure([&]() {

                generate_keys<<<blocks, threads>>>(
                    ptr_particles,
                    ptr_keys,
                    n,
                    bounds
                );

                CUDA_CHECK(cudaGetLastError());

                auto zipped =
                    thrust::make_zip_iterator(
                        thrust::make_tuple(
                            d_particles.begin(),
                            d_ids.begin()
                        )
                    );

                thrust::stable_sort_by_key(
                    d_keys.begin(),
                    d_keys.end(),
                    zipped
                );
            });

            // 4. Recuperar partículas ordenadas

            phase = Clock::now();

            CUDA_CHECK(cudaMemcpy(
                h_particles.data(),
                ptr_particles,
                n * sizeof(Particle),
                cudaMemcpyDeviceToHost
            ));

            CUDA_CHECK(cudaMemcpy(
                h_keys.data(),
                ptr_keys,
                n * sizeof(uint64_t),
                cudaMemcpyDeviceToHost
            ));

            times.transfers += elapsed_ms(phase);

            // 5. Construir octree en CPU

            phase = Clock::now();

            h_nodes.clear();

            build_node(
                h_nodes,
                h_particles,
                h_keys,
                0, n, 0,
                bounds.side
            );

            times.tree_build += elapsed_ms(phase);

            maximum_nodes = std::max(
                maximum_nodes,
                static_cast<int>(h_nodes.size())
            );

            // 6. Transferir octree plano

            phase = Clock::now();

            d_nodes.resize(h_nodes.size());

            auto ptr_nodes =
                thrust::raw_pointer_cast(d_nodes.data());

            CUDA_CHECK(cudaMemcpy(
                ptr_nodes,
                h_nodes.data(),
                h_nodes.size() * sizeof(Node),
                cudaMemcpyHostToDevice
            ));

            times.transfers += elapsed_ms(phase);

            // 7. Recorrido Barnes-Hut

            times.traversal += timer.measure([&]() {

                barnes_hut_production
                    <<<blocks, threads>>>(
                        ptr_particles,
                        ptr_nodes,
                        ptr_acc,
                        ptr_stats,
                        n,
                        static_cast<int>(h_nodes.size()),
                        G,
                        epsilon * epsilon,
                        theta * theta
                    );
            });

            // 8. Diagnóstico del recorrido

            phase = Clock::now();

            CUDA_CHECK(cudaMemcpy(
                h_stats.data(),
                ptr_stats,
                n * sizeof(int),
                cudaMemcpyDeviceToHost
            ));

            for (int error : h_stats) {

                if (error != 0) {

                    throw std::runtime_error(
                        "Barnes-Hut traversal error"
                    );
                }
            }

            for (const auto& node : h_nodes) {

                maximum_depth = std::max(
                    maximum_depth,
                    node.depth
                );
            }

            times.diagnostics += elapsed_ms(phase);

            force_calls++;
        };


        // ====================================
        // LEAPFROG KICK-DRIFT-KICK
        // ====================================

        
        // Diagnóstico energético independiente.

        std::string energy_path =
            std::string(argv[2]) + ".energy.csv";

        std::ofstream energy_output(
            energy_path
        );

        if (!energy_output) {

            throw std::runtime_error(
                "Cannot open energy output"
            );
        }

        energy_output << std::setprecision(17);

        energy_output
            << "step,time,kinetic,potential,total,"
            << "relative_error,absolute_error_percent"
            << "\n";

        std::vector<Particle> energy_particles(n);

        double initial_energy = 0.0;

        auto record_energy = [&](int step_number) {

            CUDA_CHECK(cudaMemcpy(
                energy_particles.data(),
                ptr_particles,
                n * sizeof(Particle),
                cudaMemcpyDeviceToHost
            ));

            EnergyValues energy =
                calculate_total_energy(
                    energy_particles,
                    G,
                    epsilon
                );

            if (step_number == 0) {

                initial_energy = energy.total;

                if (initial_energy == 0.0) {

                    throw std::runtime_error(
                        "Zero initial energy"
                    );
                }
            }

            double relative_error =
                (energy.total - initial_energy)
                / std::abs(initial_energy);

            energy_output
                << step_number << ","
                << step_number * dt << ","
                << energy.kinetic << ","
                << energy.potential << ","
                << energy.total << ","
                << relative_error << ","
                << 100.0 * std::abs(relative_error)
                << "\n";
        };

        record_energy(0);

        // Aceleración inicial a(t0)

        calculate_accelerations();


        for (int step = 0; step < steps; step++) {

            // Primer kick + drift

            times.integration += timer.measure([&]() {

                kick_drift<<<blocks, threads>>>(
                    ptr_particles,
                    ptr_acc,
                    n,
                    dt
                );
            });

            // Reconstrucción y nueva aceleración

            calculate_accelerations();

            // Segundo kick

            times.integration += timer.measure([&]() {

                final_kick<<<blocks, threads>>>(
                    ptr_particles,
                    ptr_acc,
                    n,
                    dt
                );
            });

            record_energy(step + 1);

        }


        // ====================================
        // RECUPERAR ESTADO FINAL

        energy_output.close();

        if (!energy_output) {

            throw std::runtime_error(
                "Energy output write failed"
            );
        }

        // ====================================

        start = Clock::now();

        CUDA_CHECK(cudaMemcpy(
            h_particles.data(),
            ptr_particles,
            n * sizeof(Particle),
            cudaMemcpyDeviceToHost
        ));

        CUDA_CHECK(cudaMemcpy(
            h_ids.data(),
            thrust::raw_pointer_cast(d_ids.data()),
            n * sizeof(int),
            cudaMemcpyDeviceToHost
        ));

        times.transfers += elapsed_ms(start);

        // Restaurar orden original

        std::vector<Particle> final_particles(n);

        std::vector<bool> seen(n, false);

        for (int i = 0; i < n; i++) {

            int id = h_ids[i];

            if (id < 0 || id >= n || seen[id]) {

                throw std::runtime_error(
                    "Invalid particle identifiers"
                );
            }

            seen[id] = true;

            const auto& p = h_particles[i];

            if (!std::isfinite(p.x) ||
                !std::isfinite(p.y) ||
                !std::isfinite(p.z) ||
                !std::isfinite(p.vx) ||
                !std::isfinite(p.vy) ||
                !std::isfinite(p.vz)) {

                throw std::runtime_error(
                    "Invalid final state"
                );
            }

            final_particles[id] = p;
        }

        double total_ms = elapsed_ms(total_start);


        // ====================================
        // GUARDAR RESULTADOS
        // ====================================

        std::ofstream output(argv[2]);

        if (!output) {

            throw std::runtime_error(
                "Cannot open output file"
            );
        }

        output << std::setprecision(17);

        for (const auto& p : final_particles) {

            output << p.x << " "
                   << p.y << " "
                   << p.z << " "
                   << p.vx << " "
                   << p.vy << " "
                   << p.vz << " "
                   << p.mass << "\n";
        }

        output.close();

        if (!output) {

            throw std::runtime_error(
                "Output write failed"
            );
        }


        // ====================================
        // MÉTRICAS EXPERIMENTALES
        // ====================================

        std::cout << std::setprecision(12);

        std::cout << "Particles: " << n << "\n";

        std::cout << "Steps: " << steps << "\n";

        std::cout << "Theta: " << theta << "\n";

        std::cout << "Dt: " << dt << "\n";

        std::cout << "Threads per block: "
                  << threads << "\n";

        std::cout << "Force calls: "
                  << force_calls << "\n";

        std::cout << "Maximum nodes: "
                  << maximum_nodes << "\n";

        std::cout << "Maximum depth: "
                  << maximum_depth << "\n";

        std::cout << "Maximum stack: "
                  << maximum_stack << "\n";

        std::cout << "Force evaluations: "
                  << -1 << "\n";

        std::cout << "Bounds ms: "
                  << times.bounds << "\n";

        std::cout << "Sorting ms: "
                  << times.sorting << "\n";

        std::cout << "Tree build ms: "
                  << times.tree_build << "\n";

        std::cout << "Traversal ms: "
                  << times.traversal << "\n";

        std::cout << "Integration ms: "
                  << times.integration << "\n";

        std::cout << "Transfers ms: "
                  << times.transfers << "\n";

        std::cout << "Diagnostics ms: "
                  << times.diagnostics << "\n";

        std::cout << "Total ms: "
                  << total_ms << "\n";

    } catch (const std::exception& e) {

        std::cerr << e.what() << "\n";

        return 1;
    }

    return 0;
}
