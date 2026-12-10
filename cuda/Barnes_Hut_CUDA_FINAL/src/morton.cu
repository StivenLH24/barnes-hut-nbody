
#include <cuda_runtime.h>

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/sort.h>
#include <thrust/sequence.h>

#include <iostream>
#include <fstream>
#include <vector>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

#define CUDA_CHECK(call) do {                 \
    cudaError_t err = (call);                 \
    if (err != cudaSuccess) {                 \
        std::cerr << cudaGetErrorString(err)  \
                  << " at line " << __LINE__  \
                  << std::endl;               \
        std::exit(EXIT_FAILURE);              \
    }                                        \
} while (0)

constexpr int MORTON_BITS = 21;

constexpr uint32_t MORTON_MAX =
    (1u << MORTON_BITS) - 1;


// Intercalar bits de X, Y y Z
__device__ uint64_t morton_encode(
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


// Convertir coordenada real a entero de 21 bits
__device__ uint32_t quantize(
    double value,
    double origin,
    double side
) {
    double normalized = (value - origin) / side;

    normalized = fmin(1.0, fmax(0.0, normalized));

    return static_cast<uint32_t>(
        normalized * MORTON_MAX
    );
}


// Un hilo genera una clave Morton
__global__ void generate_morton_keys(
    const double4* particles,
    uint64_t* keys,
    int n,
    double3 origin,
    double side
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    double4 p = particles[i];

    uint32_t x = quantize(p.x, origin.x, side);
    uint32_t y = quantize(p.y, origin.y, side);
    uint32_t z = quantize(p.z, origin.z, side);

    keys[i] = morton_encode(x, y, z);
}


int main(int argc, char** argv) {

    if (argc != 3) {
        std::cerr << "Usage: morton input.txt output.txt\n";
        return 1;
    }

    std::ifstream input(argv[1]);

    if (!input) {
        std::cerr << "Cannot open input file\n";
        return 1;
    }

    std::vector<double4> particles;

    double x, y, z, vx, vy, vz, mass;

    while (input >> x) {

        if (!(input >> y >> z >> vx >> vy >> vz >> mass)) {
            std::cerr << "Invalid particle record\n";
            return 1;
        }

        if (!std::isfinite(x) ||
            !std::isfinite(y) ||
            !std::isfinite(z)) {
            std::cerr << "Invalid coordinates\n";
            return 1;
        }

        particles.push_back(
            make_double4(x, y, z, mass)
        );
    }

    if (!input.eof() || particles.empty()) {
        std::cerr << "Invalid input file\n";
        return 1;
    }

    int n = static_cast<int>(particles.size());

    // Calcular los límites espaciales en CPU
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

    double3 origin = make_double3(
        (lower.x + upper.x) * 0.5 - side * 0.5,
        (lower.y + upper.y) * 0.5 - side * 0.5,
        (lower.z + upper.z) * 0.5 - side * 0.5
    );

    // Arreglos residentes en GPU
    thrust::device_vector<double4> d_particles(
        particles.begin(),
        particles.end()
    );

    thrust::device_vector<uint64_t> d_keys(n);

    thrust::device_vector<int> d_indices(n);

    // Identificadores originales: 0, 1, ..., N-1
    thrust::sequence(
        d_indices.begin(),
        d_indices.end()
    );

    int threads = 128;
    int blocks = (n + threads - 1) / threads;

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Fase 1: generación de claves
    CUDA_CHECK(cudaEventRecord(start));

    generate_morton_keys<<<blocks, threads>>>(
        thrust::raw_pointer_cast(d_particles.data()),
        thrust::raw_pointer_cast(d_keys.data()),
        n,
        origin,
        side
    );

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float key_ms = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &key_ms, start, stop
    ));

    // Fase 2: ordenamiento estable
    CUDA_CHECK(cudaEventRecord(start));

    thrust::stable_sort_by_key(
        d_keys.begin(),
        d_keys.end(),
        d_indices.begin()
    );

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float sort_ms = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &sort_ms, start, stop
    ));

    // Recuperar claves e índices ordenados
    thrust::host_vector<uint64_t> h_keys = d_keys;
    thrust::host_vector<int> h_indices = d_indices;

    std::ofstream output(argv[2]);

    if (!output) {
        std::cerr << "Cannot open output file\n";
        return 1;
    }

    for (int i = 0; i < n; i++) {

        output << h_keys[i] << " "
               << h_indices[i] << "\n";
    }

    std::cout << "Particles: " << n << "\n";

    std::cout << std::setprecision(17);

    std::cout << "Cube origin: "
              << origin.x << " "
              << origin.y << " "
              << origin.z << "\n";

    std::cout << "Cube side: " << side << "\n";

    std::cout << "Morton key generation: "
              << key_ms << " ms\n";

    std::cout << "Morton sorting: "
              << sort_ms << " ms\n";

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return 0;
}
