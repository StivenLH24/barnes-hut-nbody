
#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <iomanip>
#include <cmath>
#include <cstdlib>

#define CUDA_CHECK(call) do {                         \
    cudaError_t err = (call);                        \
    if (err != cudaSuccess) {                         \
        std::cerr << cudaGetErrorString(err)          \
                  << " at line " << __LINE__          \
                  << std::endl;                       \
        std::exit(EXIT_FAILURE);                      \
    }                                                \
} while (0)


// Kernel de aceleración gravitacional directa
__global__ void direct_acceleration(
    const double4* particles,
    double3* accelerations,
    int n,
    double G,
    double eps2
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    double4 pi = particles[i];

    double ax = 0.0;
    double ay = 0.0;
    double az = 0.0;

    for (int j = 0; j < n; j++) {

        if (i == j) continue;

        double4 pj = particles[j];

        double dx = pj.x - pi.x;
        double dy = pj.y - pi.y;
        double dz = pj.z - pi.z;

        double r2 = dx*dx + dy*dy + dz*dz + eps2;

        double inv_r = 1.0 / sqrt(r2);

        double factor =
            G * pj.w * inv_r * inv_r * inv_r;

        ax += dx * factor;
        ay += dy * factor;
        az += dz * factor;
    }

    accelerations[i] = make_double3(ax, ay, az);
}


int main(int argc, char** argv) {

    if (argc != 3) {
        std::cerr << "Usage: direct input.txt output.txt\n";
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

        particles.push_back(
            make_double4(x, y, z, mass)
        );
    }

    if (!input.eof() || particles.empty()) {
        std::cerr << "Invalid input file\n";
        return 1;
    }

    int n = static_cast<int>(particles.size());

    std::vector<double3> accelerations(n);

    double4* d_particles = nullptr;
    double3* d_accelerations = nullptr;

    CUDA_CHECK(cudaMalloc(
        &d_particles, n * sizeof(double4)
    ));

    CUDA_CHECK(cudaMalloc(
        &d_accelerations, n * sizeof(double3)
    ));

    CUDA_CHECK(cudaMemcpy(
        d_particles,
        particles.data(),
        n * sizeof(double4),
        cudaMemcpyHostToDevice
    ));

    const double G = 1.0;
    const double epsilon = 0.01;

    int threads = 128;
    int blocks = (n + threads - 1) / threads;

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    direct_acceleration<<<blocks, threads>>>(
        d_particles,
        d_accelerations,
        n,
        G,
        epsilon * epsilon
    );

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &milliseconds, start, stop
    ));

    CUDA_CHECK(cudaMemcpy(
        accelerations.data(),
        d_accelerations,
        n * sizeof(double3),
        cudaMemcpyDeviceToHost
    ));

    std::ofstream output(argv[2]);

    if (!output) {
        std::cerr << "Cannot open output file\n";
        return 1;
    }

    output << std::setprecision(17);

    for (const auto& a : accelerations) {
        output << a.x << " "
               << a.y << " "
               << a.z << "\n";
    }

    std::cout << "Particles: " << n << "\n";
    std::cout << "Blocks: " << blocks << "\n";
    std::cout << "Threads per block: " << threads << "\n";
    std::cout << "Kernel time: "
              << milliseconds << " ms\n";

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaFree(d_particles));
    CUDA_CHECK(cudaFree(d_accelerations));

    return 0;
}
