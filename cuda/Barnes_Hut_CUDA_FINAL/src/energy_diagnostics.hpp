
#pragma once

#include <cmath>
#include <vector>
#include <fstream>
#include <iomanip>
#include <stdexcept>

struct EnergyValues {

    double kinetic;

    double potential;

    double total;
};


inline EnergyValues calculate_total_energy(
    const std::vector<Particle>& particles,
    double G,
    double epsilon
) {

    double kinetic = 0.0;

    double potential = 0.0;

    double eps2 = epsilon * epsilon;

    const size_t n = particles.size();

    for (size_t i = 0; i < n; ++i) {

        const Particle& p = particles[i];

        kinetic += 0.5 * p.mass * (
            p.vx * p.vx +
            p.vy * p.vy +
            p.vz * p.vz
        );

        for (size_t j = i + 1; j < n; ++j) {

            const Particle& q = particles[j];

            double dx = q.x - p.x;

            double dy = q.y - p.y;

            double dz = q.z - p.z;

            double r = std::sqrt(
                dx * dx +
                dy * dy +
                dz * dz +
                eps2
            );

            potential -=
                G * p.mass * q.mass / r;
        }
    }

    EnergyValues result{

        kinetic,

        potential,

        kinetic + potential
    };

    if (!std::isfinite(result.total)) {

        throw std::runtime_error(
            "Non-finite total energy"
        );
    }

    return result;
}
