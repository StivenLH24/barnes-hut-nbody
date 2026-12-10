
#pragma once

__global__ void barnes_hut_stackless(
    const Particle* particles,
    const Node* nodes,
    const int* escape,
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

    TraversalStats local_stats{};

    // No existe una pila explícita.
    local_stats.max_stack = 0;

    int current = 0;

    while (current < num_nodes) {

        if (current < 0) {

            local_stats.error = 1;
            break;
        }

        const Node& node = nodes[current];

        local_stats.visited_nodes++;

        int next = escape[current];

        // Comprobar avance estricto y límites.

        if (next <= current ||
            next > num_nodes) {

            local_stats.error = 4;
            break;
        }

        // ================================
        // NODO HOJA
        // ================================

        if (node.is_leaf) {

            if (node.begin < 0 ||
                node.end > n ||
                node.begin >= node.end) {

                local_stats.error = 2;
                break;
            }

            for (
                int j = node.begin;
                j < node.end;
                j++
            ) {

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

            current = next;

            continue;
        }

        // ================================
        // NODO INTERNO
        // ================================

        double dx = node.com_x - target.x;
        double dy = node.com_y - target.y;
        double dz = node.com_z - target.z;

        double distance2 =
            dx*dx + dy*dy + dz*dz;

        bool contains_target =
            node.begin <= i &&
            i < node.end;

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

            // Omitir todos los descendientes.

            current = next;

        } else {

            // El primer hijo está inmediatamente
            // después del padre en preorden.

            if (current + 1 >= next) {

                local_stats.error = 5;
                break;
            }

            current++;
        }
    }

    accelerations[i] =
        make_double3(ax, ay, az);

    stats[i] = local_stats;
}
