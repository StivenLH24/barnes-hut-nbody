#pragma once

__global__ void barnes_hut_target_order(
    const Particle* particles,
    const Node* nodes,
    const int* target_order,
    double3* accelerations,
    int* errors,
    int n,
    int num_nodes,
    double G,
    double eps2,
    double theta2
) {

    int i = blockIdx.x * blockDim.x
          + threadIdx.x;

    if (i >= n) return;

    i = target_order[i];

    const Particle& target = particles[i];

    double ax = 0.0;
    double ay = 0.0;
    double az = 0.0;

    int stack[STACK_SIZE];

    int top = 0;

    // La raíz siempre ocupa el índice cero
    stack[top++] = 0;

    int error = 0;

    

    while (top > 0) {

        // Extraer nodo
        int node_index = stack[--top];

        if (node_index < 0 ||
            node_index >= num_nodes) {

            error = 1;
            break;
        }

        const Node& node = nodes[node_index];

        

        // --------------------------------
        // CASO 1: NODO HOJA
        // --------------------------------

        if (node.is_leaf) {

            if (node.begin < 0 ||
                node.end > n ||
                node.begin >= node.end) {

                error = 2;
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

                    error = 3;
                    break;
                }

                stack[top++] = child;

                
            }

            if (error != 0) break;
        }
    }

    // Cada hilo escribe exclusivamente
    // en la posición de su partícula

    accelerations[i] =
        make_double3(ax, ay, az);

    errors[i] = error;
}
