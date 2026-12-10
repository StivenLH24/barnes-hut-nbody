
#pragma once

#include <vector>
#include <stdexcept>

inline void build_escape_cpp(
    const std::vector<Node>& nodes,
    std::vector<int>& escape
) {

    int num_nodes =
        static_cast<int>(nodes.size());

    if (num_nodes <= 0) {

        throw std::runtime_error(
            "Empty octree"
        );
    }

    escape.resize(num_nodes);

    for (int i = num_nodes - 1; i >= 0; --i) {

        const Node& node = nodes[i];

        if (node.is_leaf) {

            escape[i] = i + 1;

        } else {

            int first_child = -1;
            int last_child = -1;

            for (int k = 0; k < 8; ++k) {

                int child = node.children[k];

                if (child == -1) continue;

                if (child <= i ||
                    child >= num_nodes) {

                    throw std::runtime_error(
                        "Invalid child index"
                    );
                }

                if (first_child == -1) {

                    first_child = child;
                }

                last_child = child;
            }

            if (first_child != i + 1 ||
                last_child == -1) {

                throw std::runtime_error(
                    "Invalid preorder layout"
                );
            }

            escape[i] = escape[last_child];
        }

        if (escape[i] <= i ||
            escape[i] > num_nodes) {

            throw std::runtime_error(
                "Invalid escape index"
            );
        }
    }

    if (escape[0] != num_nodes) {

        throw std::runtime_error(
            "Invalid root escape"
        );
    }
}
