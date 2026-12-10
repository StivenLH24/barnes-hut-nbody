
#include <cuda_runtime.h>
#include <iostream>
#include <cstdint>
#include <cstddef>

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

static_assert(sizeof(Node) == 88);

static_assert(offsetof(Node, com_x) == 0);
static_assert(offsetof(Node, com_y) == 8);
static_assert(offsetof(Node, com_z) == 16);
static_assert(offsetof(Node, mass) == 24);
static_assert(offsetof(Node, size) == 32);
static_assert(offsetof(Node, children) == 40);
static_assert(offsetof(Node, begin) == 72);
static_assert(offsetof(Node, end) == 76);
static_assert(offsetof(Node, is_leaf) == 80);
static_assert(offsetof(Node, depth) == 84);

int main() {

    std::cout << "Node size: "
              << sizeof(Node)
              << " bytes\n";

    std::cout << "Node alignment: "
              << alignof(Node)
              << " bytes\n";

    std::cout << "Memory layout: CORRECT\n";

    return 0;
}
