import math
import sys
import unittest

from python.sequential.octree import Octree


def leaf_nodes(node):
    if node is None or node.is_leaf:
        return [] if node is None else [node]
    return [leaf for child in node.children if child is not None for leaf in leaf_nodes(child)]


def walk_nodes(node):
    if node is None:
        return
    yield node
    for child in node.children:
        if child is not None:
            yield from walk_nodes(child)


class OctreeTests(unittest.TestCase):
    def test_empty_tree_has_no_root_or_particles(self):
        tree = Octree([], [])

        self.assertIsNone(tree.root)
        self.assertEqual(tree.num_particles, 0)
        self.assertEqual(tree.permutation, [])
        self.assertEqual(tree.inverse_permutation, [])

    def test_root_contains_points_on_bounds_and_is_cubic(self):
        positions = [[-1, -2, 0], [1, 2, 0], [0, 0, 0]]
        tree = Octree(positions, [1, 1, 1])
        root = tree.root
        half_size = root.size / 2

        self.assertGreater(root.size, 0)
        self.assertTrue(all(
            root.center[axis] - half_size <= point[axis] <= root.center[axis] + half_size
            for point in positions for axis in range(3)
        ))
        self.assertEqual(root.size, 4.0)

    def test_degenerate_positions_get_positive_root_and_no_useless_split(self):
        tree = Octree([[0, 0, 0], [0, 0, 0]], [1, 2])

        self.assertGreater(tree.root.size, 0)
        self.assertTrue(tree.root.is_leaf)
        self.assertEqual(tree.root.particle_count, 2)

    def test_all_particles_are_conserved_without_duplicates(self):
        positions = [
            [-1, -1, -1], [1, -1, -1], [-1, 1, -1], [1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [-1, 1, 1], [1, 1, 1],
            [0, 0, 0], [0.25, -0.5, 0.75],
        ]
        tree = Octree(positions, [1] * len(positions))
        leaf_indices = [
            tree.permutation[index]
            for leaf in leaf_nodes(tree.root)
            for index in range(leaf.start, leaf.end)
        ]

        self.assertEqual(sorted(leaf_indices), list(range(len(positions))))
        self.assertEqual(len(leaf_indices), len(set(leaf_indices)))
        self.assertEqual(len(tree.permutation), len(positions))

    def test_inverse_permutation_and_node_membership_are_correct(self):
        positions = [[1, 1, 1], [-1, -1, -1], [1, -1, 1], [-1, 1, -1], [0, 0, 0]]
        tree = Octree(positions, [1] * len(positions))

        self.assertEqual(sorted(tree.permutation), list(range(len(positions))))
        for permuted_position, original_index in enumerate(tree.permutation):
            self.assertEqual(tree.inverse_permutation[original_index], permuted_position)
        for node in walk_nodes(tree.root):
            expected = {
                original_index
                for permuted_position, original_index in enumerate(tree.permutation)
                if node.start <= permuted_position < node.end
            }
            for original_index in range(tree.num_particles):
                self.assertEqual(tree.contains(node, original_index), original_index in expected)

    def test_stable_octant_partition_and_child_intervals(self):
        positions = [[1, 1, 1], [-1, -1, -1], [2, 2, 2], [-2, -2, -2]]
        tree = Octree(positions, [1] * len(positions))

        root = tree.root
        for octant, child in enumerate(root.children):
            if child is None:
                continue
            self.assertTrue(all(
                tree._octant(tree.positions[tree.permutation[index]], root.center) == octant
                for index in range(child.start, child.end)
            ))
            self.assertEqual(child.particle_count, child.end - child.start)
        self.assertEqual(
            sorted(tree.permutation[index] for child in root.children if child
                   for index in range(child.start, child.end)),
            list(range(len(positions))),
        )

    def test_partition_preserves_input_order_within_each_octant(self):
        positions = [[1, 1, 1], [2, 2, 2], [-1, -1, -1], [-2, -2, -2]]
        tree = Octree(positions, [1] * len(positions), max_depth=1)

        positive_octant = tree.root.children[7]
        negative_octant = tree.root.children[0]
        self.assertEqual(
            tree.permutation[positive_octant.start:positive_octant.end], [0, 1]
        )
        self.assertEqual(
            tree.permutation[negative_octant.start:negative_octant.end], [2, 3]
        )

    def test_aggregates_leaf_and_internal_mass_and_center_of_mass(self):
        positions = [[-1, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0]]
        masses = [1, 3, 2, 4]
        tree = Octree(positions, masses)

        for node in walk_nodes(tree.root):
            indices = [tree.permutation[index] for index in range(node.start, node.end)]
            expected_mass = sum(masses[index] for index in indices)
            self.assertAlmostEqual(node.mass, expected_mass)
            if expected_mass:
                for axis in range(3):
                    expected_com = sum(
                        masses[index] * positions[index][axis] for index in indices
                    ) / expected_mass
                    self.assertAlmostEqual(node.center_of_mass[axis], expected_com)

    def test_zero_total_mass_uses_geometric_center_as_documented_fallback(self):
        tree = Octree([[-1, 0, 0], [1, 0, 0]], [0, 0])

        for node in walk_nodes(tree.root):
            self.assertEqual(node.mass, 0)
            self.assertEqual(node.center_of_mass, node.center)

    def test_coincident_particles_and_dense_cluster_terminate(self):
        coincident = Octree([[3, -2, 7]] * 20, [1] * 20)
        dense_positions = [[index * 1e-12, index * 1e-12, index * 1e-12] for index in range(40)]
        dense = Octree(dense_positions, [1] * len(dense_positions), max_depth=12)

        self.assertTrue(coincident.root.is_leaf)
        self.assertEqual(coincident.root.particle_count, 20)
        self.assertLessEqual(max(node.depth for node in walk_nodes(dense.root)), 12)
        self.assertEqual(sum(leaf.particle_count for leaf in leaf_nodes(dense.root)), len(dense_positions))

    def test_depth_and_minimum_cell_size_stop_subdivision(self):
        positions = [[-1, -1, -1], [1, 1, 1]]
        depth_limited = Octree(positions, [1, 1], max_depth=0)
        size_limited = Octree(positions, [1, 1], min_cell_size=10)

        self.assertTrue(depth_limited.root.is_leaf)
        self.assertTrue(size_limited.root.is_leaf)

    def test_stops_when_float_precision_cannot_represent_octant_splits(self):
        tree = Octree([[1e16, 0, 0], [1e16 + 2, 0, 0]], [1, 1])

        self.assertTrue(tree.root.is_leaf)
        self.assertEqual(tree.root.particle_count, 2)

    def test_reconstruction_uses_new_positions_and_masses(self):
        first = Octree([[-1, 0, 0], [1, 0, 0]], [1, 3])
        second = Octree([[0, -2, 0], [0, 2, 0]], [5, 7])

        self.assertEqual(first.root.mass, 4)
        self.assertEqual(second.root.mass, 12)
        self.assertEqual(first.positions, ((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0)))
        self.assertEqual(second.positions, ((0.0, -2.0, 0.0), (0.0, 2.0, 0.0)))
        self.assertNotEqual(first.root.center_of_mass, second.root.center_of_mass)

    def test_rejects_invalid_shapes_and_configuration(self):
        with self.assertRaises(ValueError):
            Octree([[0, 0, 0]], [])
        with self.assertRaises(ValueError):
            Octree([[0, 0]], [1])
        with self.assertRaises(ValueError):
            Octree([[0, 0, 0]], [-1])
        with self.assertRaises(ValueError):
            Octree([[0, 0, 0]], [1], max_leaf_size=0)
        with self.assertRaises(ValueError):
            Octree([[0, 0, 0]], [1], max_depth=-1)
        with self.assertRaises(ValueError):
            Octree([[0, 0, 0]], [1], min_cell_size=0)
        with self.assertRaises(TypeError):
            Octree([[True, 0, 0]], [1])

    def test_rejects_root_extent_that_cannot_fit_in_finite_float_cube(self):
        with self.assertRaisesRegex(ValueError, "extensión.*cubo float finito"):
            Octree([[-1e308, 0, 0], [1e308, 0, 0]], [1, 1])

    def test_coincident_max_float_positions_have_finite_root_and_aggregates(self):
        maximum = sys.float_info.max
        tree = Octree([[maximum, maximum, maximum]] * 2, [1, 1])
        limits = tree._finite_cube_limits(tree.root.center, tree.root.size)

        self.assertIsNotNone(limits)
        self.assertTrue(all(math.isfinite(value) for bound in limits for value in bound))
        self.assertTrue(all(low < high for low, high in zip(*limits)))
        self.assertTrue(all(
            low <= maximum <= high for low, high in zip(*limits)
        ))
        self.assertGreater(tree.root.size, 0)
        self.assertEqual(tree.root.center_of_mass, (maximum, maximum, maximum))
        self.assertTrue(tree.root.is_leaf)

    def test_weighted_centers_near_positive_and_negative_max_float_stay_in_range(self):
        maximum = sys.float_info.max
        previous = math.nextafter(maximum, 0.0)
        cases = (
            ([(1.0, (previous,)), (3.0, (maximum,))], previous, maximum, maximum),
            ([(1.0, (-maximum,)), (3.0, (-previous,))], -maximum, -previous, -previous),
        )

        for entries, lower, upper, expected in cases:
            with self.subTest(lower=lower, upper=upper):
                max_mass = max(mass for mass, _ in entries)
                scaled_masses = [mass / max_mass for mass, _ in entries]
                center = Octree._weighted_coordinate(
                    entries, scaled_masses, math.fsum(scaled_masses), 0
                )

                self.assertTrue(math.isfinite(center))
                self.assertGreaterEqual(center, lower)
                self.assertLessEqual(center, upper)
                self.assertEqual(math.copysign(1.0, center), math.copysign(1.0, lower))
                self.assertEqual(center, expected)

    def test_weighted_coordinate_rejects_result_outside_particle_interval(self):
        entries = [(1.0, (1.0,)), (3.0, (2.0,))]
        with self.assertRaisesRegex(ValueError, "fuera del intervalo"):
            Octree._weighted_coordinate(entries, [0.25, 0.75], 1.0, 0, (2.0, 2.0))

    def test_near_max_float_root_does_not_create_non_finite_child_geometry(self):
        maximum = sys.float_info.max
        previous = math.nextafter(maximum, 0.0)
        tree = Octree([[previous, maximum, maximum], [maximum, maximum, maximum]], [1, 1])
        root_limits = tree._finite_cube_limits(tree.root.center, tree.root.size)

        self.assertIsNotNone(root_limits)
        self.assertTrue(all(math.isfinite(value) for bound in root_limits for value in bound))
        self.assertTrue(all(low < high for low, high in zip(*root_limits)))
        self.assertTrue(tree.root.is_leaf)
        self.assertTrue(all(child is None for child in tree.root.children))

    def test_root_expands_for_subnormal_extent_to_keep_all_points_inside(self):
        smallest_positive = math.nextafter(0.0, math.inf)
        positions = [[0, 0, 0], [smallest_positive, 0, 0]]
        tree = Octree(positions, [1, 1])

        self.assertGreater(tree.root.size, 0)
        self.assertLessEqual(
            tree.root.center[0] - tree.root.size / 2,
            min(point[0] for point in positions),
        )
        self.assertGreaterEqual(
            tree.root.center[0] + tree.root.size / 2,
            max(point[0] for point in positions),
        )


if __name__ == "__main__":
    unittest.main()
