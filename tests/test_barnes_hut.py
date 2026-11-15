import math
import unittest
from unittest.mock import patch

from python.sequential import barnes_hut
from python.sequential.barnes_hut import compute_accelerations
from python.sequential.direct_force import compute_accelerations as direct_accelerations
from python.sequential.octree import Octree


class BarnesHutAccelerationTests(unittest.TestCase):
    def assert_accelerations_close(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for actual_vector, expected_vector in zip(actual, expected):
            for actual_component, expected_component in zip(actual_vector, expected_vector):
                self.assertAlmostEqual(actual_component, expected_component, places=12)

    def test_empty_tree_returns_empty_accelerations(self):
        self.assertEqual(compute_accelerations(Octree([], []), theta=0.5), [])

    def test_single_particle_has_zero_acceleration(self):
        tree = Octree([[2, -3, 4]], [5])
        self.assertEqual(compute_accelerations(tree, theta=0.5), [[0.0, 0.0, 0.0]])

    def test_zero_mass_tree_nodes_contribute_no_acceleration(self):
        tree = Octree([[-1, 0, 0], [1, 0, 0]], [0, 0])
        self.assertEqual(compute_accelerations(tree, theta=100.0), [[0.0, 0.0, 0.0]] * 2)

    def test_two_particles_match_direct_formula_when_theta_is_zero(self):
        positions = [[0, 0, 0], [1, 0, 0]]
        masses = [2, 3]
        tree = Octree(positions, masses)

        actual = compute_accelerations(tree, theta=0.0, G=1.7, epsilon=0.2)
        expected = direct_accelerations(positions, masses, G=1.7, epsilon=0.2)

        self.assert_accelerations_close(actual, expected)

    def test_particles_in_multiple_octants_match_direct_for_theta_zero(self):
        positions = [
            [-2, -1, -3], [2, -2, 1], [-1, 3, -2], [3, 2, 4],
            [0.5, -0.25, 0.75], [-0.5, 0.25, -0.75],
        ]
        masses = [1, 2, 0.5, 3, 1.5, 2.5]
        tree = Octree(positions, masses)

        actual = compute_accelerations(tree, theta=0.0, G=0.8, epsilon=0.03)
        expected = direct_accelerations(positions, masses, G=0.8, epsilon=0.03)

        self.assert_accelerations_close(actual, expected)

    def test_coincident_particles_are_finite_and_have_no_self_force(self):
        positions = [[1, -2, 3]] * 4
        masses = [1, 2, 3, 4]
        tree = Octree(positions, masses)

        result = compute_accelerations(tree, theta=10.0)

        self.assertTrue(tree.root.is_leaf)
        self.assertGreater(tree.root.particle_count, 1)
        self.assertEqual(result, [[0.0, 0.0, 0.0] for _ in positions])
        self.assertTrue(all(math.isfinite(value) for vector in result for value in vector))

    def test_leaf_iteration_excludes_target_index_but_keeps_coincident_peer(self):
        tree = Octree([[0, 0, 0], [0, 0, 0]], [1, 2])
        calls = []
        original_iterator = barnes_hut._leaf_particle_indices

        def recording_iterator(tree_arg, node, target_index):
            source_indices = list(original_iterator(tree_arg, node, target_index))
            calls.append((target_index, source_indices))
            return iter(source_indices)

        with patch.object(barnes_hut, "_leaf_particle_indices", side_effect=recording_iterator):
            compute_accelerations(tree, theta=0.0)

        self.assertEqual(calls, [(0, [1]), (1, [0])])

    def test_node_containing_target_is_opened_even_for_large_theta(self):
        positions = [[-1, 0, 0], [1, 0, 0]]
        masses = [2, 5]
        tree = Octree(positions, masses)

        result = compute_accelerations(tree, theta=100.0, G=1.2, epsilon=0.1)
        expected = direct_accelerations(positions, masses, G=1.2, epsilon=0.1)

        self.assert_accelerations_close(result, expected)

    def test_opening_criterion_is_never_called_for_a_node_containing_target(self):
        positions = [
            [-10, -10, -10], [10, 10, 10], [10.1, 10, 10], [10, 10.1, 10],
            [-10, 10, -10], [10, -10, 10],
        ]
        masses = [1, 2, 1, 3, 1.5, 0.5]
        tree = Octree(positions, masses, max_depth=3)
        calls = []
        original_criterion = barnes_hut._node_is_accepted

        def recording_criterion(node, target_position, theta):
            target_index = tree.positions.index(target_position)
            calls.append((node, target_index))
            return original_criterion(node, target_position, theta)

        with patch.object(barnes_hut, "_node_is_accepted", side_effect=recording_criterion):
            approximate = compute_accelerations(tree, theta=100.0)

        self.assertTrue(calls, "La prueba debe alcanzar al menos un nodo candidato a aproximación.")
        for node, target_index in calls:
            self.assertFalse(
                tree.contains(node, target_index),
                "El criterio de apertura no debe evaluarse para el nodo que contiene el objetivo.",
            )
        self.assertTrue(all(math.isfinite(value) for vector in approximate for value in vector))

        exact = compute_accelerations(tree, theta=0.0)
        direct = direct_accelerations(positions, masses)
        self.assert_accelerations_close(exact, direct)

    def test_distant_internal_node_is_accepted_as_one_source(self):
        positions = [
            [-10, -10, -10],
            [10, 10, 10], [10.1, 10, 10], [10, 10.1, 10],
        ]
        masses = [1, 1, 1, 1]
        tree = Octree(positions, masses, max_depth=2)
        target_position = tree.positions[0]
        cluster_node = next(
            node for node in tree.root.children
            if node is not None and node.particle_count == 3
        )
        self.assertFalse(tree.contains(cluster_node, 0))
        self.assertFalse(cluster_node.is_leaf)

        with patch.object(barnes_hut, "_node_is_accepted", wraps=barnes_hut._node_is_accepted) as criterion:
            result = compute_accelerations(tree, theta=1.0)

        self.assertTrue(any(call.args[0] is cluster_node and call.return_value for call in criterion.call_args_list))
        displacement = tuple(
            cluster_node.center_of_mass[axis] - target_position[axis] for axis in range(3)
        )
        denominator = (sum(value * value for value in displacement) + 0.01**2) ** 1.5
        expected_target = [cluster_node.mass * value / denominator for value in displacement]
        self.assert_accelerations_close([result[0]], [expected_target])

    def test_node_failing_opening_criterion_is_opened(self):
        positions = [
            [-10, -10, -10],
            [10, 10, 10], [10.1, 10, 10], [10, 10.1, 10],
        ]
        masses = [1, 1, 1, 1]
        tree = Octree(positions, masses, max_depth=2)
        cluster_node = next(
            node for node in tree.root.children
            if node is not None and node.particle_count == 3
        )
        calls = []
        original_criterion = barnes_hut._node_is_accepted

        def recording_criterion(node, target_position, theta):
            accepted = original_criterion(node, target_position, theta)
            calls.append((node, accepted))
            return accepted

        with patch.object(barnes_hut, "_node_is_accepted", side_effect=recording_criterion):
            result = compute_accelerations(tree, theta=0.1)

        self.assertIn((cluster_node, False), calls)
        expected = direct_accelerations(positions, masses)
        self.assert_accelerations_close(result, expected)

    def test_positive_theta_error_relative_to_direct_is_finite(self):
        positions = [
            [-10, -10, -10],
            [10, 10, 10], [10.1, 10, 10], [10, 10.1, 10], [10, 10, 10.2],
            [-5, 7, -3],
        ]
        masses = [1, 1, 2, 1.5, 0.5, 3]
        tree = Octree(positions, masses)

        approximate = compute_accelerations(tree, theta=0.7, epsilon=0.02)
        direct = direct_accelerations(positions, masses, epsilon=0.02)
        squared_error = math.fsum(
            (approximate[i][axis] - direct[i][axis]) ** 2
            for i in range(len(positions)) for axis in range(3)
        )
        squared_reference = math.fsum(
            direct[i][axis] ** 2
            for i in range(len(positions)) for axis in range(3)
        )
        relative_error = math.sqrt(squared_error) / math.sqrt(squared_reference)

        self.assertTrue(math.isfinite(relative_error))
        self.assertTrue(all(math.isfinite(value) for vector in approximate for value in vector))

    def test_rejects_invalid_tree_and_parameters(self):
        tree = Octree([[0, 0, 0]], [1])
        for invalid_theta, exception in (
            (True, TypeError), (False, TypeError), ("0.5", TypeError),
            (-1, ValueError), (math.nan, ValueError), (math.inf, ValueError),
        ):
            with self.subTest(theta=invalid_theta), self.assertRaises(exception):
                compute_accelerations(tree, theta=invalid_theta)

        for name, invalid_values in (
            ("G", (True, False, "1", 0, -1, math.nan, math.inf)),
            ("epsilon", (True, False, "0.1", 0, -1, math.nan, math.inf)),
        ):
            for value in invalid_values:
                exception = TypeError if isinstance(value, (bool, str)) else ValueError
                with self.subTest(parameter=name, value=value), self.assertRaises(exception):
                    compute_accelerations(tree, theta=0.5, **{name: value})

        with self.assertRaises(TypeError):
            compute_accelerations(object(), theta=0.5)

    def test_unrepresentable_acceleration_raises_instead_of_returning_non_finite(self):
        tree = Octree([[0, 0, 0], [1e-200, 0, 0]], [1, 1])

        with self.assertRaisesRegex(ValueError, "aceleración calculada"):
            compute_accelerations(tree, theta=0, epsilon=1e-200)

    def test_returned_components_are_finite(self):
        positions = [[-1, 0, 0], [1, 2, 0], [0, -2, 1]]
        tree = Octree(positions, [1, 2, 3])

        result = compute_accelerations(tree, theta=0.4)

        self.assertTrue(all(math.isfinite(value) for vector in result for value in vector))


if __name__ == "__main__":
    unittest.main()
