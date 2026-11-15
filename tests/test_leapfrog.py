import copy
import math
import unittest
from unittest.mock import patch

import python.sequential.leapfrog as leapfrog
from python.sequential.direct_force import compute_accelerations as direct_accelerations
from python.sequential.leapfrog import integrate
from python.sequential.octree import Octree


class LeapfrogTests(unittest.TestCase):
    def test_single_particle_moves_uniformly(self):
        positions, velocities = integrate(
            [[1, 2, 3]], [[2, -1, 0.5]], [4], 0.25, 4,
            "direct", epsilon=0.1,
        )
        self.assertEqual(positions, [[3, 1, 3.5]])
        self.assertEqual(velocities, [[2, -1, 0.5]])

    def test_two_particles_update_position_and_velocity(self):
        positions, velocities = integrate(
            [[-1, 0, 0], [1, 0, 0]], [[0, 0, 0], [0, 0, 0]], [1, 1],
            0.1, 1, "direct", G=1, epsilon=0.1,
        )
        self.assertGreater(positions[0][0], -1)
        self.assertLess(positions[1][0], 1)
        self.assertGreater(velocities[0][0], 0)
        self.assertLess(velocities[1][0], 0)

    def test_one_direct_step_matches_independent_kdk_reference(self):
        initial_positions = [[-0.7, 0.2, 0.1], [1.1, -0.3, 0.4]]
        initial_velocities = [[0.1, 0.2, -0.1], [-0.2, 0.05, 0.3]]
        masses, dt, G, epsilon = [2.0, 0.5], 0.04, 0.8, 0.03
        a0 = direct_accelerations(initial_positions, masses, G, epsilon)
        vh = [[initial_velocities[i][k] + 0.5 * dt * a0[i][k] for k in range(3)] for i in range(2)]
        expected_positions = [[initial_positions[i][k] + dt * vh[i][k] for k in range(3)] for i in range(2)]
        a1 = direct_accelerations(expected_positions, masses, G, epsilon)
        expected_velocities = [[vh[i][k] + 0.5 * dt * a1[i][k] for k in range(3)] for i in range(2)]

        actual_positions, actual_velocities = integrate(
            initial_positions, initial_velocities, masses, dt, 1, "direct",
            G=G, epsilon=epsilon,
        )
        for actual, expected in zip(actual_positions + actual_velocities, expected_positions + expected_velocities):
            for value, reference in zip(actual, expected):
                self.assertAlmostEqual(value, reference, places=14)

    def test_barnes_hut_theta_zero_matches_direct(self):
        positions = [[-2, -1, 0], [1, 2, -1], [3, -2, 2]]
        velocities = [[0.1, 0, 0], [0, -0.1, 0], [0, 0, 0.1]]
        masses = [1, 2, 0.5]
        direct = integrate(positions, velocities, masses, 0.01, 3, "direct", epsilon=0.05)
        bh = integrate(positions, velocities, masses, 0.01, 3, "barnes_hut", epsilon=0.05, theta=0)
        for actual, expected in zip(bh[0] + bh[1], direct[0] + direct[1]):
            for value, reference in zip(actual, expected):
                self.assertAlmostEqual(value, reference, places=12)

    def test_barnes_hut_rebuilds_octree_at_each_updated_position(self):
        initial_positions = [[-1, 0, 0], [1, 0, 0]]
        velocities = [[0, 0.1, 0], [0, -0.1, 0]]
        observed_tree_positions = []

        def recording_octree(positions, masses):
            tree = Octree(positions, masses)
            observed_tree_positions.append(tree.positions)
            return tree

        with patch.object(leapfrog, "Octree", side_effect=recording_octree) as tree_constructor:
            integrate(
                initial_positions, velocities, [1, 1], 0.02, 3,
                "barnes_hut", epsilon=0.1, theta=0,
            )

        self.assertEqual(tree_constructor.call_count, 4)
        self.assertEqual(observed_tree_positions[0], tuple(map(tuple, initial_positions)))
        self.assertEqual(len(set(observed_tree_positions)), 4)
        for call, tree_positions in zip(tree_constructor.call_args_list, observed_tree_positions):
            self.assertEqual(tree_positions, tuple(map(tuple, call.args[0])))

    def test_initial_acceleration_is_reused_without_duplicate_calculation(self):
        positions = [[-1, 0, 0], [1, 0, 0]]
        velocities = [[0, 0, 0], [0, 0, 0]]

        with patch.object(leapfrog, "direct_accelerations", wraps=direct_accelerations) as force_call:
            integrate(positions, velocities, [1, 1], 0.01, 4, "direct", epsilon=0.1)

        # One evaluation at t=0, then one after each drift. The acceleration
        # at each step boundary is reused as the next step's initial value.
        self.assertEqual(force_call.call_count, 5)
        self.assertEqual(force_call.call_args_list[0].args[0], positions)

    def test_states_remain_finite(self):
        positions, velocities = integrate(
            [[-1, 0, 0], [1, 0, 0]], [[0, 0.1, 0], [0, -0.1, 0]], [1, 1],
            0.01, 20, "direct", epsilon=0.05,
        )
        self.assertTrue(all(math.isfinite(x) for state in (positions, velocities) for vector in state for x in vector))

    def test_zero_steps_returns_copies_without_mutating_inputs(self):
        positions, velocities, masses = [[1, 2, 3]], [[4, 5, 6]], [7]
        originals = copy.deepcopy((positions, velocities, masses))
        actual = integrate(positions, velocities, masses, 0.1, 0, "direct", epsilon=0.01)
        self.assertEqual(actual, (positions, velocities))
        self.assertIsNot(actual[0], positions)
        self.assertIsNot(actual[1], velocities)
        self.assertEqual((positions, velocities, masses), originals)

    def test_rejects_invalid_inputs_and_parameters(self):
        base = ([[0, 0, 0]], [[0, 0, 0]], [1], 0.1, 1, "direct")
        invalid_calls = [
            (([[0, 0]], [[0, 0, 0]], [1], 0.1, 1, "direct"), {"epsilon": 0.1}),
            (([[0, 0, 0]], [], [1], 0.1, 1, "direct"), {"epsilon": 0.1}),
            (([[math.nan, 0, 0]], [[0, 0, 0]], [1], 0.1, 1, "direct"), {"epsilon": 0.1}),
            (([[0, 0, 0]], [[0, 0, 0]], [-1], 0.1, 1, "direct"), {"epsilon": 0.1}),
            (([[0, 0, 0]], [[0, 0, 0]], [1], 0, 1, "direct"), {"epsilon": 0.1}),
            (([[0, 0, 0]], [[0, 0, 0]], [1], 0.1, -1, "direct"), {"epsilon": 0.1}),
            (([[0, 0, 0]], [[0, 0, 0]], [1], 0.1, 1, "barnes_hut"), {"epsilon": 0.1}),
            (([[0, 0, 0]], [[0, 0, 0]], [1], 0.1, 1, "barnes_hut"), {"epsilon": 0.1, "theta": -1}),
            (base, {"epsilon": 0}),
        ]
        for args, kwargs in invalid_calls:
            with self.subTest(args=args, kwargs=kwargs):
                with self.assertRaises((TypeError, ValueError)):
                    integrate(*args, **kwargs)

        with self.assertRaises(ValueError):
            integrate(*base[:5], method="other", epsilon=0.1)


if __name__ == "__main__":
    unittest.main()
