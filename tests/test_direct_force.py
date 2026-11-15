import math
import unittest

from python.sequential.direct_force import compute_accelerations


class ComputeAccelerationsTests(unittest.TestCase):
    def test_equal_masses_have_opposite_accelerations_with_plummer_magnitude(self):
        gravitational_constant = 2.0
        mass = 3.0
        epsilon = 0.5
        separation = 1.0
        expected_magnitude = (
            gravitational_constant * mass * separation
            / (separation**2 + epsilon**2) ** 1.5
        )

        result = compute_accelerations(
            [[0, 0, 0], [separation, 0, 0]],
            [mass, mass],
            G=gravitational_constant,
            epsilon=epsilon,
        )

        self.assertAlmostEqual(result[0][0], expected_magnitude)
        self.assertAlmostEqual(result[1][0], -expected_magnitude)
        self.assertEqual(result[0][1:], [0.0, 0.0])
        self.assertEqual(result[1][1:], [0.0, 0.0])
        self.assertAlmostEqual(math.hypot(*result[0]), expected_magnitude)
        self.assertAlmostEqual(math.hypot(*result[1]), expected_magnitude)

    def test_swapping_particle_order_swaps_accelerations(self):
        positions = [[0, 0, 0], [1, 0, 0]]
        masses = [2.5, 2.5]

        original = compute_accelerations(positions, masses, G=1.7, epsilon=0.2)
        swapped = compute_accelerations(positions[::-1], masses[::-1], G=1.7, epsilon=0.2)

        for original_acceleration, swapped_acceleration in zip(original, swapped[::-1]):
            for original_component, swapped_component in zip(
                original_acceleration, swapped_acceleration
            ):
                self.assertAlmostEqual(original_component, swapped_component)

    def test_coincident_particles_have_finite_accelerations_when_softened(self):
        result = compute_accelerations(
            [[2, -1, 4], [2, -1, 4]],
            [1.5, 2.5],
            epsilon=0.01,
        )

        self.assertTrue(all(math.isfinite(component) for acceleration in result for component in acceleration))
        self.assertEqual(result, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    def test_computes_softened_accelerations(self):
        result = compute_accelerations([[0, 0, 0], [1, 0, 0]], [0, 2], epsilon=1)

        self.assertAlmostEqual(result[0][0], 2 / (2 ** 1.5))
        self.assertEqual(result[0][1:], [0.0, 0.0])
        self.assertEqual(result[1], [0.0, 0.0, 0.0])

    def test_empty_inputs_return_empty_result(self):
        self.assertEqual(compute_accelerations([], []), [])

    def test_rejects_mismatched_particle_counts(self):
        with self.assertRaises(ValueError):
            compute_accelerations([[0, 0, 0]], [])

    def test_rejects_positions_with_wrong_coordinate_count(self):
        for position in ([0, 1], [0, 1, 2, 3], []):
            with self.subTest(position=position), self.assertRaises(ValueError):
                compute_accelerations([position], [1])

    def test_rejects_non_numeric_coordinates(self):
        for coordinate in ("1", 1j, True, False):
            with self.subTest(coordinate=coordinate), self.assertRaises(TypeError):
                compute_accelerations([[coordinate, 0, 0]], [1])

    def test_rejects_non_finite_coordinates(self):
        for coordinate in (math.nan, math.inf, -math.inf):
            with self.subTest(coordinate=coordinate), self.assertRaises(ValueError):
                compute_accelerations([[coordinate, 0, 0]], [1])

    def test_rejects_invalid_masses(self):
        for mass in ("1", 1j, True, False):
            with self.subTest(mass=mass), self.assertRaises(TypeError):
                compute_accelerations([[0, 0, 0]], [mass])
        for mass in (-1, math.nan, math.inf, -math.inf):
            with self.subTest(mass=mass), self.assertRaises(ValueError):
                compute_accelerations([[0, 0, 0]], [mass])

    def test_rejects_invalid_gravitational_constant(self):
        for value in ("1", 1j, True, False):
            with self.subTest(value=value), self.assertRaises(TypeError):
                compute_accelerations([], [], G=value)
        for value in (0, -1, math.nan, math.inf, -math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                compute_accelerations([], [], G=value)

    def test_rejects_invalid_softening(self):
        for value in ("0.1", 1j, True, False):
            with self.subTest(value=value), self.assertRaises(TypeError):
                compute_accelerations([], [], epsilon=value)
        for value in (0, -1, math.nan, math.inf, -math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                compute_accelerations([], [], epsilon=value)


if __name__ == "__main__":
    unittest.main()
