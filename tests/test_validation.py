import math
import unittest

from benchmarks.validation import (
    calculate_energy,
    maximum_relative_energy_deviation,
    relative_error,
)
from python.multiprocessing.barnes_hut import compute_accelerations as parallel_accelerations
from python.sequential.barnes_hut import compute_accelerations as barnes_hut_accelerations
from python.sequential.octree import Octree


class ValidationMetricTests(unittest.TestCase):
    def test_plummer_potential_uses_softened_pair_distance_once(self):
        kinetic, potential, total = calculate_energy(
            [[0, 0, 0], [1, 0, 0]], [[1, 0, 0], [0, 2, 0]],
            [2, 3], G=4, epsilon=0.5,
        )
        expected_potential = -4 * 2 * 3 / math.sqrt(1 + 0.5**2)
        self.assertAlmostEqual(kinetic, 7.0)
        self.assertAlmostEqual(potential, expected_potential)
        self.assertAlmostEqual(total, kinetic + expected_potential)

    def test_relative_error_and_invalid_reference_denominator(self):
        reference = [[3, 4, 0]]
        self.assertAlmostEqual(relative_error(reference, [[0, 4, 0]]), 0.6)
        self.assertIsNone(relative_error([[0, 0, 0]], [[1, 0, 0]]))
        self.assertIsNone(relative_error([[math.inf, 0, 0]], [[1, 0, 0]]))

    def test_energy_deviation_reports_invalid_normalization(self):
        self.assertAlmostEqual(maximum_relative_energy_deviation([2, 1], 4), 0.5)
        self.assertIsNone(maximum_relative_energy_deviation([0, 1], 2))
        self.assertIsNone(maximum_relative_energy_deviation([1e-18, 2e-18], 1))

    def test_sequential_and_parallel_barnes_hut_agree(self):
        positions = [[-1, 0, 0], [1, 0, 0], [0, 2, 1], [2, -1, 0.5]]
        masses = [0.25] * len(positions)
        expected = barnes_hut_accelerations(Octree(positions, masses), 0.5, epsilon=0.01)
        actual = parallel_accelerations(positions, masses, 2, 0.5, 1.0, 0.01, 2)
        self.assertLessEqual(relative_error(expected, actual), 1e-12)


if __name__ == "__main__":
    unittest.main()
