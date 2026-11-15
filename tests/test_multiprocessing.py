import copy
import math
import struct
import sys
import unittest
from unittest.mock import patch

from multiprocessing import shared_memory

import python.multiprocessing.barnes_hut as parallel_barnes_hut
from python.multiprocessing.barnes_hut import (
    _close_worker_memory,
    _compute_block,
    _initialize_worker,
    _make_blocks,
    compute_accelerations,
)
from python.multiprocessing.leapfrog import integrate as parallel_integrate
from python.sequential.barnes_hut import compute_accelerations as sequential_barnes_hut
from python.sequential.direct_force import compute_accelerations as direct_accelerations
from python.sequential.leapfrog import integrate as sequential_integrate
from python.sequential.octree import Octree


class MultiprocessingBarnesHutTests(unittest.TestCase):
    def test_empty_system_returns_empty_accelerations(self):
        self.assertEqual(compute_accelerations([], [], 2, 0, 1, 0.1, 1), [])

    def test_single_particle_and_zero_mass_particles(self):
        self.assertEqual(
            compute_accelerations([[1, 2, 3]], [2], 2, 0.5, 1, 0.1, 1),
            [[0.0, 0.0, 0.0]],
        )
        positions = [[-1, 0, 0], [1, 0, 0]]
        self.assertEqual(
            compute_accelerations(positions, [0, 0], 2, 0.5, 1, 0.1, 1),
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        )

    def test_coincident_particles_exclude_self_by_original_index(self):
        positions = [[0, 0, 0], [0, 0, 0], [1, 0, 0]]
        masses = [1, 2, 3]
        actual = compute_accelerations(positions, masses, 2, 0, 1, 0.1, 1)
        expected = sequential_barnes_hut(Octree(positions, masses), 0, epsilon=0.1)
        self.assert_vectors_close(actual, expected)
        self.assertTrue(all(math.isfinite(value) for vector in actual for value in vector))

    def test_theta_zero_matches_direct_force(self):
        positions = [[-2, -1, 0], [1, 2, -1], [3, -2, 2], [0.5, 0.2, -0.8]]
        masses = [1, 2, 0.5, 1.5]
        actual = compute_accelerations(positions, masses, 3, 0, 0.8, 0.05, 2)
        expected = direct_accelerations(positions, masses, G=0.8, epsilon=0.05)
        self.assert_vectors_close(actual, expected)

    def test_positive_theta_matches_sequential_barnes_hut(self):
        positions = [[-3, 0, 1], [2, 1, -2], [1, -4, 0], [5, 2, 3], [-1, 3, 2]]
        masses = [1, 0.5, 2, 1.5, 3]
        theta, G, epsilon = 0.6, 0.9, 0.03
        actual = compute_accelerations(positions, masses, 2, theta, G, epsilon, 2)
        expected = sequential_barnes_hut(Octree(positions, masses), theta, G, epsilon)
        self.assert_vectors_close(actual, expected)

    def test_particles_fewer_than_processes_and_uneven_blocks(self):
        positions = [[-1, 0, 0], [1, 0, 0], [0, 2, 1]]
        masses = [1, 2, 3]
        for process_count, block_size in ((1, 2), (5, 1), (2, 2), (4, 3)):
            with self.subTest(process_count=process_count, block_size=block_size):
                actual = compute_accelerations(
                    positions, masses, process_count, 0.4, 1, 0.1, block_size
                )
                expected = sequential_barnes_hut(Octree(positions, masses), 0.4, epsilon=0.1)
                self.assert_vectors_close(actual, expected)

    def test_block_ranges_cover_each_particle_once(self):
        blocks = _make_blocks(11, 4)
        flattened = [index for start, end in blocks for index in range(start, end)]
        self.assertEqual(blocks, [(0, 4), (4, 8), (8, 11)])
        self.assertEqual(flattened, list(range(11)))

    def test_worker_rebuilds_tree_once_per_step_and_reuses_it_for_blocks(self):
        position_memory = shared_memory.SharedMemory(create=True, size=6 * 8)
        mass_memory = shared_memory.SharedMemory(create=True, size=2 * 8)
        acceleration_memory = shared_memory.SharedMemory(create=True, size=6 * 8)
        handles = (position_memory, mass_memory, acceleration_memory)
        try:
            struct.pack_into("6d", position_memory.buf, 0, -1, 0, 0, 1, 0, 0)
            struct.pack_into("2d", mass_memory.buf, 0, 1, 2)

            original_octree = Octree
            with patch.object(parallel_barnes_hut, "Octree", wraps=original_octree) as constructor:
                _initialize_worker(
                    position_memory.name,
                    mass_memory.name,
                    acceleration_memory.name,
                    2,
                )
                try:
                    _compute_block((10, 0, 1, 0.3, 1.0, 0.1))
                    _compute_block((10, 1, 2, 0.3, 1.0, 0.1))
                    self.assertEqual(constructor.call_count, 1)

                    struct.pack_into("6d", position_memory.buf, 0, -2, 0, 0, 2, 0, 0)
                    _compute_block((11, 0, 1, 0.3, 1.0, 0.1))
                    self.assertEqual(constructor.call_count, 2)
                finally:
                    _close_worker_memory()
        finally:
            for handle in handles:
                handle.close()
                handle.unlink()

    def test_inputs_are_not_modified(self):
        positions = [[-1, 0, 0], [1, 0, 0]]
        masses = [1, 2]
        original_positions, original_masses = copy.deepcopy((positions, masses))
        compute_accelerations(positions, masses, 2, 0, 1, 0.1, 1)
        self.assertEqual(positions, original_positions)
        self.assertEqual(masses, original_masses)

    def test_worker_errors_propagate_and_shared_memory_is_cleaned(self):
        created_names = []
        original_shared_memory = shared_memory.SharedMemory

        def tracking_shared_memory(*args, **kwargs):
            handle = original_shared_memory(*args, **kwargs)
            if kwargs.get("create"):
                created_names.append(handle.name)
            return handle

        with patch.object(shared_memory, "SharedMemory", side_effect=tracking_shared_memory):
            with self.assertRaisesRegex(ValueError, "masa total"):
                compute_accelerations(
                    [[-1, 0, 0], [1, 0, 0]],
                    [sys.float_info.max, sys.float_info.max],
                    2,
                    0,
                    1,
                    0.1,
                    1,
                )

        self.assertEqual(len(created_names), 3)
        for name in created_names:
            with self.assertRaises(FileNotFoundError):
                original_shared_memory(name=name)

    def test_shared_memory_is_cleaned_after_success(self):
        created_names = []
        original_shared_memory = shared_memory.SharedMemory

        def tracking_shared_memory(*args, **kwargs):
            handle = original_shared_memory(*args, **kwargs)
            if kwargs.get("create"):
                created_names.append(handle.name)
            return handle

        with patch.object(shared_memory, "SharedMemory", side_effect=tracking_shared_memory):
            compute_accelerations([[-1, 0, 0], [1, 0, 0]], [1, 1], 2, 0, 1, 0.1, 1)
        for name in created_names:
            with self.assertRaises(FileNotFoundError):
                original_shared_memory(name=name)

    def test_parallel_leapfrog_matches_sequential_kdk(self):
        positions = [[-1, 0, 0], [1, 0, 0], [0, 2, 0]]
        velocities = [[0, 0.1, 0], [0, -0.1, 0], [0.05, 0, 0]]
        masses = [1, 2, 0.5]
        dt, steps, theta, epsilon, G = 0.01, 3, 0.4, 0.05, 1.0
        actual = parallel_integrate(
            positions, velocities, masses, dt, steps, 2, theta, epsilon, 2, G
        )
        expected = sequential_integrate(
            positions, velocities, masses, dt, steps, "barnes_hut",
            theta=theta, epsilon=epsilon, G=G,
        )
        self.assert_vectors_close(actual[0] + actual[1], expected[0] + expected[1])

    def test_rejects_invalid_arguments(self):
        valid_positions, valid_masses = [[0, 0, 0]], [1]
        invalid_acceleration_calls = (
            ((valid_positions, valid_masses, 0, 0, 1, 0.1, 1), ValueError),
            ((valid_positions, valid_masses, True, 0, 1, 0.1, 1), TypeError),
            ((valid_positions, valid_masses, 1, -1, 1, 0.1, 1), ValueError),
            ((valid_positions, valid_masses, 1, 0, 0, 0.1, 1), ValueError),
            ((valid_positions, valid_masses, 1, 0, 1, 0, 1), ValueError),
            ((valid_positions, valid_masses, 1, 0, 1, 0.1, 0), ValueError),
            (([[0, 0]], [1], 1, 0, 1, 0.1, 1), ValueError),
            ((valid_positions, [-1], 1, 0, 1, 0.1, 1), ValueError),
        )
        for args, error in invalid_acceleration_calls:
            with self.subTest(args=args), self.assertRaises(error):
                compute_accelerations(*args)

        for args in (
            (valid_positions, [[0, 0, 0]], valid_masses, 0, 1, 1, 0, 0.1, 1),
            (valid_positions, [[0, 0, 0]], valid_masses, 0.1, -1, 1, 0, 0.1, 1),
            (valid_positions, [[0, 0, 0]], valid_masses, 0.1, 1, 0, 0, 0.1, 1),
        ):
            with self.subTest(args=args), self.assertRaises((TypeError, ValueError)):
                parallel_integrate(*args)

    @staticmethod
    def assert_vectors_close(actual, expected, tolerance=1e-12):
        if len(actual) != len(expected):
            raise AssertionError(f"longitudes diferentes: {len(actual)} != {len(expected)}")
        for actual_vector, expected_vector in zip(actual, expected):
            for actual_value, expected_value in zip(actual_vector, expected_vector):
                if not math.isclose(actual_value, expected_value, rel_tol=tolerance, abs_tol=tolerance):
                    raise AssertionError(f"{actual_value} no coincide con {expected_value}")


if __name__ == "__main__":
    unittest.main()
