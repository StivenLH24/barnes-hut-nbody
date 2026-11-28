"""Validación numérica del cálculo de aceleraciones distribuido MPI/LET."""

import math
import unittest

from mpi4py import MPI

from mpi.accelerations import compute_local_accelerations
from mpi.diagnostics import MPIDiagnostics
from mpi.morton_cost import MortonCostConfig
from mpi.octree import LocalOctree
from mpi.partition import distribute_particles
from python.sequential.barnes_hut import compute_accelerations as sequential_barnes_hut
from python.sequential.direct_force import compute_accelerations as direct_force
from python.sequential.octree import Octree


class MPIAccelerationTests(unittest.TestCase):
    @staticmethod
    def _configuration(count):
        positions = [
            (-2.0, -1.0, -0.5), (2.0, 1.0, 0.5),
            (-1.75, -0.85, -0.45), (-1.5, -1.1, -0.25),
            (1.75, 0.85, 0.45), (1.5, 1.1, 0.25),
            (0.0, 1.8, -1.0), (0.0, -1.8, 1.0),
            (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
        ]
        while len(positions) < count:
            index = len(positions)
            positions.append((
                -1.9 + 3.8 * ((index * 7) % 17) / 16,
                -1.7 + 3.4 * ((index * 11) % 19) / 18,
                -1.3 + 2.6 * ((index * 5) % 13) / 12,
            ))
        positions = positions[:count]
        masses = [0.0 if index % 6 == 0 else 0.4 + 0.17 * index for index in range(count)]
        return tuple(positions), tuple(masses)

    def _run_distributed(self, comm, positions, masses, theta, epsilon, G=1.3,
                         remote_method="tree"):
        rank = comm.Get_rank()
        if rank == 0:
            velocities = tuple((0.0, 0.0, 0.0) for _ in positions)
            block = distribute_particles(comm, positions, velocities, masses)
        else:
            block = distribute_particles(comm)
        tree = LocalOctree(block)
        result = compute_local_accelerations(
            comm, tree, theta, G=G, epsilon=epsilon, remote_method=remote_method
        )
        gathered = comm.gather((result.indices, result.accelerations), root=0)

        if rank != 0:
            return None
        reconstructed = [None] * len(positions)
        seen = []
        for indices, accelerations in gathered:
            self.assertEqual(len(indices), len(accelerations))
            for global_id, acceleration in zip(indices, accelerations):
                seen.append(global_id)
                reconstructed[global_id] = acceleration
        self.assertEqual(sorted(seen), list(range(len(positions))))
        self.assertEqual(len(seen), len(set(seen)))
        self.assertTrue(all(acceleration is not None for acceleration in reconstructed))
        return tuple(tuple(vector) for vector in reconstructed)

    def _assert_vectors_close(self, actual, expected, places=12):
        self.assertEqual(len(actual), len(expected))
        for actual_vector, expected_vector in zip(actual, expected):
            for actual_component, expected_component in zip(actual_vector, expected_vector):
                self.assertAlmostEqual(actual_component, expected_component, places=places)

    @staticmethod
    def _relative_l2_error(actual, expected):
        numerator = math.sqrt(math.fsum(
            (actual[index][axis] - expected[index][axis]) ** 2
            for index in range(len(actual)) for axis in range(3)
        ))
        denominator = math.sqrt(math.fsum(
            expected[index][axis] ** 2
            for index in range(len(expected)) for axis in range(3)
        ))
        return numerator / denominator if denominator else numerator

    def test_single_process_matches_sequential_and_direct_at_theta_zero(self):
        comm = MPI.COMM_SELF
        positions, masses = self._configuration(10)
        actual = self._run_distributed(comm, positions, masses, theta=0.0, epsilon=0.035)
        expected_bh = sequential_barnes_hut(
            Octree(positions, masses), theta=0.0, G=1.3, epsilon=0.035
        )
        expected_direct = direct_force(positions, masses, G=1.3, epsilon=0.035)
        self._assert_vectors_close(actual, expected_bh)
        self._assert_vectors_close(actual, expected_direct)

    def test_distributed_theta_zero_matches_sequential_and_direct(self):
        comm = MPI.COMM_WORLD
        positions, masses = self._configuration(2 * comm.Get_size() + 3)
        actual = self._run_distributed(
            comm, positions, masses, theta=0.0, epsilon=0.02, G=0.8
        )
        if comm.Get_rank() == 0:
            expected_bh = sequential_barnes_hut(
                Octree(positions, masses), theta=0.0, G=0.8, epsilon=0.02
            )
            expected_direct = direct_force(positions, masses, G=0.8, epsilon=0.02)
            self._assert_vectors_close(actual, expected_bh)
            self._assert_vectors_close(actual, expected_direct)

    def test_positive_theta_and_multiple_epsilon_values_are_finite_and_comparable(self):
        comm = MPI.COMM_WORLD
        positions, masses = self._configuration(2 * comm.Get_size() + 3)
        for theta, epsilon in ((0.25, 0.015), (0.55, 0.08)):
            with self.subTest(theta=theta, epsilon=epsilon):
                actual = self._run_distributed(comm, positions, masses, theta, epsilon)
                if comm.Get_rank() == 0:
                    expected = sequential_barnes_hut(
                        Octree(positions, masses), theta, G=1.3, epsilon=epsilon
                    )
                    self.assertTrue(all(
                        math.isfinite(value) for vector in actual for value in vector
                    ))
                    self.assertLessEqual(
                        self._relative_l2_error(actual, expected), 0.03,
                        "LET local/remoto debe concordar con Barnes-Hut secuencial "
                        "dentro del 3% relativo L2 para estos casos pequeños.",
                    )

    def test_remote_octree_and_flat_reference_match_at_theta_zero(self):
        comm = MPI.COMM_WORLD
        positions, masses = self._configuration(3 * comm.Get_size() + 5)
        tree_result = self._run_distributed(
            comm, positions, masses, theta=0.0, epsilon=0.035,
            remote_method="tree",
        )
        flat_result = self._run_distributed(
            comm, positions, masses, theta=0.0, epsilon=0.035,
            remote_method="flat",
        )
        if comm.Get_rank() == 0:
            self._assert_vectors_close(tree_result, flat_result, places=11)
            expected = direct_force(positions, masses, G=1.3, epsilon=0.035)
            self._assert_vectors_close(tree_result, expected, places=11)

    def test_reusable_plan_matches_previous_per_target_remote_walk(self):
        comm = MPI.COMM_WORLD
        positions, masses = self._configuration(4 * comm.Get_size() + 7)
        for theta, epsilon in ((0.0, 0.035), (0.42, 0.027)):
            with self.subTest(theta=theta, epsilon=epsilon):
                optimized = self._run_distributed(
                    comm, positions, masses, theta=theta, epsilon=epsilon,
                    remote_method="tree",
                )
                reference = self._run_distributed(
                    comm, positions, masses, theta=theta, epsilon=epsilon,
                    remote_method="tree_reference",
                )
                if comm.Get_rank() == 0:
                    self._assert_vectors_close(optimized, reference, places=12)

    def test_remote_octree_positive_theta_matches_flat_and_sequential(self):
        comm = MPI.COMM_WORLD
        positions, masses = self._configuration(3 * comm.Get_size() + 5)
        theta = 0.35
        epsilon = 0.04
        tree_result = self._run_distributed(
            comm, positions, masses, theta=theta, epsilon=epsilon,
            remote_method="tree",
        )
        flat_result = self._run_distributed(
            comm, positions, masses, theta=theta, epsilon=epsilon,
            remote_method="flat",
        )
        if comm.Get_rank() == 0:
            sequential = sequential_barnes_hut(
                Octree(positions, masses), theta, G=1.3, epsilon=epsilon
            )
            tree_error = self._relative_l2_error(tree_result, sequential)
            flat_error = self._relative_l2_error(flat_result, sequential)
            # Igual umbral que las pruebas Barnes-Hut MPI existentes para esta
            # familia de casos; no se amplía para favorecer la jerarquía nueva.
            self.assertLessEqual(tree_error, 0.03)
            self.assertLessEqual(flat_error, 0.03)
            self.assertLessEqual(
                self._relative_l2_error(tree_result, flat_result), 0.03
            )

    def test_uneven_partition_preserves_global_id_acceleration_pairs(self):
        comm = MPI.COMM_WORLD
        if comm.Get_size() == 1:
            self.skipTest("La distribución desigual requiere varios rangos.")
        count = 2 * comm.Get_size() + 1
        positions, masses = self._configuration(count)
        rank = comm.Get_rank()
        if rank == 0:
            block = distribute_particles(
                comm, positions, ((0.0, 0.0, 0.0),) * count, masses
            )
        else:
            block = distribute_particles(comm)
        tree = LocalOctree(block)
        local_result = compute_local_accelerations(comm, tree, theta=0.0, epsilon=0.04)
        counts = comm.allgather(len(local_result.indices))
        self.assertNotEqual(len(set(counts)), 1)
        self.assertEqual(local_result.indices, block.indices)
        self.assertEqual(len(local_result.indices), len(local_result.accelerations))
        gathered_ids = [index for part in comm.allgather(local_result.indices) for index in part]
        self.assertEqual(sorted(gathered_ids), list(range(count)))
        self.assertEqual(len(gathered_ids), len(set(gathered_ids)))

    def test_empty_local_partitions_are_supported(self):
        comm = MPI.COMM_WORLD
        if comm.Get_size() == 1:
            self.skipTest("Una partición vacía requiere más rangos que partículas.")
        count = comm.Get_size() - 1
        positions, masses = self._configuration(count)
        rank = comm.Get_rank()
        if rank == 0:
            block = distribute_particles(
                comm, positions, ((0.0, 0.0, 0.0),) * count, masses
            )
        else:
            block = distribute_particles(comm)
        tree = LocalOctree(block)
        result = compute_local_accelerations(comm, tree, theta=0.0, epsilon=0.025)
        self.assertEqual(len(result.indices), block.counts[rank])
        self.assertEqual(len(result.accelerations), block.counts[rank])
        if not result.indices:
            self.assertEqual(result.accelerations, ())
        gathered = comm.gather((result.indices, result.accelerations), root=0)
        if rank == 0:
            actual = [None] * count
            for indices, accelerations in gathered:
                for global_id, acceleration in zip(indices, accelerations):
                    actual[global_id] = acceleration
            expected = direct_force(positions, masses, epsilon=0.025)
            self._assert_vectors_close(actual, expected)

    def test_morton_interval_cost_sampling_is_reproducible_and_numerically_inert(self):
        comm = MPI.COMM_WORLD
        count = 5 * comm.Get_size() + 3
        positions, masses = self._configuration(count)
        plain = self._run_distributed(
            comm, positions, masses, theta=0.31, epsilon=0.027, G=1.1
        )

        def run_instrumented():
            if comm.Get_rank() == 0:
                velocities = tuple((0.0, 0.0, 0.0) for _ in positions)
                block = distribute_particles(comm, positions, velocities, masses)
            else:
                block = distribute_particles(comm)
            tree = LocalOctree(block)
            diagnostics = MPIDiagnostics(
                morton_cost_config=MortonCostConfig(
                    interval_bits=3, samples_per_interval=2
                )
            )
            result = compute_local_accelerations(
                comm, tree, theta=0.31, G=1.1, epsilon=0.027,
                diagnostics=diagnostics,
            )
            gathered = comm.gather(
                (result.indices, result.accelerations,
                 diagnostics.metrics["morton_interval_costs"]),
                root=0,
            )
            if comm.Get_rank() != 0:
                return None
            reconstructed = [None] * count
            for indices, accelerations, _ in gathered:
                for global_id, acceleration in zip(indices, accelerations):
                    reconstructed[global_id] = acceleration
            return tuple(reconstructed), tuple(item[2] for item in gathered)

        first = run_instrumented()
        second = run_instrumented()
        if comm.Get_rank() != 0:
            return
        first_state, first_costs = first
        second_state, second_costs = second

        self._assert_vectors_close(first_state, plain, places=12)
        self._assert_vectors_close(second_state, plain, places=12)
        self.assertEqual(first_costs, second_costs)
        self.assertEqual(len(first_costs), comm.Get_size())
        interval_count = 8
        for rank_costs in first_costs:
            self.assertEqual(len(rank_costs), interval_count)
        for bin_index in range(interval_count):
            entries = [rank_costs[bin_index] for rank_costs in first_costs]
            local_particles = sum(item["local_particles"] for item in entries)
            local_samples = sum(item["local_sampled_targets"] for item in entries)
            observed = sum(item["local_remote_evaluations_observed"] for item in entries)
            estimated = sum(item["local_estimated_remote_evaluations"] for item in entries)
            self.assertEqual(local_particles, entries[0]["global_particles"])
            self.assertEqual(local_samples, entries[0]["global_sampled_targets"])
            self.assertEqual(observed, entries[0]["global_remote_evaluations_observed"])
            if local_samples:
                expected_estimate = observed / local_samples * local_particles
                self.assertAlmostEqual(estimated, expected_estimate)
            else:
                self.assertEqual(local_particles, 0)
                self.assertEqual(estimated, 0.0)


if __name__ == "__main__":
    unittest.main()
