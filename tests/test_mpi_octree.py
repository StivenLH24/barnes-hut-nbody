"""Pruebas MPI para construcción de octrees locales con caja global común."""

import math
import unittest

from mpi4py import MPI

from mpi.partition import ParticleBlock, distribute_particles
from mpi.octree import LocalOctree


class LocalOctreeMPITests(unittest.TestCase):
    @staticmethod
    def _distribute(comm, positions, velocities=None, masses=None):
        rank = comm.Get_rank()
        if rank == 0:
            if velocities is None:
                velocities = tuple((0.0, 0.0, 0.0) for _ in positions)
            if masses is None:
                masses = tuple(1.0 for _ in positions)
        else:
            positions = velocities = masses = None
        return distribute_particles(comm, positions, velocities, masses)

    def _validate_node_recursively(self, tree, node):
        self.assertGreaterEqual(node.start, 0)
        self.assertLessEqual(node.start, node.end)
        self.assertLessEqual(node.end, tree.num_particles)
        local_offsets = tree.permutation[node.start:node.end]
        self.assertEqual(len(local_offsets), node.particle_count)
        self.assertEqual(len(local_offsets), len(set(local_offsets)))
        self.assertTrue(all(0 <= local_index < tree.num_particles for local_index in local_offsets))

        expected_mass = math.fsum(tree.masses[index] for index in local_offsets)
        self.assertAlmostEqual(node.mass, expected_mass)
        self.assertEqual(node.particle_count, len(local_offsets))
        if expected_mass == 0.0:
            expected_center = node.center
        else:
            expected_center = tuple(
                math.fsum(
                    tree.masses[index] * tree.positions[index][axis]
                    for index in local_offsets
                ) / expected_mass
                for axis in range(3)
            )
        for actual, expected in zip(node.center_of_mass, expected_center):
            self.assertAlmostEqual(actual, expected)

        children = [child for child in node.children if child is not None]
        if not children:
            return list(range(node.start, node.end))

        cursor = node.start
        covered = []
        for child in children:
            self.assertEqual(child.start, cursor)
            self.assertGreater(child.end, child.start)
            covered.extend(self._validate_node_recursively(tree, child))
            cursor = child.end
        self.assertEqual(cursor, node.end)
        self.assertEqual(covered, list(range(node.start, node.end)))
        return covered

    def test_local_octree_mass_center_indices_and_common_geometry(self):
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        positions = (
            (-2.0, -1.0, -3.0), (2.0, 1.0, 3.0), (0.0, 0.5, -0.5),
            (1.0, -0.5, 2.0), (-1.0, 0.25, 1.5), (0.75, 0.75, 0.75),
            (-0.25, -0.75, -1.0), (1.5, 0.0, -2.0), (0.5, -0.25, 1.0),
            (-1.5, 0.8, 2.5), (1.25, -0.9, -1.5), (0.2, 0.3, 0.4),
            (-0.8, 0.7, -0.2), (1.8, 0.9, 2.8), (-1.8, -0.9, -2.8),
            (0.9, -0.4, 1.7), (-0.6, 0.2, -1.7),
        ) if rank == 0 else None
        masses = tuple(float(index + 1) for index in range(17)) if rank == 0 else None
        block = self._distribute(comm, positions, masses=masses)
        tree = LocalOctree(block)

        self.assertEqual(tree.num_particles, len(block.indices))
        self.assertEqual(tree.global_indices, block.indices)
        self.assertIsNotNone(tree.root)
        self.assertEqual(tree.root.center, tree.cube_center)
        self.assertEqual(tree.root.size, tree.cube_size)
        covered_local_offsets = self._validate_node_recursively(tree, tree.root)
        self.assertEqual(sorted(covered_local_offsets), list(range(tree.num_particles)))

        for local_index, global_index in enumerate(tree.global_indices):
            self.assertEqual(tree.local_index_for_global(global_index), local_index)
            permuted_position = tree.permuted_position_for_local(local_index)
            self.assertEqual(tree.inverse_permutation[local_index], permuted_position)
            self.assertEqual(
                tree.permuted_position_for_global(global_index), permuted_position
            )
            self.assertEqual(
                tree.global_index_at_permuted_position(permuted_position), global_index
            )

        # Un rango de prueba con un subconjunto permite comprobar el caso remoto
        # incluso cuando esta batería se ejecuta con un único proceso MPI.
        subset = ParticleBlock(
            indices=block.indices[:1],
            positions=block.positions[:1],
            velocities=block.velocities[:1],
            masses=block.masses[:1],
            keys=block.keys[:1],
            global_count=block.global_count,
            bounds=block.bounds,
            counts=block.counts,
        )
        subset_tree = LocalOctree(subset)
        remote_global_index = next(
            index for index in range(block.global_count)
            if subset_tree.local_index_for_global(index) is None
        )
        self.assertIsNone(subset_tree.local_index_for_global(remote_global_index))
        self.assertIsNone(subset_tree.permuted_position_for_global(remote_global_index))
        local_mass = sum(block.masses)
        self.assertAlmostEqual(tree.root.mass, local_mass)
        for axis in range(3):
            expected_local_com = sum(
                mass * position[axis]
                for position, mass in zip(block.positions, block.masses)
            ) / local_mass
            self.assertAlmostEqual(tree.root.center_of_mass[axis], expected_local_com)

        gathered_geometry = comm.allgather((tree.global_bounds, tree.cube_center, tree.cube_size))
        self.assertTrue(all(geometry == gathered_geometry[0] for geometry in gathered_geometry))
        total_mass = comm.allreduce(tree.root.mass, op=MPI.SUM)
        if rank == 0:
            self.assertAlmostEqual(total_mass, sum(masses))
        global_weighted_coordinates = tuple(
            comm.allreduce(
                sum(mass * position[axis] for position, mass in zip(block.positions, block.masses)),
                op=MPI.SUM,
            )
            for axis in range(3)
        )
        reduced_global_center = tuple(value / total_mass for value in global_weighted_coordinates)
        if rank == 0:
            expected_global_center = tuple(
                sum(mass * position[axis] for position, mass in zip(positions, masses)) / sum(masses)
                for axis in range(3)
            )
            for actual, expected in zip(reduced_global_center, expected_global_center):
                self.assertAlmostEqual(actual, expected)

        tree_global_indices = tuple(
            tree.global_index_at_permuted_position(permuted_index)
            for permuted_index in range(tree.num_particles)
        )
        gathered_indices = [
            index for rank_indices in comm.allgather(tree_global_indices) for index in rank_indices
        ]
        self.assertEqual(sorted(gathered_indices), list(range(17)))
        self.assertEqual(len(gathered_indices), len(set(gathered_indices)))

    def test_cube_contains_global_extreme_particles(self):
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        if rank == 0:
            positions = ((-5.0, 1.0, 4.0), (7.0, -3.0, -2.0), (0.0, 0.0, 0.0))
        else:
            positions = None
        block = self._distribute(comm, positions)
        tree = LocalOctree(block)
        half_size = tree.cube_size / 2.0
        for position in block.positions:
            for axis in range(3):
                self.assertLessEqual(tree.cube_center[axis] - half_size, position[axis])
                self.assertGreaterEqual(tree.cube_center[axis] + half_size, position[axis])
        extrema = comm.allgather((tree.cube_center, tree.cube_size))
        self.assertTrue(all(value == extrema[0] for value in extrema))

    def test_coincident_particles_terminate_as_local_leaves(self):
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        if rank == 0:
            positions = ((3.0, -2.0, 7.0),) * 20
            masses = tuple(float(index + 1) for index in range(20))
        else:
            positions = masses = None
        block = self._distribute(comm, positions, masses=masses)
        tree = LocalOctree(block)
        if tree.root is not None:
            self.assertTrue(tree.root.is_leaf)
            self.assertEqual(tree.root.particle_count, len(block.indices))
            self.assertAlmostEqual(tree.root.mass, sum(block.masses))
            self.assertEqual(tree.root.center_of_mass, (3.0, -2.0, 7.0))

    def test_processes_without_particles_keep_geometry_and_have_empty_root(self):
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
        if size <= 1:
            self.skipTest("Esta condición requiere más procesos que partículas.")
        count = size - 1
        if rank == 0:
            positions = tuple((float(index), 0.0, 0.0) for index in range(count))
        else:
            positions = None
        block = self._distribute(comm, positions)
        tree = LocalOctree(block)
        self.assertEqual(len(block.indices), block.counts[rank])
        self.assertEqual(tree.num_particles, block.counts[rank])
        if not block.indices:
            self.assertIsNone(tree.root)
        else:
            self.assertIsNotNone(tree.root)
            self.assertAlmostEqual(tree.root.mass, sum(block.masses))
        geometries = comm.allgather((tree.cube_center, tree.cube_size, tree.global_bounds))
        self.assertTrue(all(geometry == geometries[0] for geometry in geometries))

    def test_depth_and_minimum_cell_size_controls(self):
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        if rank == 0:
            positions = ((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
        else:
            positions = None
        block = self._distribute(comm, positions)
        if not block.indices:
            self.skipTest("El proceso no recibió partículas.")
        depth_limited = LocalOctree(block, max_depth=0)
        size_limited = LocalOctree(block, min_cell_size=10.0)
        self.assertTrue(depth_limited.root.is_leaf)
        self.assertTrue(size_limited.root.is_leaf)


if __name__ == "__main__":
    unittest.main()
