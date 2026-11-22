"""Pruebas unitarias y distribuídas de la partición Morton MPI."""

import unittest
from dataclasses import replace

from mpi4py import MPI

from mpi.partition import (
    distribute_particles,
    gather_particles,
    global_bounds,
    morton_key,
    order_particles,
    partition_counts,
    ParticleBlock,
)


class MortonPartitionUnitTests(unittest.TestCase):
    def test_morton_corners_and_degenerate_axes(self):
        bounds = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        self.assertEqual(morton_key((0, 0, 0), bounds), 0)
        self.assertEqual(morton_key((1, 1, 1), bounds), (1 << 63) - 1)
        degenerate = ((2.0, 3.0, 4.0), (2.0, 3.0, 4.0))
        self.assertEqual(morton_key((2, 3, 4), degenerate), 0)

    def test_order_is_deterministic_and_preserves_original_indices(self):
        positions = ((1, 0, 0), (0, 0, 0), (1, 0, 0), (0.5, 0.5, 0.5))
        velocities = tuple((i, i + 1, i + 2) for i in range(len(positions)))
        masses = (0.1, 0.2, 0.3, 0.4)
        first = order_particles(positions, velocities, masses)
        second = order_particles(positions, velocities, masses)
        self.assertEqual(first, second)
        self.assertEqual(sorted(first["indices"]), list(range(len(positions))))
        for sorted_index, original_index in enumerate(first["indices"]):
            self.assertEqual(first["positions"][sorted_index], positions[original_index])
            self.assertEqual(first["velocities"][sorted_index], velocities[original_index])
            self.assertEqual(first["masses"][sorted_index], masses[original_index])

    def test_duplicate_positions_and_keys_have_stable_index_ties(self):
        positions = ((0, 0, 0), (0, 0, 0), (1, 1, 1), (1, 1, 1))
        ordered = order_particles(positions, ((0, 0, 0),) * 4, (1, 1, 1, 1))
        self.assertEqual(ordered["indices"], (0, 1, 2, 3))
        self.assertEqual(ordered["keys"][0], ordered["keys"][1])
        self.assertEqual(ordered["keys"][2], ordered["keys"][3])

    def test_nondivisible_counts_and_empty_ranks(self):
        self.assertEqual(partition_counts(10, 4), (3, 3, 2, 2))
        self.assertEqual(partition_counts(3, 8), (1, 1, 1, 0, 0, 0, 0, 0))
        self.assertEqual(partition_counts(0, 4), (0, 0, 0, 0))

    def test_empty_global_bounds(self):
        self.assertEqual(global_bounds(()), ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))


class MPIDistributionTests(unittest.TestCase):
    def test_distribution_and_reconstruction_for_current_world(self):
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
        count = 13 if size > 1 else 7
        if rank == 0:
            positions = tuple((float(i % 4), float(i // 4), float(i % 3)) for i in range(count))
            velocities = tuple((i + 0.1, i + 0.2, i + 0.3) for i in range(count))
            masses = tuple(i + 1.0 for i in range(count))
        else:
            positions = velocities = masses = None
        block = distribute_particles(comm, positions, velocities, masses)
        self.assertEqual(len(block.indices), block.counts[rank])
        self.assertEqual(sum(block.counts), count)
        all_indices = [index for part in comm.allgather(block.indices) for index in part]
        self.assertEqual(sorted(all_indices), list(range(count)))
        ordered_keys = [key for part in comm.allgather(block.keys) for key in part]
        self.assertEqual(ordered_keys, sorted(ordered_keys))
        reconstructed = gather_particles(comm, block)
        if rank == 0:
            self.assertEqual(reconstructed, (positions, velocities, masses))

    def test_distribution_handles_more_ranks_than_particles(self):
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
        if size <= 1:
            self.skipTest("Esta condición requiere al menos dos procesos MPI.")
        count = max(1, size - 1)
        if rank == 0:
            positions = tuple((float(i), 0.0, 0.0) for i in range(count))
            velocities = tuple((0.0, float(i), 0.0) for i in range(count))
            masses = tuple(1.0 for _ in range(count))
        else:
            positions = velocities = masses = None
        block = distribute_particles(comm, positions, velocities, masses)
        self.assertEqual(sum(block.counts), count)
        self.assertEqual(len(block.indices), block.counts[rank])
        gathered = gather_particles(comm, block)
        if rank == 0:
            self.assertEqual(len(gathered[0]), count)

    def test_root_input_error_is_communicated_to_every_rank(self):
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        if rank == 0:
            positions = ((0.0, 0.0, 0.0),)
            velocities = ((0.0, 0.0, 0.0),)
            masses = (-1.0,)
        else:
            positions = velocities = masses = None
        try:
            distribute_particles(comm, positions, velocities, masses)
        except ValueError as error:
            message = str(error)
        else:
            self.fail("Todos los rangos deben recibir el error de validación del raíz.")
        messages = comm.allgather(message)
        self.assertEqual(len(set(messages)), 1)
        self.assertIn("masas", messages[0])

    def test_gather_rejects_inconsistent_local_lengths(self):
        comm = MPI.COMM_WORLD
        if comm.Get_rank() == 0:
            base = ParticleBlock(
                indices=(0, 1), positions=((0, 0, 0),),
                velocities=((0, 0, 0), (1, 1, 1)), masses=(1.0, 1.0),
                keys=(0, 1), global_count=2, bounds=((0, 0, 0), (1, 1, 1)),
                counts=(2,),
            )
        else:
            base = ParticleBlock(
                indices=(), positions=(), velocities=(), masses=(), keys=(),
                global_count=2, bounds=((0, 0, 0), (1, 1, 1)), counts=(0,),
            )
        with self.assertRaisesRegex(ValueError, "igual longitud"):
            gather_particles(comm, base)

    def test_gather_rejects_duplicate_local_indices(self):
        comm = MPI.COMM_WORLD
        if comm.Get_rank() == 0:
            base = ParticleBlock(
                indices=(0, 0), positions=((0, 0, 0), (1, 1, 1)),
                velocities=((0, 0, 0), (1, 1, 1)), masses=(1.0, 1.0),
                keys=(0, 1), global_count=2, bounds=((0, 0, 0), (1, 1, 1)),
                counts=(2,),
            )
        else:
            base = ParticleBlock(
                indices=(), positions=(), velocities=(), masses=(), keys=(),
                global_count=2, bounds=((0, 0, 0), (1, 1, 1)), counts=(0,),
            )
        with self.assertRaisesRegex(ValueError, "únicos"):
            gather_particles(comm, base)

    def test_gather_rejects_negative_and_out_of_range_indices(self):
        comm = MPI.COMM_WORLD
        if comm.Get_rank() == 0:
            base = ParticleBlock(
                indices=(-1,), positions=((0, 0, 0),), velocities=((0, 0, 0),),
                masses=(1.0,), keys=(0,), global_count=2,
                bounds=((0, 0, 0), (1, 1, 1)), counts=(1,),
            )
        else:
            base = ParticleBlock(
                indices=(), positions=(), velocities=(), masses=(), keys=(),
                global_count=2, bounds=((0, 0, 0), (1, 1, 1)), counts=(0,),
            )
        with self.assertRaisesRegex(ValueError, "fuera del rango"):
            gather_particles(comm, base)
        outside = replace(
            base,
            indices=(2,) if comm.Get_rank() == 0 else (),
            positions=((0, 0, 0),) if comm.Get_rank() == 0 else (),
            velocities=((0, 0, 0),) if comm.Get_rank() == 0 else (),
            masses=(1.0,) if comm.Get_rank() == 0 else (),
            keys=(0,) if comm.Get_rank() == 0 else (),
        )
        with self.assertRaisesRegex(ValueError, "fuera del rango"):
            gather_particles(comm, outside)

    def test_validated_gather_reconstructs_original_order(self):
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        count = max(1, comm.Get_size() * 2 + 1)
        if rank == 0:
            positions = tuple((float(i % 3), float(i), float(i % 2)) for i in range(count))
            velocities = tuple((i + 0.1, i + 0.2, i + 0.3) for i in range(count))
            masses = tuple(i + 1.0 for i in range(count))
        else:
            positions = velocities = masses = None
        block = distribute_particles(comm, positions, velocities, masses)
        reconstructed = gather_particles(comm, block)
        if rank == 0:
            self.assertEqual(reconstructed, (positions, velocities, masses))


if __name__ == "__main__":
    unittest.main()
