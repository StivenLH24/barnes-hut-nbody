"""Pruebas para los registros de fuentes del Local Essential Tree."""

import math
import unittest

from mpi.let import (
    AggregateNodeRecord,
    LETRecordKind,
    ParticleRecord,
    build_let_for_receiver,
)
from mpi.octree import LocalOctree
from mpi.partition import ParticleBlock


class LETRecordTests(unittest.TestCase):
    @staticmethod
    def _source_tree(positions=None, masses=None):
        if positions is None:
            positions = (
                (0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
                (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1),
            )
        if masses is None:
            masses = tuple(float(index + 1) for index in range(len(positions)))
        block = ParticleBlock(
            indices=tuple(10 + 3 * index for index in range(len(positions))),
            positions=tuple(positions),
            velocities=tuple((0.0, 0.0, 0.0) for _ in positions),
            masses=tuple(masses),
            keys=tuple(range(len(positions))),
            global_count=100,
            bounds=((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
            counts=(len(positions),),
        )
        return LocalOctree(block)

    @staticmethod
    def _all_nodes(tree):
        if tree.root is None:
            return ()
        nodes = []
        stack = [tree.root]
        while stack:
            node = stack.pop()
            nodes.append(node)
            stack.extend(child for child in reversed(node.children) if child is not None)
        return tuple(nodes)

    def _represented_global_ids(self, tree, records):
        represented = []
        nodes = self._all_nodes(tree)
        for record in records:
            if isinstance(record, ParticleRecord):
                represented.append(record.global_id)
                continue
            self.assertIsInstance(record, AggregateNodeRecord)
            matches = [
                node for node in nodes
                if (
                    node.center == record.center
                    and node.size == record.size
                    and node.mass == record.mass
                    and node.center_of_mass == record.center_of_mass
                )
            ]
            self.assertEqual(len(matches), 1)
            node = matches[0]
            for permuted_position in range(node.start, node.end):
                local_index = tree.permutation[permuted_position]
                represented.append(tree.global_indices[local_index])
        return represented

    def test_valid_aggregate_node_record(self):
        record = AggregateNodeRecord(
            center=(1, 2.5, -3),
            size=4,
            mass=2.25,
            center_of_mass=(0.5, 1.5, -2.5),
            owner_rank=3,
        )
        self.assertEqual(record.center, (1.0, 2.5, -3.0))
        self.assertEqual(record.size, 4.0)
        self.assertEqual(record.mass, 2.25)
        self.assertEqual(record.center_of_mass, (0.5, 1.5, -2.5))
        self.assertEqual(record.owner_rank, 3)

    def test_valid_particle_record(self):
        record = ParticleRecord(global_id=17, position=(1, 2, 3), mass=0.5, owner_rank=2)
        self.assertEqual(record.global_id, 17)
        self.assertEqual(record.position, (1.0, 2.0, 3.0))
        self.assertEqual(record.mass, 0.5)
        self.assertEqual(record.owner_rank, 2)

    def test_particle_record_accepts_zero_mass(self):
        record = ParticleRecord(global_id=17, position=(1, 2, 3), mass=0.0, owner_rank=2)
        self.assertEqual(record.mass, 0.0)

    def test_rejects_wrong_position_dimensions(self):
        with self.assertRaisesRegex(ValueError, "center.*tres"):
            AggregateNodeRecord((0, 1), 1.0, 1.0, (0, 0, 0), 0)
        with self.assertRaisesRegex(ValueError, "center_of_mass.*tres"):
            AggregateNodeRecord((0, 0, 0), 1.0, 1.0, (0, 1, 2, 3), 0)
        with self.assertRaisesRegex(ValueError, "position.*tres"):
            ParticleRecord(0, (0, 1), 1.0, 0)

    def test_rejects_non_finite_coordinates_size_and_mass(self):
        invalid_values = (math.nan, math.inf, -math.inf)
        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "finito"):
                    ParticleRecord(0, (value, 0, 0), 1.0, 0)
                with self.assertRaisesRegex(ValueError, "finito"):
                    AggregateNodeRecord((0, 0, 0), 1.0, 1.0, (0, value, 0), 0)
        with self.assertRaisesRegex(ValueError, "size.*finito"):
            AggregateNodeRecord((0, 0, 0), math.inf, 1.0, (0, 0, 0), 0)
        with self.assertRaisesRegex(ValueError, "mass.*finito"):
            ParticleRecord(0, (0, 0, 0), math.nan, 0)

    def test_rejects_non_positive_masses_and_node_sizes(self):
        for mass in (0.0, -1.0):
            with self.subTest(mass=mass):
                with self.assertRaisesRegex(ValueError, "mass.*mayor que cero"):
                    AggregateNodeRecord((0, 0, 0), 1.0, mass, (0, 0, 0), 0)
        with self.assertRaisesRegex(ValueError, "mass.*no negativo"):
            ParticleRecord(0, (0, 0, 0), -1.0, 0)
        for size in (0.0, -1.0):
            with self.subTest(size=size):
                with self.assertRaisesRegex(ValueError, "size.*mayor que cero"):
                    AggregateNodeRecord((0, 0, 0), size, 1.0, (0, 0, 0), 0)

    def test_rejects_invalid_global_ids_and_owner_ranks(self):
        for value in (-1,):
            with self.subTest(global_id=value):
                with self.assertRaisesRegex(ValueError, "global_id.*no negativo"):
                    ParticleRecord(value, (0, 0, 0), 1.0, 0)
        for value in (True, 1.5):
            with self.subTest(global_id=value):
                with self.assertRaisesRegex(TypeError, "global_id.*entero"):
                    ParticleRecord(value, (0, 0, 0), 1.0, 0)
        for value in (-1,):
            with self.subTest(owner_rank=value):
                with self.assertRaisesRegex(ValueError, "owner_rank.*no negativo"):
                    AggregateNodeRecord((0, 0, 0), 1.0, 1.0, (0, 0, 0), value)
        for value in (False, 0.5):
            with self.subTest(owner_rank=value):
                with self.assertRaisesRegex(TypeError, "owner_rank.*entero"):
                    ParticleRecord(0, (0, 0, 0), 1.0, value)

    def test_buffer_fields_have_distinct_tags_and_preserve_integer_fields(self):
        node = AggregateNodeRecord((1, 2, 3), 4, 5, (6, 7, 8), 9)
        particle = ParticleRecord(10, (11, 12, 13), 14, 15)
        node_fields = node.to_buffer_fields()
        particle_fields = particle.to_buffer_fields()

        self.assertEqual(node_fields, (int(LETRecordKind.AGGREGATE_NODE), 9, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0))
        self.assertEqual(particle_fields, (int(LETRecordKind.PARTICLE), 15, 10, 11.0, 12.0, 13.0, 14.0))
        self.assertNotEqual(node_fields[0], particle_fields[0])
        self.assertIsInstance(node_fields[1], int)
        self.assertIsInstance(particle_fields[2], int)

    def test_accepts_root_aggregate_for_distant_receiver_and_respects_theta(self):
        tree = self._source_tree()
        receiver = ((10.0, 10.0, 10.0), (11.0, 11.0, 11.0))
        tree_permutation_before = tuple(tree.permutation)
        root_values_before = (tree.root.mass, tree.root.center_of_mass, tree.root.children.copy())

        coarse = build_let_for_receiver(tree, receiver, theta=0.1, owner_rank=4)
        strict = build_let_for_receiver(tree, receiver, theta=0.01, owner_rank=4)

        self.assertEqual(len(coarse), 1)
        self.assertIsInstance(coarse[0], AggregateNodeRecord)
        self.assertEqual(coarse[0].center, tree.root.center)
        self.assertEqual(coarse[0].owner_rank, 4)
        self.assertTrue(all(isinstance(record, ParticleRecord) for record in strict))
        self.assertEqual(len(strict), tree.num_particles)
        self.assertEqual(tuple(tree.permutation), tree_permutation_before)
        self.assertEqual(
            (tree.root.mass, tree.root.center_of_mass, tree.root.children), root_values_before
        )

    def test_intersecting_nodes_are_opened_before_acceptance(self):
        tree = self._source_tree()
        receiver = ((-0.1, -0.1, -0.1), (0.1, 0.1, 0.1))
        records = build_let_for_receiver(tree, receiver, theta=100.0, owner_rank=2)

        self.assertTrue(any(isinstance(record, ParticleRecord) for record in records))
        for record in records:
            if not isinstance(record, AggregateNodeRecord):
                continue
            half_size = record.size / 2.0
            node_lower = tuple(value - half_size for value in record.center)
            node_upper = tuple(value + half_size for value in record.center)
            self.assertFalse(all(
                node_lower[axis] <= receiver[1][axis]
                and node_upper[axis] >= receiver[0][axis]
                for axis in range(3)
            ))

    def test_opening_to_leaves_uses_global_ids_from_permuted_particles(self):
        tree = self._source_tree()
        receiver = ((10.0, 10.0, 10.0), (11.0, 11.0, 11.0))
        records = build_let_for_receiver(tree, receiver, theta=0.0, owner_rank=6)

        self.assertTrue(all(isinstance(record, ParticleRecord) for record in records))
        self.assertEqual(
            [record.global_id for record in records],
            [
                tree.global_indices[tree.permutation[position]]
                for node in self._all_nodes(tree) if node.is_leaf
                for position in range(node.start, node.end)
            ],
        )
        self.assertEqual({record.owner_rank for record in records}, {6})

    def test_zero_minimum_distance_does_not_aggregate(self):
        tree = self._source_tree()
        center = tree.root.center_of_mass
        receiver = (center, center)
        records = build_let_for_receiver(tree, receiver, theta=100.0, owner_rank=1)

        self.assertFalse(any(
            isinstance(record, AggregateNodeRecord)
            and record.center == tree.root.center
            and record.size == tree.root.size
            for record in records
        ))

    def test_empty_receiver_and_empty_sender_tree_return_empty_collections(self):
        tree = self._source_tree()
        self.assertEqual(build_let_for_receiver(tree, None, theta=0.5, owner_rank=0), ())

        empty_block = ParticleBlock(
            indices=(), positions=(), velocities=(), masses=(), keys=(),
            global_count=0, bounds=((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), counts=(0,),
        )
        empty_tree = LocalOctree(empty_block)
        self.assertEqual(
            build_let_for_receiver(
                empty_tree,
                ((10.0, 10.0, 10.0), (11.0, 11.0, 11.0)),
                theta=0.5,
                owner_rank=0,
            ),
            (),
        )

    def test_mixed_sources_cover_every_emitter_particle_once(self):
        tree = self._source_tree()
        receiver = ((-0.1, -0.1, -0.1), (0.1, 0.1, 0.1))
        records = build_let_for_receiver(tree, receiver, theta=100.0, owner_rank=3)
        represented = self._represented_global_ids(tree, records)

        expected = sorted(tree.global_indices)
        self.assertEqual(sorted(represented), expected)
        self.assertEqual(len(represented), len(set(represented)))
        self.assertEqual({record.owner_rank for record in records}, {3})
        self.assertTrue(any(isinstance(record, AggregateNodeRecord) for record in records))
        self.assertTrue(any(isinstance(record, ParticleRecord) for record in records))

    def test_let_preserves_mixed_zero_and_positive_mass_particles(self):
        tree = self._source_tree(masses=(0.0, 1.0, 0.0, 2.0, 3.0, 0.0, 4.0, 5.0))
        records = build_let_for_receiver(
            tree,
            ((10.0, 10.0, 10.0), (11.0, 11.0, 11.0)),
            theta=0.0,
            owner_rank=5,
        )

        self.assertTrue(all(isinstance(record, ParticleRecord) for record in records))
        self.assertEqual(
            sorted(record.global_id for record in records),
            sorted(tree.global_indices),
        )
        self.assertEqual(sum(record.mass == 0.0 for record in records), 3)
        self.assertEqual({record.owner_rank for record in records}, {5})

    def test_zero_mass_leaf_is_emitted_as_individual_particles_without_aggregate(self):
        tree = self._source_tree(masses=(0.0,) * 8)
        records = build_let_for_receiver(
            tree,
            ((10.0, 10.0, 10.0), (11.0, 11.0, 11.0)),
            theta=100.0,
            owner_rank=1,
        )

        self.assertTrue(records)
        self.assertTrue(all(isinstance(record, ParticleRecord) for record in records))
        self.assertEqual(
            sorted(record.global_id for record in records),
            sorted(tree.global_indices),
        )
        self.assertEqual(len(records), len(set(record.global_id for record in records)))
        self.assertTrue(all(record.mass == 0.0 for record in records))

    def test_rejects_invalid_theta_and_receiver_domain(self):
        tree = self._source_tree()
        receiver = ((10.0, 10.0, 10.0), (11.0, 11.0, 11.0))
        for theta in (-1.0, math.inf, math.nan, True):
            with self.subTest(theta=theta):
                with self.assertRaises((TypeError, ValueError)):
                    build_let_for_receiver(tree, receiver, theta=theta, owner_rank=0)
        with self.assertRaises(ValueError):
            build_let_for_receiver(
                tree,
                ((1, 0, 0), (0, 1, 1)),
                theta=0.5,
                owner_rank=0,
            )


if __name__ == "__main__":
    unittest.main()
