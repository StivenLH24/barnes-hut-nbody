"""Validación de cobertura, geometría y aceleraciones del RemoteOctree."""

import math
import unittest

from mpi.remote_octree import RemoteOctree, RemoteTraversalStats
from mpi.let import AggregateNodeRecord, ParticleRecord
from python.sequential.barnes_hut import compute_accelerations as barnes_hut
from python.sequential.direct_force import compute_accelerations as direct_force
from python.sequential.octree import Octree


class RemoteOctreeTests(unittest.TestCase):
    @staticmethod
    def _records():
        return (
            ParticleRecord(10, (-0.2, 0.0, 0.1), 0.5, 1),
            ParticleRecord(11, (0.2, 0.0, -0.1), 0.25, 1),
            ParticleRecord(12, (0.0, 0.15, 0.0), 0.0, 1),
            AggregateNodeRecord(
                center=(1.0, -0.5, 0.25), size=0.4, mass=1.25,
                center_of_mass=(0.95, -0.45, 0.2), owner_rank=2,
            ),
        )

    @staticmethod
    def _record_mass_com(records):
        mass = math.fsum(record.mass for record in records)
        center = tuple(
            math.fsum(
                record.mass * (record.position if isinstance(record, ParticleRecord)
                               else record.center_of_mass)[axis]
                for record in records
            ) / mass
            for axis in range(3)
        )
        return mass, center

    def test_tree_covers_each_received_record_once_and_envelops_support(self):
        records = self._records()
        tree = RemoteOctree(records)
        self.assertEqual(len(tree.leaf_records()), len(records))
        self.assertCountEqual(tree.leaf_records(), records)
        self.assertGreater(tree.nodes_built, 0)
        self.assertEqual(tree.root.record_count, len(records))

        def validate_node(node):
            if node.is_leaf:
                represented = node.records
            else:
                represented = tuple(
                    record
                    for child in node.children if child is not None
                    for record in validate_node(child)
                )
            self.assertEqual(node.record_count, len(represented))
            expected_mass = math.fsum(record.mass for record in represented)
            self.assertAlmostEqual(node.mass, expected_mass)
            if expected_mass > 0:
                expected_com = tuple(
                    math.fsum(
                        record.mass * (record.position if isinstance(record, ParticleRecord)
                                       else record.center_of_mass)[axis]
                        for record in represented
                    ) / expected_mass
                    for axis in range(3)
                )
                for actual, expected in zip(node.center_of_mass, expected_com):
                    self.assertAlmostEqual(actual, expected)
            else:
                self.assertEqual(node.center_of_mass, node.center)
            for record in represented:
                half = record.size / 2 if isinstance(record, AggregateNodeRecord) else 0.0
                source_center = (
                    record.center if isinstance(record, AggregateNodeRecord)
                    else record.position
                )
                for axis in range(3):
                    self.assertLessEqual(node.lower[axis], source_center[axis] - half)
                    self.assertGreaterEqual(node.upper[axis], source_center[axis] + half)
                if isinstance(record, AggregateNodeRecord):
                    for axis in range(3):
                        self.assertLessEqual(node.lower[axis], record.center_of_mass[axis])
                        self.assertGreaterEqual(node.upper[axis], record.center_of_mass[axis])
            return represented

        validate_node(tree.root)
        expected_mass, expected_com = self._record_mass_com(records)
        self.assertAlmostEqual(tree.root.mass, expected_mass)
        for actual, expected in zip(tree.root.center_of_mass, expected_com):
            self.assertAlmostEqual(actual, expected)
        for record in records:
            half = record.size / 2 if isinstance(record, AggregateNodeRecord) else 0.0
            center = record.center if isinstance(record, AggregateNodeRecord) else record.position
            for axis in range(3):
                self.assertLessEqual(tree.root.lower[axis], center[axis] - half)
                self.assertGreaterEqual(tree.root.upper[axis], center[axis] + half)

    def test_coincident_sources_are_retained_and_domain_intersection_opens_leaf(self):
        records = (
            ParticleRecord(1, (0.0, 0.0, 0.0), 2.0, 1),
            ParticleRecord(2, (0.0, 0.0, 0.0), 3.0, 1),
            ParticleRecord(3, (0.0, 0.0, 0.0), 0.0, 1),
        )
        tree = RemoteOctree(records)
        self.assertEqual(tree.nodes_built, 1)
        self.assertCountEqual(tree.leaf_records(), records)
        stats = RemoteTraversalStats()
        result = tree.evaluate_target(
            99, (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            theta=10.0, epsilon=0.01, stats=stats,
        )
        self.assertEqual(result, (0.0, 0.0, 0.0))
        self.assertEqual(stats.individual_records_evaluated, 3)
        self.assertEqual(stats.force_evaluations, 2)

    def test_zero_mass_sources_are_not_aggregated_or_omitted(self):
        records = (
            ParticleRecord(4, (-1.0, 0.0, 0.0), 0.0, 1),
            ParticleRecord(5, (1.0, 0.0, 0.0), 0.0, 1),
        )
        tree = RemoteOctree(records)
        stats = RemoteTraversalStats()
        result = tree.evaluate_target(
            99, (10.0, 0.0, 0.0), ((10.0, 0.0, 0.0), (10.0, 0.0, 0.0)),
            theta=1.0, stats=stats,
        )
        self.assertEqual(result, (0.0, 0.0, 0.0))
        self.assertEqual(stats.aggregates_accepted, 0)
        self.assertEqual(stats.individual_records_evaluated, 2)
        self.assertEqual(stats.force_evaluations, 0)

    def test_empty_tree_and_empty_receiver_domain_return_zero(self):
        tree = RemoteOctree(())
        self.assertIsNone(tree.root)
        self.assertEqual(tree.nodes_built, 0)
        self.assertEqual(
            tree.evaluate_target(0, (1, 2, 3), ((1, 2, 3), (1, 2, 3)), theta=0.5),
            (0.0, 0.0, 0.0),
        )
        populated = RemoteOctree(self._records())
        self.assertEqual(
            populated.evaluate_target(0, (1, 2, 3), None, theta=0.5),
            (0.0, 0.0, 0.0),
        )
        empty_plan = populated.prepare_interactions(None, theta=0.5)
        self.assertEqual(empty_plan.interactions, ())
        self.assertEqual(populated.evaluate_interactions(
            empty_plan, 0, (1, 2, 3)
        ), (0.0, 0.0, 0.0))

    def test_reusable_plan_preserves_exact_selection_and_source_coverage(self):
        records = self._records()
        tree = RemoteOctree(records)
        domain = ((-0.05, -0.05, -0.05), (0.05, 0.05, 0.05))
        plan = tree.prepare_interactions(domain, theta=0.7, collect_stats=True)

        represented = []
        for interaction in plan.interactions:
            if hasattr(interaction, "children"):
                represented.extend(interaction.records if interaction.is_leaf
                                   else self._descendant_records(interaction))
            else:
                represented.append(interaction)
        self.assertCountEqual(represented, records)
        self.assertEqual(len(represented), len(set(represented)))
        self.assertGreater(plan.nodes_visited, 0)
        self.assertEqual(len(plan.interactions),
                         plan.aggregates_accepted + plan.individual_records + sum(
                             isinstance(item, AggregateNodeRecord)
                             for item in plan.interactions
                         ))

        targets = ((0.0, 0.0, 0.0), (0.025, -0.01, 0.02), (-0.04, 0.03, 0.0))
        for target_id, target in enumerate(targets):
            expected = tree.evaluate_target(
                target_id, target, domain, theta=0.7, G=1.2, epsilon=0.03
            )
            actual = tree.evaluate_interactions(
                plan, target_id, target, G=1.2, epsilon=0.03
            )
            self.assertEqual(actual, expected)

    @classmethod
    def _descendant_records(cls, node):
        if node.is_leaf:
            return tuple(node.records)
        return tuple(
            record
            for child in node.children if child is not None
            for record in cls._descendant_records(child)
        )

    def test_reusable_plan_without_counters_is_numerically_identical(self):
        tree = RemoteOctree(self._records())
        domain = ((-0.1, -0.1, -0.1), (0.1, 0.1, 0.1))
        measured = tree.prepare_interactions(domain, theta=0.7, collect_stats=True)
        unmeasured = tree.prepare_interactions(domain, theta=0.7, collect_stats=False)
        self.assertEqual(measured.interactions, unmeasured.interactions)
        self.assertEqual(unmeasured.nodes_visited, 0)
        for target_id, target in ((21, (0.0, 0.0, 0.0)), (22, (0.08, -0.05, 0.03))):
            self.assertEqual(
                tree.evaluate_interactions(measured, target_id, target),
                tree.evaluate_interactions(unmeasured, target_id, target),
            )

    def test_reusable_aggregate_attributes_one_owner_without_changing_acceleration(self):
        records = (
            ParticleRecord(101, (10.0, 0.0, 0.0), 1.0, 3),
            ParticleRecord(102, (10.5, 0.2, 0.0), 2.0, 3),
        )
        tree = RemoteOctree(records)
        domain = ((-0.1, -0.1, -0.1), (0.1, 0.1, 0.1))
        plan = tree.prepare_interactions(domain, theta=10.0)
        self.assertEqual(len(plan.interactions), 1)
        self.assertIsInstance(plan.interactions[0], type(tree.root))
        self.assertEqual(plan.interactions[0].owner_ranks, (3,))

        target = (0.0, 0.0, 0.0)
        uncounted = tree.evaluate_interactions(plan, 999, target, G=1.4, epsilon=0.03)
        stats = RemoteTraversalStats()
        counted = tree.evaluate_interactions(
            plan, 999, target, G=1.4, epsilon=0.03, stats=stats
        )
        self.assertEqual(counted, uncounted)
        self.assertEqual(stats.force_evaluations, 1)
        self.assertEqual(stats.aggregates_accepted, 1)
        self.assertEqual(stats.owner_force_evaluations, {3: 1.0})
        self.assertEqual(stats.owner_shared_aggregate_evaluations, {})
        self.assertEqual(math.fsum(stats.owner_force_evaluations.values()),
                         stats.force_evaluations)

    def test_reusable_aggregate_shares_one_fractional_credit_across_owners(self):
        records = (
            ParticleRecord(201, (10.0, 0.0, 0.0), 1.0, 2),
            ParticleRecord(202, (10.5, 0.2, 0.0), 2.0, 5),
        )
        tree = RemoteOctree(records)
        domain = ((-0.1, -0.1, -0.1), (0.1, 0.1, 0.1))
        plan = tree.prepare_interactions(domain, theta=10.0)
        self.assertEqual(len(plan.interactions), 1)
        interaction = plan.interactions[0]
        self.assertEqual(interaction.owner_ranks, (2, 5))

        stats = RemoteTraversalStats()
        counted = tree.evaluate_interactions(
            plan, 999, (0.0, 0.0, 0.0), G=1.4, epsilon=0.03, stats=stats
        )
        uncounted = tree.evaluate_interactions(
            plan, 999, (0.0, 0.0, 0.0), G=1.4, epsilon=0.03
        )
        self.assertEqual(counted, uncounted)
        self.assertEqual(stats.force_evaluations, 1)
        self.assertEqual(stats.aggregates_accepted, 1)
        self.assertEqual(stats.owner_force_evaluations, {2: 0.5, 5: 0.5})
        self.assertEqual(stats.owner_shared_aggregate_evaluations, {2: 0.5, 5: 0.5})
        self.assertAlmostEqual(math.fsum(stats.owner_force_evaluations.values()),
                               stats.force_evaluations)
        self.assertAlmostEqual(math.fsum(
            stats.owner_shared_aggregate_evaluations.values()
        ), 1.0)

    def test_zero_mass_owner_receives_no_credit_for_aggregate_evaluation(self):
        records = (
            ParticleRecord(251, (9.5, 0.0, 0.0), 0.0, 1),
            ParticleRecord(252, (10.0, 0.0, 0.0), 1.0, 2),
            ParticleRecord(253, (10.5, 0.0, 0.0), 1.0, 5),
        )
        tree = RemoteOctree(records)
        domain = ((-0.1, -0.1, -0.1), (0.1, 0.1, 0.1))
        plan = tree.prepare_interactions(domain, theta=10.0)
        self.assertEqual(len(plan.interactions), 1)
        self.assertEqual(plan.interactions[0].owner_ranks, (2, 5))

        stats = RemoteTraversalStats()
        tree.evaluate_interactions(
            plan, 999, (0.0, 0.0, 0.0), stats=stats
        )
        self.assertEqual(stats.force_evaluations, 1)
        self.assertEqual(stats.owner_force_evaluations, {2: 0.5, 5: 0.5})
        self.assertNotIn(1, stats.owner_force_evaluations)
        self.assertAlmostEqual(math.fsum(stats.owner_force_evaluations.values()), 1.0)

    def test_reusable_plan_attributes_individual_particle_records_once(self):
        records = (
            ParticleRecord(301, (2.0, 0.0, 0.0), 1.0, 1),
            ParticleRecord(302, (3.0, 0.0, 0.0), 0.0, 4),
        )
        tree = RemoteOctree(records)
        domain = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        plan = tree.prepare_interactions(domain, theta=0.0)
        self.assertCountEqual(plan.interactions, records)

        stats = RemoteTraversalStats()
        counted = tree.evaluate_interactions(
            plan, 999, (0.0, 0.0, 0.0), G=1.0, epsilon=0.01, stats=stats
        )
        uncounted = tree.evaluate_interactions(
            plan, 999, (0.0, 0.0, 0.0), G=1.0, epsilon=0.01
        )
        self.assertEqual(counted, uncounted)
        self.assertEqual(stats.individual_records_evaluated, 2)
        self.assertEqual(stats.force_evaluations, 1)
        self.assertEqual(stats.owner_force_evaluations, {1: 1.0})
        self.assertEqual(stats.owner_shared_aggregate_evaluations, {})
        self.assertEqual(math.fsum(stats.owner_force_evaluations.values()),
                         stats.force_evaluations)

    def test_theta_zero_matches_direct_force_for_particle_records(self):
        records = tuple(
            ParticleRecord(index, position, mass, 1)
            for index, (position, mass) in enumerate((
                ((-1.0, 0.2, 0.0), 0.4),
                ((0.25, -0.5, 0.75), 0.0),
                ((1.2, 0.3, -0.7), 1.1),
            ))
        )
        target = (8.0, -3.0, 2.0)
        epsilon = 0.035
        actual = RemoteOctree(records).evaluate_target(
            99, target, (target, target), theta=0.0, G=1.7, epsilon=epsilon,
        )
        positions = tuple(record.position for record in records) + (target,)
        masses = tuple(record.mass for record in records) + (0.0,)
        expected = direct_force(positions, masses, G=1.7, epsilon=epsilon)[-1]
        for value, reference in zip(actual, expected):
            self.assertAlmostEqual(value, reference, places=12)

    def test_positive_theta_matches_sequential_and_direct_for_distant_compact_sources(self):
        positions = (
            (-0.2, -0.1, 0.0), (-0.1, 0.15, 0.05), (0.0, 0.0, -0.1),
            (0.1, -0.15, 0.1), (0.2, 0.1, -0.05),
        )
        masses = (0.2, 0.5, 0.0, 0.7, 0.4)
        records = tuple(
            ParticleRecord(index, position, mass, 1)
            for index, (position, mass) in enumerate(zip(positions, masses))
        )
        target = (100.0, 5.0, -3.0)
        epsilon = 0.025
        actual = RemoteOctree(records).evaluate_target(
            99, target, (target, target), theta=0.5, G=1.3, epsilon=epsilon,
        )
        full_positions = positions + (target,)
        full_masses = masses + (0.0,)
        direct = direct_force(full_positions, full_masses, G=1.3, epsilon=epsilon)[-1]
        sequential = barnes_hut(
            Octree(full_positions, full_masses), theta=0.5, G=1.3, epsilon=epsilon
        )[-1]
        for reference in (direct, sequential):
            error = math.sqrt(math.fsum((actual[i] - reference[i]) ** 2 for i in range(3)))
            scale = math.sqrt(math.fsum(value * value for value in reference))
            self.assertLessEqual(error / scale, 1e-3)


if __name__ == "__main__":
    unittest.main()
