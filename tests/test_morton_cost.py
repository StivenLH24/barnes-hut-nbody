"""Pruebas unitarias para intervalos Morton y selección reproducible."""

import unittest

from mpi.morton_cost import (
    MortonCostConfig,
    estimate_interval_costs,
    interval_index,
    select_deterministic_samples,
    validate_interval_costs,
)


class _LocalComm:
    def Get_rank(self):
        return 0

    def allgather(self, value):
        return [value]


class MortonCostTests(unittest.TestCase):
    def test_interval_assignment_includes_empty_bins_and_repeated_keys(self):
        config = MortonCostConfig(interval_bits=3, samples_per_interval=2)
        keys = (0, 0, 1 << 60, (1 << 63) - 1)
        intervals = tuple(interval_index(key, config.interval_bits) for key in keys)
        self.assertEqual(intervals, (0, 0, 1, 7))
        self.assertEqual(config.interval_count, 8)
        self.assertNotIn(2, intervals)

    def test_sampling_is_deterministic_and_bounded_per_occupied_interval(self):
        comm = _LocalComm()
        config = MortonCostConfig(interval_bits=2, samples_per_interval=2)
        ids = tuple(range(20))
        bins = tuple((index // 5) for index in range(20))
        first = select_deterministic_samples(comm, ids, bins, config)
        second = select_deterministic_samples(comm, ids, bins, config)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 8)
        for bin_index in range(config.interval_count):
            selected_here = sum(
                1 for global_id, candidate_bin in zip(ids, bins)
                if candidate_bin == bin_index and global_id in first
            )
            self.assertEqual(selected_here, 2)

    def test_estimator_uses_observed_mean_and_preserves_empty_intervals(self):
        result = estimate_interval_costs(
            _LocalComm(),
            local_counts=(10, 0, 4),
            local_sample_counts=(2, 0, 2),
            local_remote_evaluations=(8, 0, 10),
        )
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0]["local_estimated_remote_evaluations"], 40.0)
        self.assertEqual(result[1]["global_estimated_remote_evaluations"], 0.0)
        self.assertEqual(result[2]["global_estimated_remote_evaluations"], 20.0)

    def test_invalid_interval_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            MortonCostConfig(interval_bits=13)
        with self.assertRaises(ValueError):
            MortonCostConfig(samples_per_interval=0)
        with self.assertRaises(ValueError):
            interval_index(-1, 2)

    def test_stale_or_incomplete_costs_request_count_fallback(self):
        config = MortonCostConfig(interval_bits=1, samples_per_interval=1)
        bounds = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        base = {
            "interval": 0, "global_particles": 2,
            "global_sampled_targets": 1,
            "global_remote_evaluations_observed": 2,
            "global_estimated_remote_evaluations": 4.0,
            "geometry_bounds": bounds, "interval_bits": 1,
            "samples_per_interval": 1,
        }
        empty = {
            "interval": 1, "global_particles": 0,
            "global_sampled_targets": 0,
            "global_remote_evaluations_observed": 0,
            "global_estimated_remote_evaluations": 0.0,
            "geometry_bounds": bounds, "interval_bits": 1,
            "samples_per_interval": 1,
        }
        incomplete = dict(base, global_particles=1)
        rates, reason = validate_interval_costs((incomplete, empty), 2, config, bounds)
        self.assertIsNone(rates)
        self.assertEqual(reason, "incomplete_global_interval_counts")

        shifted = ((4.0, 0.0, 0.0), (5.0, 1.0, 1.0))
        complete = dict(base, global_particles=2, geometry_bounds=shifted)
        shifted_empty = dict(empty, geometry_bounds=shifted)
        rates, reason = validate_interval_costs(
            (complete, shifted_empty), 2, config, bounds
        )
        self.assertIsNone(rates)
        self.assertEqual(reason, "stale_global_bounds")


if __name__ == "__main__":
    unittest.main()
