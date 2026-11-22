import csv
import hashlib
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks import runner


class BenchmarkTests(unittest.TestCase):
    def test_particle_generation_is_reproducible_and_uniform_cube(self):
        first = runner.generate_particles(10, 1234)
        second = runner.generate_particles(10, 1234)
        self.assertEqual(first, second)
        positions, velocities, masses = first
        self.assertEqual(len(positions), 10)
        self.assertTrue(all(0 <= coordinate < 1 for p in positions for coordinate in p))
        self.assertEqual(velocities, [[0.0, 0.0, 0.0] for _ in range(10)])
        self.assertEqual(masses, [0.1] * 10)

    def test_generation_matches_standard_seeded_random_sequence(self):
        positions, _, _ = runner.generate_particles(2, 5)
        generator = random.Random(5)
        self.assertEqual(positions, [[generator.random() for _ in range(3)] for _ in range(2)])

    def test_config_rejects_invalid_physical_and_benchmark_parameters(self):
        valid = runner.BenchmarkConfig(theta=0.5, epsilon=0.01, workload="accelerations")
        invalid_configs = (
            (runner.BenchmarkConfig(theta=-1, epsilon=0.01, workload="accelerations"), ValueError),
            (runner.BenchmarkConfig(theta=0.5, epsilon=0, workload="accelerations"), ValueError),
            (runner.BenchmarkConfig(theta=0.5, epsilon=0.01, repetitions=0, workload="accelerations"), ValueError),
            (runner.BenchmarkConfig(theta=0.5, epsilon=0.01, sizes=(19999,), workload="accelerations"), ValueError),
            (runner.BenchmarkConfig(theta=0.5, epsilon=0.01, process_counts=(2, 2), workload="accelerations"), ValueError),
            (runner.BenchmarkConfig(theta=0.5, epsilon=0.01, workload="integration"), TypeError),
            (runner.BenchmarkConfig(theta=0.5, epsilon=0.01, workload="integration", dt=0, steps=1), ValueError),
            (runner.BenchmarkConfig(theta=0.5, epsilon=0.01, workload="integration", dt=0.1, steps=0), ValueError),
        )
        self.assertIs(valid.validated(), valid)
        for config, error in invalid_configs:
            with self.subTest(config=config), self.assertRaises(error):
                config.validated()

    def test_speedup_and_efficiency(self):
        speedup = runner.calculate_speedup(12.0, 3.0)
        self.assertEqual(speedup, 4.0)
        self.assertEqual(runner.calculate_efficiency(speedup, 4), 1.0)
        with self.assertRaises(ValueError):
            runner.calculate_speedup(0, 1)
        with self.assertRaises(ValueError):
            runner.calculate_efficiency(1, 0)

    def test_csv_contains_aggregated_results_and_summary(self):
        config = runner.BenchmarkConfig(theta=0.5, epsilon=0.01, workload="accelerations")
        samples = [
            runner._Sample(20_000, "accelerations", "sequential", 1, None, 1, 10.0, tree_build_seconds=2.0),
            runner._Sample(20_000, "accelerations", "sequential", 1, None, 2, 12.0, tree_build_seconds=3.0),
            runner._Sample(20_000, "accelerations", "multiprocessing", 2, 128, 1, 5.0,
                           pool_initialization_seconds=1.0, acceleration_calculation_seconds=3.5,
                           pool_shutdown_seconds=0.5),
            runner._Sample(20_000, "accelerations", "multiprocessing", 2, 128, 2, 6.0,
                           pool_initialization_seconds=1.2, acceleration_calculation_seconds=4.2,
                           pool_shutdown_seconds=0.6),
        ]
        rows = runner._aggregate(samples, config)
        parallel = next(row for row in rows if row["implementation"] == "multiprocessing")
        self.assertEqual(parallel["median_seconds"], 5.5)
        self.assertAlmostEqual(parallel["standard_deviation_seconds"], 2 ** -0.5)
        self.assertAlmostEqual(parallel["speedup"], 2.0)
        self.assertAlmostEqual(parallel["parallel_efficiency"], 1.0)
        self.assertAlmostEqual(parallel["pool_initialization_median_seconds"], 1.1)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "results.csv"
            runner.write_csv(rows, output)
            with output.open(newline="", encoding="utf-8") as csv_file:
                saved = list(csv.DictReader(csv_file))
        self.assertEqual(len(saved), 2)
        self.assertEqual(saved[1]["particle_count"], "20000")
        self.assertIn("speedup", saved[1])
        self.assertIn("pool_initialization_median_seconds", saved[1])
        summary = runner.format_summary(rows)
        self.assertIn("multiprocessing", summary)
        self.assertIn("efficiency", summary)

    def test_quick_mode_uses_small_case_and_one_repetition(self):
        config = runner.BenchmarkConfig(
            theta=0.5, epsilon=0.01, workload="accelerations", quick=True,
            repetitions=8,
        )
        self.assertEqual(config.validated().effective_sizes, (runner.QUICK_PARTICLE_COUNT,))
        self.assertEqual(config.effective_repetitions, 1)

        def fake_sequential(positions, masses, theta, G, epsilon):
            return 1.0, 0.1, 0.9

        def fake_parallel(positions, masses, processes, block_size, theta, G, epsilon):
            return 1.0 + processes, 0.1, 0.8, 0.1

        with (
            patch.object(runner, "_measure_sequential_accelerations", side_effect=fake_sequential),
            patch.object(runner, "_measure_parallel_accelerations", side_effect=fake_parallel) as parallel,
        ):
            rows = runner.run_benchmarks(config)
        self.assertEqual(parallel.call_count, 4)
        self.assertEqual({row["particle_count"] for row in rows}, {runner.QUICK_PARTICLE_COUNT})
        self.assertEqual({row["processes"] for row in rows if row["implementation"] == "multiprocessing"}, {1, 2, 4, 8})

    def test_benchmark_does_not_modify_sequential_or_parallel_modules(self):
        module_paths = (
            Path("python/sequential/direct_force.py"),
            Path("python/sequential/octree.py"),
            Path("python/sequential/barnes_hut.py"),
            Path("python/sequential/leapfrog.py"),
            Path("python/multiprocessing/barnes_hut.py"),
            Path("python/multiprocessing/leapfrog.py"),
        )

        def digests():
            return {
                path: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in module_paths
            }

        before = digests()
        config = runner.BenchmarkConfig(
            theta=0.5, epsilon=0.01, workload="accelerations", quick=True
        )
        with (
            patch.object(runner, "_measure_sequential_accelerations", return_value=(1.0, 0.1, 0.9)),
            patch.object(runner, "_measure_parallel_accelerations", return_value=(1.0, 0.1, 0.8, 0.1)),
        ):
            runner.run_benchmarks(config)
        self.assertEqual(digests(), before)


if __name__ == "__main__":
    unittest.main()
