import csv
import hashlib
import io
import random
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from benchmarks import runner
from python.sequential.leapfrog import integrate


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
        self.assertEqual(saved[1]["input_source"], "generated")
        self.assertEqual(saved[1]["input_path"], "")
        self.assertEqual(saved[1]["seed"], "1729")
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


class ExternalInputTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "particles.txt"
        self.output = Path(directory.name) / "results.csv"
        self.path.write_text("-2 0 1 0.2 -0.5 0 2\n1 -1 0 -0.3 0 0.1 0.75\n", encoding="utf-8")
        self.state = (
            [[-2.0, 0.0, 1.0], [1.0, -1.0, 0.0]],
            [[0.2, -0.5, 0.0], [-0.3, 0.0, 0.1]],
            [2.0, 0.75],
        )
        self.args = [
            "--input", str(self.path), "--output", str(self.output),
            "--theta", "0", "--epsilon", "0.1", "--workload", "accelerations",
            "--processes", "2", "--repetitions", "2",
        ]

    def test_accelerations_cli_infers_count_and_records_input_metadata(self):
        with (
            patch.object(runner, "generate_particles") as generate,
            patch.object(runner, "_measure_sequential_accelerations",
                         wraps=runner._measure_sequential_accelerations) as sequential,
            patch.object(runner, "_measure_parallel_accelerations",
                         wraps=runner._measure_parallel_accelerations) as parallel,
            redirect_stdout(io.StringIO()),
        ):
            runner.main(self.args)

        generate.assert_not_called()
        for measure in (sequential, parallel):
            self.assertEqual(measure.call_count, 2)
            for call in measure.call_args_list:
                self.assertEqual(call.args[:2], (self.state[0], self.state[2]))
        with self.output.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["implementation"] for row in rows}, {"sequential", "multiprocessing"})
        for row in rows:
            self.assertEqual(row["particle_count"], "2")
            self.assertEqual(row["repetitions"], "2")
            self.assertEqual(row["input_source"], "file")
            self.assertEqual(row["input_path"], str(self.path))
            self.assertEqual(row["seed"], "")

    def test_integration_cli_repeats_original_state_and_matches_direct(self):
        expected = integrate(*self.state, 0.01, 2, "direct", epsilon=0.1)

        def verify(solver):
            def checked(*args, **kwargs):
                self.assertEqual(args[:3], self.state)
                result = solver(*args, **kwargs)
                for actual, reference in zip(result[0] + result[1], expected[0] + expected[1]):
                    for value, target in zip(actual, reference):
                        self.assertAlmostEqual(value, target, places=12)
                self.assertEqual(args[:3], self.state)
                return result
            return checked

        with (
            patch.object(runner, "sequential_integrate",
                         side_effect=verify(runner.sequential_integrate)) as sequential,
            patch.object(runner, "parallel_integrate",
                         side_effect=verify(runner.parallel_integrate)) as parallel,
            redirect_stdout(io.StringIO()),
        ):
            runner.main(self.args + [
                "--workload", "integration", "--sizes", "2", "--dt", "0.01", "--steps", "2",
            ])
        self.assertEqual(sequential.call_count, 2)
        self.assertEqual(parallel.call_count, 2)

    def test_rejects_invalid_input_before_running_either_solver(self):
        for contents, extra, message in (
            (None, [], "No se pudo cargar --input"),
            ("", [], "no contiene partículas"),
            ("0 0 0 0 0 0 1\n1 2\n", [], "Línea 2"),
            ("0 0 0 0 0 0 1\n1 0 0 0 0 0 2\n", ["--sizes", "3"], "contiene 2 partículas"),
            ("", ["--sizes", "2", "3"], "único tamaño"),
            ("", ["--quick"], "incompatibles"),
            ("", ["--seed", "1729"], "--seed solo se usa"),
        ):
            with (
                self.subTest(contents=contents, extra=extra),
                patch.object(runner, "_measure_sequential_accelerations") as sequential,
                patch.object(runner, "_ParallelAccelerationPool") as workers,
                redirect_stderr(io.StringIO()) as stderr,
            ):
                if contents is None:
                    self.path.unlink()
                else:
                    self.path.write_text(contents, encoding="utf-8")
                with self.assertRaises(SystemExit) as error:
                    runner.main(self.args + extra)
                self.assertNotEqual(error.exception.code, 0)
                self.assertIn(message, str(error.exception) + stderr.getvalue())
                sequential.assert_not_called()
                workers.assert_not_called()
                self.assertFalse(self.output.exists())

    def test_external_run_preserves_existing_output(self):
        self.output.write_text("historical\n", encoding="utf-8")
        with patch.object(runner, "run_benchmarks") as run:
            with self.assertRaisesRegex(SystemExit, "--output ya existe"):
                runner.main(self.args)
        run.assert_not_called()
        self.assertEqual(self.output.read_text(encoding="utf-8"), "historical\n")


if __name__ == "__main__":
    unittest.main()
