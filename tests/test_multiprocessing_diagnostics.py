import csv
import io
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from benchmarks.runner import CSV_FIELDS, WORKER_CSV_FIELDS, main
from python.multiprocessing.barnes_hut import compute_accelerations
from python.multiprocessing.leapfrog import integrate
from python.sequential.distributions import generate_distribution, write_distribution


class MultiprocessingDiagnosticsTests(unittest.TestCase):
    def assert_evaluation(self, metrics, workers, n, block_size):
        self.assertEqual(len(metrics), workers)
        self.assertEqual(len({worker.pid for worker in metrics}), workers)
        self.assertEqual(sum(worker.targets for worker in metrics), n)
        self.assertEqual(sum(worker.blocks for worker in metrics), math.ceil(n / block_size))
        for worker in metrics:
            self.assertGreater(worker.pid, 0)
            self.assertEqual(worker.tree_rebuilds, int(worker.blocks > 0))
            self.assertGreaterEqual(worker.targets, worker.blocks)
            self.assertLessEqual(worker.targets, worker.blocks * block_size)
            times = (worker.tree_seconds, worker.force_seconds, worker.work_seconds)
            self.assertTrue(all(math.isfinite(value) and value >= 0 for value in times))
            self.assertGreaterEqual(worker.work_seconds, worker.tree_seconds + worker.force_seconds)
            if not worker.blocks:
                self.assertEqual(times, (0, 0, 0))

    def test_accelerations_unchanged_with_one_two_and_four_workers(self):
        positions, _, masses = generate_distribution("asymmetric", 7, 1729)
        for workers, block_size in ((1, 3), (2, 2), (4, 8)):
            with self.subTest(workers=workers):
                args = positions, masses, workers, 0.5, 1, 0.01, block_size
                recorded = []
                actual = compute_accelerations(*args, diagnostics=lambda step, stats: recorded.append((step, stats)))
                self.assertEqual(actual, compute_accelerations(*args))
                self.assertEqual([step for step, _ in recorded], [0])
                metrics = recorded[0][1]
                self.assert_evaluation(metrics, workers, len(masses), block_size)
                if workers == 4:
                    self.assertEqual(sum(worker.blocks == 0 for worker in metrics), 3)

    def test_two_steps_keep_state_and_reuse_pool_for_three_evaluations(self):
        state = generate_distribution("colliding_clusters", 9, 1729)
        args = (*state, 0.00125, 2, 2, 0.5, 0.01, 2)
        recorded = []
        def record(step, metrics):
            recorded.append((step, metrics))
        self.assertEqual(integrate(*args, diagnostics=record), integrate(*args))
        self.assertEqual([step for step, _ in recorded], [0, 1, 2])
        pids = {worker.pid for worker in recorded[0][1]}
        for _, metrics in recorded:
            self.assert_evaluation(metrics, 2, 9, 2)
            self.assertEqual({worker.pid for worker in metrics}, pids)

    def test_external_cli_exports_separate_worker_rows_for_both_workloads(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "adversarial.txt"
            performance = source.with_name("performance.csv")
            worker_csv = source.with_name("workers.csv")
            write_distribution(source, "concentrated", 7, 1729)
            args = [
                "--input", str(source), "--workload", "both", "--processes", "2",
                "--block-size", "4", "--theta", "0.5", "--epsilon", "0.01", "--dt", "0.00125",
                "--steps", "2", "--repetitions", "2", "--output", str(performance),
                "--worker-output", str(worker_csv),
            ]
            with redirect_stdout(io.StringIO()):
                main(args)
            with performance.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(tuple(reader.fieldnames), CSV_FIELDS)
                self.assertEqual(len(list(reader)), 4)
            with worker_csv.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(tuple(reader.fieldnames), WORKER_CSV_FIELDS)
                rows = list(reader)
            with self.assertRaisesRegex(SystemExit, "worker-output ya existe"):
                main(args)

        self.assertEqual(len(rows), 16)
        keys = {(row["workload"], row["repetition"], row["evaluation"], row["pid"]) for row in rows}
        self.assertEqual(len(keys), len(rows))
        for row in rows:
            self.assertEqual((row["input_source"], row["input_path"], row["seed"]), ("file", str(source), ""))
            self.assertEqual((row["particle_count"], row["block_size"]), ("7", "4"))
            self.assertEqual((row["processes_requested"], row["processes_effective"]), ("2", "2"))
            if row["workload"] == "accelerations":
                self.assertEqual((row["evaluation"], row["dt"], row["steps"]), ("0", "", ""))
            else:
                self.assertEqual((row["dt"], row["steps"]), ("0.00125", "2"))


if __name__ == "__main__":
    unittest.main()
