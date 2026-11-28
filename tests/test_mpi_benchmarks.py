"""Pruebas unitarias y MPI del runner experimental MPI."""

import csv
from datetime import datetime
import tempfile
import unittest
from pathlib import Path

from mpi4py import MPI

from benchmarks.mpi_runner import (
    MPIBenchmarkConfig,
    _hardware_metadata,
    _load_sequential_reference,
    run_mpi_benchmarks,
    write_results,
)
from benchmarks.runner import generate_particles


class MPIBenchmarkTests(unittest.TestCase):
    @staticmethod
    def _load_reference(config, rows):
        fields = ("implementation", "workload", "particle_count", "seed", "theta",
                  "epsilon", "G", "dt", "steps", "median_seconds")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sequential.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            return _load_sequential_reference(path, config)

    @staticmethod
    def _reference_row(**overrides):
        row = {
            "implementation": "sequential", "workload": "accelerations",
            "particle_count": 9, "seed": 1729, "theta": 0.5,
            "epsilon": 0.01, "G": 1.0, "dt": "", "steps": "",
            "median_seconds": 2.0,
        }
        row.update(overrides)
        return row

    def test_seeded_data_is_reproducible_and_uses_shared_generator(self):
        first = generate_particles(9, 1729)
        second = generate_particles(9, 1729)
        self.assertEqual(first, second)
        positions, velocities, masses = first
        self.assertEqual(len(positions), 9)
        self.assertEqual(velocities, [[0.0, 0.0, 0.0]] * 9)
        self.assertEqual(masses, [1.0 / 9] * 9)

    def test_reference_csv_requires_matching_experiment_parameters(self):
        config = MPIBenchmarkConfig(
            sizes=(9,), workloads=("accelerations", "integration"),
            repetitions=1, warmups=0, theta=0.5, epsilon=0.01,
            G=1.0, seed=1729, dt=0.01, steps=3,
        )
        rows = [
            self._reference_row(),
            self._reference_row(workload="integration", dt=0.01, steps=3,
                                median_seconds=8.0),
        ]
        reference, error = self._load_reference(config, rows)
        self.assertIsNone(error)
        self.assertEqual(reference, {(9, "accelerations"): 2.0,
                                     (9, "integration"): 8.0})

    def test_acceleration_reference_rejects_incompatible_metadata(self):
        config = MPIBenchmarkConfig(
            sizes=(9,), workloads=("accelerations",), repetitions=1,
            warmups=0, seed=1729, theta=0.5, epsilon=0.01, G=1.0,
        )
        incompatible_rows = (
            self._reference_row(particle_count=10),
            self._reference_row(seed=7),
            self._reference_row(theta=0.6),
            self._reference_row(epsilon=0.02),
            self._reference_row(G=2.0),
            self._reference_row(workload="integration", dt=0.01, steps=100),
            self._reference_row(implementation="multiprocessing"),
        )
        for row in incompatible_rows:
            with self.subTest(row=row):
                reference, error = self._load_reference(config, [row])
                self.assertIsNone(reference)
                self.assertIsNotNone(error)
                self.assertIn("no tiene baseline secuencial compatible", error[1])

    def test_integration_reference_checks_dt_and_steps(self):
        config = MPIBenchmarkConfig(
            sizes=(9,), workloads=("integration",), repetitions=1,
            warmups=0, seed=1729, theta=0.5, epsilon=0.01, G=1.0,
            dt=0.01, steps=3,
        )
        baseline = self._reference_row(
            workload="integration", dt=0.01, steps=3, median_seconds=8.0
        )
        for changes in ({"dt": 0.02}, {"steps": 4}):
            with self.subTest(changes=changes):
                row = dict(baseline)
                row.update(changes)
                reference, error = self._load_reference(config, [row])
                self.assertIsNone(reference)
                self.assertIsNotNone(error)
        reference, error = self._load_reference(config, [baseline])
        self.assertIsNone(error)
        self.assertEqual(reference, {(9, "integration"): 8.0})

    def test_acceleration_reference_ignores_inapplicable_dt_and_steps(self):
        config = MPIBenchmarkConfig(
            sizes=(9,), workloads=("accelerations",), repetitions=1,
            warmups=0, seed=1729, theta=0.5, epsilon=0.01, G=1.0,
        )
        row = self._reference_row(dt=0.25, steps=999)
        reference, error = self._load_reference(config, [row])
        self.assertIsNone(error)
        self.assertEqual(reference, {(9, "accelerations"): 2.0})

    def test_duplicate_compatible_sequential_references_are_rejected(self):
        config = MPIBenchmarkConfig(
            sizes=(9,), workloads=("accelerations",), repetitions=1,
            warmups=0, seed=1729, theta=0.5, epsilon=0.01, G=1.0,
        )
        reference, error = self._load_reference(
            config, [self._reference_row(), self._reference_row(median_seconds=3.0)]
        )
        self.assertIsNone(reference)
        self.assertIsNotNone(error)
        self.assertIn("referencias secuenciales compatibles y ambiguas", error[1])

    def test_hardware_metadata_has_explicit_empty_or_valid_values(self):
        metadata = _hardware_metadata()
        self.assertEqual(set(metadata), {
            "cpu_architecture", "processor_identifier", "physical_cores",
            "logical_cores", "total_memory_bytes",
        })
        self.assertIsInstance(metadata["cpu_architecture"], str)
        self.assertIsInstance(metadata["processor_identifier"], str)
        for key in ("physical_cores", "logical_cores", "total_memory_bytes"):
            if metadata[key] != "":
                self.assertGreater(metadata[key], 0)

    def test_small_both_workloads_track_rank_times_and_empty_partitions(self):
        comm = MPI.COMM_WORLD
        process_count = comm.Get_size()
        config = MPIBenchmarkConfig(
            sizes=(1, 9), workloads=("accelerations", "integration"),
            repetitions=1, warmups=1, seed=1729, theta=0.5,
            epsilon=0.01, G=1.0, dt=0.001, steps=2,
        )
        result = run_mpi_benchmarks(comm, config)

        error = None
        if comm.Get_rank() == config.root:
            try:
                raw_rows, summaries = result
                self.assertEqual(len(raw_rows), 2 * 2 * process_count)
                self.assertEqual(len(summaries), 4)
                grouped = {}
                for row in raw_rows:
                    key = (row["workload"], row["N"], row["repetition"])
                    grouped.setdefault(key, []).append(row)
                    self.assertEqual(row["processes"], process_count)
                    self.assertGreater(row["rank_seconds"], 0.0)
                    self.assertGreaterEqual(row["max_seconds"], row["rank_seconds"])
                    self.assertEqual(row["validated_global_id_count"], row["N"])
                    self.assertEqual(row["seed"], 1729)
                    self.assertTrue(row["python_version"])
                    self.assertTrue(row["mpi_version"])
                    self.assertTrue(row["os"])
                    self.assertIn("cpu_architecture", row)
                    self.assertIn("processor_identifier", row)
                    self.assertIn("physical_cores", row)
                    self.assertIn("logical_cores", row)
                    self.assertIn("total_memory_bytes", row)
                    datetime.fromisoformat(row["timestamp_utc"])
                for (workload, size, _), rows in grouped.items():
                    self.assertEqual(len(rows), process_count)
                    self.assertEqual(sorted(row["rank"] for row in rows),
                                     list(range(process_count)))
                    self.assertEqual(sum(row["local_particle_count"] for row in rows), size)
                    if size == 1 and process_count > 1:
                        self.assertEqual(sum(row["local_particle_count"] == 0 for row in rows),
                                         process_count - 1)
                    if workload == "accelerations":
                        self.assertEqual(rows[0]["dt"], "")
                        self.assertEqual(rows[0]["steps"], "")
                    else:
                        self.assertEqual(rows[0]["dt"], 0.001)
                        self.assertEqual(rows[0]["steps"], 2)
                self.assertTrue(all(summary["median_max_seconds"] > 0.0
                                    for summary in summaries))
                self.assertTrue(all(summary["stdev_max_seconds"] == ""
                                    for summary in summaries))
                self.assertTrue(all("physical_cores" in summary
                                    and "logical_cores" in summary
                                    and "total_memory_bytes" in summary
                                    for summary in summaries))

                with tempfile.TemporaryDirectory() as directory:
                    raw_path = Path(directory) / "mpi_raw.csv"
                    summary_path = Path(directory) / "mpi_summary.csv"
                    write_results(result, raw_path, summary_path)
                    with raw_path.open(newline="", encoding="utf-8") as stream:
                        persisted_raw = list(csv.DictReader(stream))
                    with summary_path.open(newline="", encoding="utf-8") as stream:
                        persisted_summary = list(csv.DictReader(stream))
                    self.assertEqual(len(persisted_raw), len(raw_rows))
                    self.assertEqual(len(persisted_summary), len(summaries))
                    with self.assertRaises(FileExistsError):
                        write_results(result, raw_path, summary_path)
            except Exception as caught:
                error = f"{type(caught).__name__}: {caught}"
        error = comm.bcast(error, root=config.root)
        if error is not None:
            self.fail(error)

    def test_summary_speedup_uses_compatible_sequential_baseline(self):
        comm = MPI.COMM_WORLD
        config = MPIBenchmarkConfig(
            sizes=(1,), workloads=("accelerations",), repetitions=1,
            warmups=0, seed=1729, theta=0.5, epsilon=0.01, G=1.0,
            dt=0.01, steps=2,
        )
        temporary_directory = None
        reference_path = None
        if comm.Get_rank() == config.root:
            temporary_directory = tempfile.TemporaryDirectory()
            reference_path = Path(temporary_directory.name) / "sequential.csv"
            with reference_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=(
                    "implementation", "workload", "particle_count", "seed",
                    "theta", "epsilon", "G", "dt", "steps", "median_seconds",
                ))
                writer.writeheader()
                writer.writerow({
                    "implementation": "sequential", "workload": "accelerations",
                    "particle_count": 1, "seed": 1729, "theta": 0.5,
                    "epsilon": 0.01, "G": 1.0, "dt": "", "steps": "",
                    "median_seconds": 2.0,
                })
            reference_path = str(reference_path)
        reference_path = comm.bcast(reference_path, root=config.root)
        result = run_mpi_benchmarks(comm, config, reference_path)
        error = None
        if comm.Get_rank() == config.root:
            try:
                summary = result[1][0]
                self.assertEqual(summary["sequential_reference_seconds"], 2.0)
                self.assertAlmostEqual(
                    summary["speedup"], 2.0 / summary["median_max_seconds"]
                )
                self.assertAlmostEqual(
                    summary["parallel_efficiency"],
                    summary["speedup"] / comm.Get_size(),
                )
            except Exception as caught:
                error = f"{type(caught).__name__}: {caught}"
            finally:
                temporary_directory.cleanup()
        error = comm.bcast(error, root=config.root)
        if error is not None:
            self.fail(error)

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            MPIBenchmarkConfig(sizes=(0,)).validated(MPI.COMM_WORLD.Get_size())


if __name__ == "__main__":
    unittest.main()
