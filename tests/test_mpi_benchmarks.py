"""Pruebas unitarias y MPI del runner experimental MPI."""

import csv
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mpi4py import MPI

from benchmarks import mpi_runner
from benchmarks.mpi_runner import (
    MPIBenchmarkConfig,
    _hardware_metadata,
    _load_sequential_reference,
    run_mpi_benchmarks,
    write_results,
)
from benchmarks.runner import generate_particles
from python.sequential.direct_force import compute_accelerations
from python.sequential.leapfrog import integrate


class MPIBenchmarkTests(unittest.TestCase):
    @staticmethod
    def _load_reference(config, rows):
        fields = ("implementation", "workload", "particle_count", "seed", "theta",
                  "epsilon", "G", "dt", "steps", "median_seconds", "input_source", "input_path")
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

    def test_file_reference_requires_matching_path_and_empty_seed(self):
        config = MPIBenchmarkConfig(sizes=(9,), workloads=("accelerations",),
                                    input_path=Path("particles.txt"))
        row = self._reference_row(seed="", input_source="file", input_path="particles.txt")
        reference, error = self._load_reference(config, [self._reference_row(
            input_source="generated", input_path=""), row])
        self.assertIsNone(error)
        self.assertEqual(reference, {(9, "accelerations"): 2.0})
        reference, error = self._load_reference(config, [dict(row, input_path="other.txt")])
        self.assertIsNone(reference)
        self.assertIn("no tiene baseline secuencial compatible", error[1])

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


class MPIExternalInputTests(unittest.TestCase):
    def setUp(self):
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        directory_path = None
        if self.rank == 0:
            directory = tempfile.TemporaryDirectory()
            self.addCleanup(directory.cleanup)
            directory_path = directory.name
        self.directory = Path(self.comm.bcast(directory_path, root=0))
        self.path = self.directory / "particles.txt"
        self.contents = "-2 0 1 0.2 -0.5 0 2\n1 -1 0 -0.3 0 0.1 0\n"
        self.state = (
            [[-2.0, 0.0, 1.0], [1.0, -1.0, 0.0]],
            [[0.2, -0.5, 0.0], [-0.3, 0.0, 0.1]],
            [2.0, 0.0],
        )
        self.raw = self.directory / "raw.csv"
        self.summary = self.directory / "summary.csv"
        self.args = [
            "--input", str(self.path), "--raw-output", str(self.raw),
            "--summary-output", str(self.summary), "--theta", "0",
            "--epsilon", "0.1", "--dt", "0.01", "--steps", "2",
            "--repetitions", "2", "--warmups", "1",
        ]

    def test_cli_loads_once_and_repeats_both_workloads_from_same_state(self):
        if self.rank == 0:
            self.path.write_text(self.contents, encoding="utf-8")
        self.comm.Barrier()
        observed = []

        def watch(operation):
            def wrapped(comm, positions, velocities, masses, config):
                result = operation(comm, positions, velocities, masses, config)
                observed.append(((positions, velocities, masses), result))
                return result
            return wrapped

        with (
            patch.object(mpi_runner, "load_initial_conditions",
                         wraps=mpi_runner.load_initial_conditions) as load,
            patch.object(mpi_runner, "generate_particles") as generate,
            patch.object(mpi_runner, "_run_accelerations",
                         side_effect=watch(mpi_runner._run_accelerations)),
            patch.object(mpi_runner, "_run_integration",
                         side_effect=watch(mpi_runner._run_integration)),
            redirect_stdout(io.StringIO()),
        ):
            mpi_runner.main(self.args)

        self.assertEqual(load.call_count, int(self.rank == 0))
        generate.assert_not_called()
        self.assertEqual(len(observed), 6)
        direct_accelerations = compute_accelerations(self.state[0], self.state[2], epsilon=0.1)
        direct_positions, direct_velocities = integrate(
            *self.state, 0.01, 2, "direct", epsilon=0.1,
        )
        for index, (initial, (ids, count, result)) in enumerate(observed):
            self.assertEqual(initial, self.state if self.rank == 0 else (None, None, None))
            self.assertEqual(count, len(ids))
            self.assertEqual(count, int(self.rank < 2) if self.comm.Get_size() > 1 else 2)
            for offset, particle_id in enumerate(ids):
                if index < 3:
                    pairs = ((result[offset], direct_accelerations[particle_id]),)
                else:
                    self.assertEqual(result.masses[offset], self.state[2][particle_id])
                    pairs = ((result.positions[offset], direct_positions[particle_id]),
                             (result.velocities[offset], direct_velocities[particle_id]))
                for actual, expected in pairs:
                    for value, reference in zip(actual, expected):
                        self.assertAlmostEqual(value, reference, places=12)
        if self.rank == 0:
            for path in (self.raw, self.summary):
                with path.open(newline="", encoding="utf-8") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual({row["workload"] for row in rows}, {"accelerations", "integration"})
                for row in rows:
                    self.assertEqual(row["N"], "2")
                    self.assertEqual(row["seed"], "")
                    self.assertEqual(row["input_source"], "file")
                    self.assertEqual(row["input_path"], str(self.path))
                    if path == self.raw:
                        self.assertEqual(row["validated_global_id_count"], "2")

    def test_matching_explicit_size(self):
        if self.rank == 0:
            self.path.write_text(self.contents, encoding="utf-8")
        self.comm.Barrier()
        with redirect_stdout(io.StringIO()):
            mpi_runner.main(self.args + ["--sizes", "2", "--workload", "accelerations"])
        if self.rank == 0:
            self.assertTrue(self.summary.is_file())

    def test_unrepresentable_local_mass_exits_collectively(self):
        if self.rank == 0:
            count = self.comm.Get_size() + 1
            self.path.write_text("0 0 0 0 0 0 1e308\n" * count, encoding="utf-8")
        self.comm.Barrier()
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as caught:
            mpi_runner.main(self.args + ["--workload", "accelerations"])
        self.assertEqual(caught.exception.code, 1)
        if self.rank == 0:
            self.assertIn("masa total del nodo", stderr.getvalue())
            self.assertFalse(self.raw.exists())

    def test_invalid_input_exits_collectively_before_distributing(self):
        for contents, extra, message in (
            (None, [], "No se pudo cargar --input"),
            ("", [], "no contiene partículas"),
            ("0 0\n", [], "Línea 1"),
            (self.contents, ["--sizes", "3"], "contiene 2 partículas"),
            (self.contents, ["--sizes", "2", "3"], "único tamaño"),
            (self.contents, ["--seed", "1729"], "--seed solo se usa"),
        ):
            with self.subTest(extra=extra, message=message):
                if self.rank == 0 and contents is not None:
                    self.path.write_text(contents, encoding="utf-8")
                self.comm.Barrier()
                with (
                    patch.object(mpi_runner, "_run_accelerations") as accelerations,
                    patch.object(mpi_runner, "_run_integration") as integration,
                    redirect_stderr(io.StringIO()) as stderr,
                    self.assertRaises(SystemExit) as caught,
                ):
                    mpi_runner.main(self.args + extra)
                self.assertNotEqual(caught.exception.code, 0)
                accelerations.assert_not_called()
                integration.assert_not_called()
                if self.rank == 0:
                    self.assertIn(message, stderr.getvalue())
                    self.assertFalse(self.raw.exists())
                else:
                    self.assertEqual(stderr.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
