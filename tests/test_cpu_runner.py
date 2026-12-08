import csv
import io
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from benchmarks import run_cpu


DEMO = run_cpu.ROOT / "data" / "demo" / "initial_conditions.txt"


def _arguments(backend, input_path, output_path, workers):
    return [
        "--backend", backend, "--input", str(input_path), "--output", str(output_path),
        "--workers", str(workers), "--theta", "0", "--epsilon", "0.1", "--g", "1",
        "--dt", "0.01", "--steps", "2", "--repetitions", "1",
    ]


class CpuRunnerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.input = self.directory / "initial conditions.txt"
        self.output = self.directory / "new results" / "result file.csv"
        self.input.touch()  # Command construction must not parse the file.

    def test_builds_each_native_command_without_shell(self):
        programs = {
            "MPIEXEC": str(self.directory / "MPI launcher"),
            "MPI_PYTHON": str(self.directory / "MPI python"),
            "BH_BENCHMARK": str(self.directory / "C benchmark"),
        }
        cases = (
            ("sequential", 1, [sys.executable, "-B", "-m", "benchmarks.runner",
                               "--workload", "integration", "--sequential-only"],
             ["--output", str(self.output)]),
            ("multiprocessing", 2, [sys.executable, "-B", "-m", "benchmarks.runner",
                                    "--workload", "integration", "--processes", "2"],
             ["--output", str(self.output)]),
            ("mpi", 2, [programs["MPIEXEC"], "-n", "2", programs["MPI_PYTHON"], "-B", "-m",
                        "benchmarks.mpi_runner", "--workload", "integration", "--warmups", "0"],
             ["--summary-output", str(self.output), "--raw-output",
              str(self.output.with_name("result file.raw.csv"))]),
            ("openmp", 2, [programs["BH_BENCHMARK"]],
             ["--threads", "2", "--variant", "openmp", "--csv", str(self.output)]),
        )
        common = [
            "--input", str(self.input), "--theta", "0.0", "--epsilon", "0.1", "--G", "1.0",
            "--dt", "0.01", "--steps", "2", "--repetitions", "1",
        ]
        for backend, workers, prefix, suffix in cases:
            with (
                self.subTest(backend=backend),
                patch.dict(os.environ, programs),
                patch.object(run_cpu.shutil, "which", side_effect=lambda value: value),
                patch.object(run_cpu.subprocess, "Popen") as popen,
            ):
                popen.return_value.wait.return_value = 0
                self.assertEqual(run_cpu.main(_arguments(backend, self.input, self.output, workers)), 0)
                popen.assert_called_once_with(
                    prefix + common + suffix, cwd=run_cpu.ROOT, start_new_session=os.name == "posix",
                )

    def test_dry_run_round_trips_spaces_and_does_not_launch_or_create_output(self):
        with (
            patch.dict(os.environ, {"BH_BENCHMARK": str(self.directory / "missing binary")}),
            patch.object(run_cpu.subprocess, "Popen") as popen,
            redirect_stdout(io.StringIO()) as stdout,
        ):
            self.assertEqual(run_cpu.main(
                _arguments("openmp", self.input, self.output, 12) + ["--dry-run"],
            ), 0)
        label, command = stdout.getvalue().strip().split(": ", 1)
        self.assertEqual(label, "Dry-run (openmp)")
        self.assertEqual(shlex.split(command)[0], str(self.directory / "missing binary"))
        self.assertIn(str(self.input), shlex.split(command))
        self.assertIn(str(self.output), shlex.split(command))
        popen.assert_not_called()
        self.assertFalse(self.output.parent.exists())

    def test_invalid_options_are_rejected_before_launch(self):
        cases = (
            ("gpu", 1, self.input, [], "invalid choice"),
            ("sequential", 2, self.input, [], "requiere --workers 1"),
            ("mpi", 0, self.input, [], "entero positivo"),
            ("openmp", 1, self.input, ["--steps", "0"], "entero positivo"),
            ("openmp", 1, self.input, ["--repetitions", "-1"], "entero positivo"),
            ("openmp", 1, self.input, ["--theta", "-1"], "no negativo"),
            ("openmp", 1, self.input, ["--epsilon", "nan"], "finito y positivo"),
            ("openmp", 1, self.input, ["--g", "inf"], "finito y positivo"),
            ("openmp", 1, self.input, ["--dt", "0"], "finito y positivo"),
            ("sequential", 1, self.input.with_name("missing"), [], "no es un archivo existente"),
        )
        for backend, workers, source, extra, message in cases:
            with self.subTest(backend=backend, extra=extra):
                self._assert_cli_error(_arguments(backend, source, self.output, workers) + extra, message)

    def _assert_cli_error(self, args, message):
        with (
            patch.object(run_cpu.subprocess, "Popen") as popen,
            redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as caught,
        ):
            run_cpu.main(args)
        self.assertEqual(caught.exception.code, 2)
        self.assertIn(message, stderr.getvalue())
        popen.assert_not_called()

    def test_refuses_existing_summary_or_raw_output(self):
        self.output.parent.mkdir()
        for existing in (self.output, self.output.with_name("result file.raw.csv")):
            with self.subTest(existing=existing):
                existing.write_text("historical", encoding="utf-8")
                self._assert_cli_error(_arguments("mpi", self.input, self.output, 2), "salida ya existe")
                self.assertEqual(existing.read_text(encoding="utf-8"), "historical")
                existing.unlink()

    def test_missing_executables_and_nested_mpi_have_clear_errors(self):
        with patch.object(run_cpu.shutil, "which", return_value=None):
            self._assert_cli_error(_arguments("sequential", self.input, self.output, 1), "Intérprete Python")
            self._assert_cli_error(_arguments("mpi", self.input, self.output, 2), "Lanzador MPI")
            self._assert_cli_error(_arguments("openmp", self.input, self.output, 2), run_cpu.BUILD_COMMAND)
        with patch.object(run_cpu.shutil, "which", side_effect=["/tmp/mpirun", None]):
            self._assert_cli_error(_arguments("mpi", self.input, self.output, 2), "MPI_PYTHON")
        with patch.dict(os.environ, {"OMPI_COMM_WORLD_SIZE": "2"}):
            self._assert_cli_error(_arguments("mpi", self.input, self.output, 2), "MPI anidados")

    def test_preserves_native_exit_codes_and_inherits_stderr(self):
        with patch.object(run_cpu.subprocess, "Popen") as popen:
            popen.return_value.wait.side_effect = [7, -signal.SIGTERM]
            for code in (7, 128 + signal.SIGTERM):
                self.assertEqual(run_cpu.main(_arguments("sequential", self.input, self.output, 1)), code)
            self.assertNotIn("stderr", popen.call_args.kwargs)

    @unittest.skipUnless(os.name == "posix", "POSIX process groups")
    def test_keyboard_interrupt_stops_only_the_child_group(self):
        with (
            patch.object(run_cpu.subprocess, "Popen") as popen,
            patch.object(run_cpu.os, "killpg") as kill_group,
            redirect_stderr(io.StringIO()),
        ):
            process = popen.return_value
            process.pid = 1234
            process.wait.side_effect = [KeyboardInterrupt(), subprocess.TimeoutExpired("native", 5), 0]
            self.assertEqual(run_cpu.main(_arguments("sequential", self.input, self.output, 1)), 130)
            self.assertEqual([call.args for call in kill_group.call_args_list],
                             [(1234, signal.SIGTERM), (1234, signal.SIGKILL)])


class CpuRunnerIntegrationTests(unittest.TestCase):
    def _run_backend(self, backend, workers):
        with tempfile.TemporaryDirectory(prefix="cpu integration ") as directory:
            output = Path(directory) / "summary result.csv"
            command = [sys.executable, "-B", "-m", "benchmarks.run_cpu",
                       *_arguments(backend, DEMO, output, workers)]
            result = subprocess.run(
                command, cwd=run_cpu.ROOT, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            with output.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            if backend == "mpi":
                with output.with_name("summary result.raw.csv").open(newline="", encoding="utf-8") as stream:
                    raw_rows = list(csv.DictReader(stream))
                self.assertEqual(sorted(int(row["rank"]) for row in raw_rows), list(range(workers)))
                self.assertEqual(sum(int(row["local_particle_count"]) for row in raw_rows), 2)
                self.assertEqual([(row["processes"], row["warmups"]) for row in rows], [(str(workers), "0")])
                rows += raw_rows
            elif backend == "openmp":
                self.assertEqual([(row["variant"], row["threads_used"]) for row in rows], [("openmp", str(workers))])
            else:
                expected = {"sequential": "1"}
                if backend == "multiprocessing":
                    expected["multiprocessing"] = str(workers)
                self.assertEqual(len(rows), len(expected))
                self.assertEqual({row["implementation"]: row["processes"] for row in rows}, expected)
            for row in rows:
                self.assertEqual(row["input_source"], "file")
                self.assertEqual(Path(row["input_path"]), DEMO)
                self.assertEqual(row["seed"], "")
                self.assertEqual(row.get("N", row.get("particle_count")), "2")
                self.assertEqual(int(row["steps"]), 2)
                if "workload" in row:
                    self.assertEqual(row["workload"], "integration")
                for key, value in (("theta", 0), ("epsilon", 0.1), ("G", 1), ("dt", 0.01)):
                    self.assertEqual(float(row[key]), value)

    def test_sequential(self):
        self._run_backend("sequential", 1)

    def test_multiprocessing(self):
        self._run_backend("multiprocessing", 2)

    def test_mpi(self):
        self._run_backend("mpi", 2)

    def test_openmp(self):
        self._run_backend("openmp", 2)


if __name__ == "__main__":
    unittest.main()
