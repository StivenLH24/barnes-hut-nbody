import csv
import math
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from benchmarks.validation import calculate_energy
from python.sequential.distributions import write_distribution
from python.sequential.initial_conditions import (
    generate_initial_conditions,
    write_initial_conditions,
)
from python.sequential.leapfrog import integrate


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "build" / "bh_benchmark"


class CInitialConditionsAndRunnerTests(unittest.TestCase):
    def test_canonical_generation_matches_python_benchmark_generator(self):
        from benchmarks.runner import generate_particles

        state = generate_initial_conditions(7, 1729)
        positions, velocities, masses = generate_particles(7, 1729)
        self.assertEqual(state["positions"], positions)
        self.assertEqual(state["velocities"], velocities)
        self.assertEqual(state["masses"], masses)
        self.assertEqual(len(state["positions"]), 7)

    def test_export_and_runner_load_same_initial_state_for_both_variants(self):
        self.assertTrue(RUNNER.exists(), "Run make -C c ../build/bh_benchmark first.")
        with tempfile.TemporaryDirectory() as directory:
            initial_path = Path(directory) / "initial.txt"
            csv_path = Path(directory) / "measurements.csv"
            state = write_initial_conditions(
                initial_path,
                9,
                1729,
                bounds=((-2.0, 2.0), (-1.0, 3.0), (0.0, 4.0)),
            )
            exported_lines = initial_path.read_text(encoding="ascii").splitlines()
            self.assertEqual(exported_lines[0], "BHIC 1")
            self.assertEqual(
                [int(exported_lines[index + 5].split()[0]) for index in range(9)],
                list(range(9)),
            )
            for index, line in enumerate(exported_lines[5:14]):
                fields = line.split()
                exported_values = [float(value) for value in fields[1:]]
                expected_values = (
                    state["positions"][index]
                    + state["velocities"][index]
                    + [state["masses"][index]]
                )
                self.assertEqual(exported_values, expected_values)
            result = subprocess.run(
                [
                    str(RUNNER), "--input", str(initial_path), "--csv", str(csv_path),
                    "--n", "9", "--dt", "0.0001", "--steps", "1",
                    "--theta", "0.0", "--epsilon", "0.01", "--G", "1.0",
                    "--threads", "2", "--schedule", "guided", "--repetitions", "1",
                    "--variant", "both",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            with csv_path.open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual([row["variant"] for row in rows], ["sequential", "openmp"])
            self.assertTrue(all(row["N"] == "9" and row["seed"] == "1729" for row in rows))
            self.assertTrue(all(row["input_source"] == "bhic1" for row in rows))
            self.assertTrue(all(row["input_path"] == str(initial_path) for row in rows))
            self.assertTrue(all(row["threads_used"] == expected for row, expected in zip(rows, ("1", "2"))))
            self.assertTrue(all(row["schedule"] == "guided" for row in rows))
            self.assertTrue(all(row["exit_code"] == "0" for row in rows))
            self.assertTrue(all(row["xmin"] == "-2" and row["zmax"] == "4" for row in rows))
            self.assertEqual(rows[0]["total_initial"], rows[1]["total_initial"])
            self.assertTrue(all(row["build_flags"] and row["compiler"] for row in rows))
            for row in rows:
                for field in (
                    "morton_seconds", "octree_seconds", "acceleration_seconds",
                    "integration_seconds", "energy_seconds", "total_initial",
                    "total_final", "relative_energy_drift",
                ):
                    self.assertTrue(math.isfinite(float(row[field])), field)
            self.assertEqual(state["bounds"], [(-2.0, 2.0), (-1.0, 3.0), (0.0, 4.0)])

    def test_export_rejects_invalid_bounds_and_size(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "bad.bhic"
            for count, bounds in (
                (0, ((0, 1),) * 3),
                (2, ((1, 0), (0, 1), (0, 1))),
                (2, ((0, math.inf), (0, 1), (0, 1))),
            ):
                with self.subTest(count=count, bounds=bounds), self.assertRaises(ValueError):
                    write_initial_conditions(output, count, 1, bounds)


class CExternalInputTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(RUNNER.exists(), "Run make -C c ../build/bh_benchmark first.")
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'particles,"external".bhic'
        self.output = Path(directory.name) / "measurements.csv"
        self.contents = "-2 0 1 0.2 -0.5 0 2\n1 -1 0 -0.3 0 0.1 0.75\n"

    def run_c(self, *options):
        return subprocess.run(
            [str(RUNNER), "--input", str(self.path), "--csv", str(self.output),
             "--dt", "0.01", "--steps", "2", "--theta", "0", "--epsilon", "0.1",
             *options],
            check=False, capture_output=True, text=True, timeout=15,
        )

    def test_external_run_matches_direct_energy_with_one_and_two_threads(self):
        self.path.write_text(self.contents, encoding="ascii")
        positions = [[-2.0, 0.0, 1.0], [1.0, -1.0, 0.0]]
        velocities = [[0.2, -0.5, 0.0], [-0.3, 0.0, 0.1]]
        masses = [2.0, 0.75]
        final = integrate(positions, velocities, masses, 0.01, 2, "direct", epsilon=0.1)
        reference = (
            calculate_energy(positions, velocities, masses, epsilon=0.1),
            calculate_energy(*final, masses, epsilon=0.1),
        )
        for threads, size_args in (("1", ()), ("2", ("--n", "2"))):
            with self.subTest(threads=threads):
                self.output = self.output.with_name(f"measurements-{threads}.csv")
                result = self.run_c(
                    "--threads", threads, "--repetitions", "2", "--variant", "both",
                    *size_args,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                with self.output.open(newline="", encoding="utf-8") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(
                    [(row["repetition"], row["variant"], row["threads_used"]) for row in rows],
                    [("1", "sequential", "1"), ("1", "openmp", threads),
                     ("2", "sequential", "1"), ("2", "openmp", threads)],
                )
                for row in rows:
                    self.assertEqual(row["N"], "2")
                    self.assertEqual(row["seed"], "")
                    self.assertEqual(row["input_source"], "file")
                    self.assertEqual(row["input_path"], str(self.path))
                    self.assertEqual(row["input_file"], str(self.path))
                    self.assertEqual(row["exit_code"], "0")
                    self.assertEqual(
                        tuple(float(row[key]) for key in ("xmin", "ymin", "zmin", "xmax", "ymax", "zmax")),
                        (-2.0, -1.0, 0.0, 1.0, 0.0, 1.0),
                    )
                    for stage, energies in zip(("initial", "final"), reference):
                        for quantity, expected in zip(("kinetic", "potential", "total"), energies):
                            self.assertAlmostEqual(float(row[f"{quantity}_{stage}"]), expected, places=12)

    def test_invalid_inputs_do_not_create_output(self):
        for contents, options, message in (
            (None, (), "Cannot open input"),
            ("", (), "no particles found"),
            (" \t\n", (), "no particles found"),
            ("0 0 0 0 0 0 1\n\n1 2 3\n", (), "line 3"),
            ("BHIC 1\nN 2\n" + self.contents, (), "(BHIC 1)"),
            ("BHIC 2\n" + self.contents, (), "(BHIC 1)"),
            (self.contents, ("--n", "3"), "contains 2 particles"),
            (self.contents, ("--n", "0"), "Usage:"),
        ):
            with self.subTest(contents=contents, options=options):
                if contents is not None:
                    self.path.write_text(contents, encoding="ascii")
                result = self.run_c(*options)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(message, result.stderr)
                self.assertFalse(self.output.exists())

    def test_skip_energy_preserves_integration_and_reports_effective_team(self):
        self.path.write_text(self.contents, encoding="ascii")
        result = subprocess.run(
            [str(RUNNER), "--input", str(self.path), "--csv", str(self.output),
             "--variant", "both", "--threads", "4", "--steps", "1", "--skip-energy"],
            env={**os.environ, "OMP_THREAD_LIMIT": "2"},
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        with self.output.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([(row["variant"], row["threads_used"]) for row in rows],
                         [("sequential", "1"), ("openmp", "2")])
        for row in rows:
            self.assertEqual(row["steps"], "1")
            self.assertEqual(row["status_code"], "0")
            for field in ("morton_seconds", "octree_seconds", "acceleration_seconds",
                          "integration_seconds"):
                self.assertTrue(math.isfinite(float(row[field])), field)
            for field in ("energy_seconds", "kinetic_initial", "potential_initial",
                          "total_initial", "kinetic_final", "potential_final",
                          "total_final", "relative_energy_drift"):
                self.assertTrue(math.isnan(float(row[field])), field)

    def test_external_run_refuses_to_overwrite_existing_csv(self):
        self.path.write_text(self.contents, encoding="ascii")
        self.output.write_text("historical\n", encoding="ascii")
        result = self.run_c()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("Cannot open CSV output", result.stderr)
        self.assertEqual(self.output.read_text(encoding="ascii"), "historical\n")


class OpenMPThreadDiagnosticsTests(unittest.TestCase):
    def test_external_adversarial_thread_csv_and_runtime_team_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "asymmetric.txt"
            write_distribution(path, "asymmetric", 2, 1729)
            for schedule, limit in (("static", 4), ("dynamic", 2), ("guided", 4)):
                with self.subTest(schedule=schedule):
                    output = path.with_name(f"{schedule}-global.csv")
                    threads = path.with_name(f"{schedule}-threads.csv")
                    command = [
                        str(RUNNER), "--input", str(path), "--csv", str(output),
                        "--thread-output", str(threads), "--variant", "openmp", "--threads", "4",
                        "--schedule", schedule, "--theta", "0.5", "--epsilon", "0.01", "--G", "1",
                        "--dt", "0.00125", "--steps", "2", "--repetitions", "2",
                    ]
                    result = subprocess.run(command, capture_output=True, text=True, timeout=15,
                                            env={**os.environ, "OMP_THREAD_LIMIT": str(limit)})
                    self.assertEqual(result.returncode, 0, result.stderr)
                    with output.open(newline="", encoding="utf-8") as stream:
                        global_rows = list(csv.DictReader(stream))
                    self.assertEqual([row["threads_used"] for row in global_rows], [str(limit)] * 2)
                    with threads.open(newline="", encoding="utf-8") as stream:
                        rows = list(csv.DictReader(stream))
                    groups = {}
                    for row in rows:
                        self.assertEqual((row["N"], row["threads_requested"], row["threads_effective"]),
                                         ("2", "4", str(limit)))
                        self.assertEqual((row["schedule"], row["input_source"], row["input_path"],
                                          row["seed"], row["steps"]), (schedule, "file", str(path), "", "2"))
                        self.assertTrue(math.isfinite(float(row["work_seconds"])))
                        self.assertGreaterEqual(float(row["work_seconds"]), 0)
                        key = row["repetition"], row["phase"], row["evaluation"]
                        groups.setdefault(key, []).append(row)
                    self.assertEqual(set(groups), {
                        (rep, phase, evaluation) for rep in ("1", "2")
                        for phase, evaluation in (("benchmark_initial", "0"), ("integration", "0"),
                                                  ("integration", "1"), ("integration", "2"))
                    })
                    for group in groups.values():
                        self.assertEqual(sorted(int(row["thread_id"]) for row in group), list(range(limit)))
                        self.assertEqual(sum(int(row["targets"]) for row in group), 2)
                        if limit == 4:
                            self.assertGreaterEqual(sum(row["targets"] == "0" for row in group), 2)
                    before = threads.read_bytes()
                    command[command.index("--csv") + 1] = str(path.with_name(f"retry-{schedule}.csv"))
                    repeat = subprocess.run(command, capture_output=True, text=True, timeout=15)
                    self.assertEqual(repeat.returncode, 2)
                    self.assertEqual(threads.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
