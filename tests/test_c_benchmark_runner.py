import csv
import math
import subprocess
import tempfile
import unittest
from pathlib import Path

from python.sequential.initial_conditions import (
    generate_initial_conditions,
    write_initial_conditions,
)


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
        self.assertTrue(RUNNER.exists(), "Build the C runner with make -C c test first.")
        with tempfile.TemporaryDirectory() as directory:
            initial_path = Path(directory) / "initial.bhic"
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


if __name__ == "__main__":
    unittest.main()
