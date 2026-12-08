import copy
import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from benchmarks import physical_validation as validation
from benchmarks.physical_validation import ValidationConfig
from benchmarks.validation import calculate_energy
from python.sequential.direct_force import compute_accelerations
from python.sequential.initial_conditions import load_initial_conditions
from tests.test_cross_implementation import ASYMMETRIC


DEMO = validation.ROOT / "data" / "demo" / "initial_conditions.txt"
CONFIGURATIONS = (("direct", 1), ("sequential", 1), ("multiprocessing", 2),
                  ("mpi", 2), ("openmp", 2))


class PhysicalMetricsTests(unittest.TestCase):
    def test_analytic_two_particle_energy(self):
        state = ([[-1, 0, 0], [3, 0, 0]], [[1, 0, 0], [0, 2, 0]], [2, 3])
        self.assertEqual(calculate_energy(*state, G=1, epsilon=3), (7.0, -1.2, 5.8))
        config = ValidationConfig("energy", "openmp", 1, 0, 3, 1, 0.01, 1, 2)
        samples, _ = validation.run_backend(state, config, timeout=15)
        self.assertEqual(samples[0], (0, 7.0, -1.2, 5.8))
        self.assertEqual([sample[0] for sample in samples], [0, 1])

    def test_drift_uses_sampled_maximum_and_distinct_final_value(self):
        config = ValidationConfig("energy", "direct", 1, 0, 0.1, 1, 0.01, 5, 2)
        rows = validation.energy_rows(
            [(0, 1, -5, -4), (2, 2, -5, -3), (4, 3, -5, -2), (5, 2, -5, -3)], config,
        )
        self.assertEqual([row["physical_time"] for row in rows], [0, 0.02, 0.04, 0.05])
        self.assertEqual([row["relative_drift_fraction"] for row in rows], [0, 0.25, 0.5, 0.25])
        self.assertEqual([row["max_observed_relative_drift_fraction"] for row in rows], [0.5] * 4)
        self.assertEqual(rows[-1]["final_relative_drift_fraction"], 0.25)

    def test_zero_initial_energy_and_zero_reference_acceleration(self):
        config = ValidationConfig("energy", "direct", 1, 0, 0.1, 1, 0.01, 2, 3)
        rows = validation.energy_rows([(0, 1, -1, 0), (2, 2, -1, 1)], config)
        self.assertEqual([row["absolute_drift"] for row in rows], [0, 1])
        for row in rows:
            self.assertIsNone(row["relative_drift_fraction"])
            self.assertIsNone(row["max_observed_relative_drift_fraction"])
            self.assertIsNone(row["final_relative_drift_fraction"])
        metrics = validation.force_metrics([[0, 0, 0]], [[3, 4, 0]])
        self.assertEqual(metrics["max_absolute_component"], 4)
        self.assertEqual(metrics["max_absolute_vector_norm"], 5)
        self.assertIsNone(metrics["relative_l2_fraction"])
        self.assertIsNone(metrics["mean_individual_relative_fraction"])
        self.assertEqual(metrics["undefined_individual_relative_count"], 1)
        near_zero = validation.force_metrics([[1e-300, 0, 0]], [[2e-300, 0, 0]])
        self.assertEqual(near_zero["relative_l2_fraction"], 1)

    def test_bad_ids_and_nonfinite_values_are_rejected(self):
        for pairs in ([(0, [0, 0, 0]), (0, [1, 0, 0])], [(0, [0, 0, 0])],
                      [(0, [0, 0, 0]), (1, [float("nan"), 0, 0])]):
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                validation._vectors_by_id(pairs, 2)


class PhysicalBackendTests(unittest.TestCase):
    def test_forces_match_direct_and_characterize_positive_theta(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "asymmetric.txt"
            path.write_text(ASYMMETRIC, encoding="ascii")
            state = load_initial_conditions(path)
        reference = compute_accelerations(state[0], state[2], G=1, epsilon=0.1)
        original = copy.deepcopy(state)
        for backend, workers in CONFIGURATIONS:
            for theta in ((0,) if backend == "direct" else (0, 0.5)):
                with self.subTest(backend=backend, theta=theta):
                    config = ValidationConfig("forces", backend, 1, theta, 0.1, workers)
                    pairs = validation.run_backend(state, config, timeout=20)
                    actual = validation._vectors_by_id(pairs, len(state[2]))
                    metrics = validation.force_metrics(reference, actual)
                    if theta == 0:
                        self.assertLessEqual(metrics["max_absolute_component"], 1e-12)
                    else:
                        self.assertGreater(metrics["max_absolute_component"], 1e-12)
                    self.assertEqual(state, original)
                    print(f"forces backend={backend} N=12 theta={theta} {json.dumps(metrics)}")

    def test_energy_observation_keeps_the_same_final_state_on_all_backends(self):
        state = load_initial_conditions(DEMO)
        original = copy.deepcopy(state)
        for backend, workers in CONFIGURATIONS:
            with self.subTest(backend=backend):
                config = ValidationConfig("energy", backend, 1, 0, 0.1, workers, 0.01, 5, 2)
                samples, final = validation.run_backend(state, config, timeout=20)
                _, unobserved = validation.run_backend(state, config, timeout=20, observe=False)
                self.assertEqual(final, unobserved)
                self.assertEqual(state, original)
                validation._checked_state(final, state)
                rows = validation.energy_rows(samples, config)
                self.assertEqual([row["step"] for row in rows], [0, 2, 4, 5])
                for actual, expected in zip(samples[-1][1:], calculate_energy(*final, epsilon=0.1), strict=True):
                    self.assertAlmostEqual(actual, expected, places=14)
                print(f"energy backend={backend} N=2 {json.dumps(rows[-1])}")


class PhysicalCliTests(unittest.TestCase):
    def test_csv_metadata_and_constant_duration(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            digests = []
            for dt, steps in (("0.01", "4"), ("0.005", "8")):
                output = Path(directory) / f"energy-{steps}.csv"
                validation.main([
                    "--mode", "energy", "--backend", "sequential", "--input", str(DEMO),
                    "--g", "1", "--theta", "0", "--epsilon", "0.1",
                    "--dt", dt, "--steps", steps, "--duration", "0.04", "--energy-every", "3",
                    "--output", str(output),
                ])
                with output.open(newline="", encoding="utf-8") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(rows[0]["step"], "0")
                self.assertEqual(rows[-1]["step"], steps)
                self.assertEqual(rows[-1]["physical_time"], "0.04")
                self.assertEqual(rows[-1]["duration"], "0.04")
                self.assertEqual(rows[-1]["input_source"], "file")
                self.assertEqual(rows[-1]["input_path"], str(DEMO))
                self.assertEqual(rows[-1]["seed"], "")
                self.assertEqual(rows[-1]["N"], "2")
                self.assertEqual(rows[-1]["energy_every"], "3")
                digests.append(rows[-1]["state_sha256"])
            self.assertEqual(digests[0], digests[1])

    def test_generated_state_zero_force_uses_na_in_csv(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory) / "forces.csv"
            validation.main([
                "--mode", "forces", "--backend", "direct", "--n", "1", "--seed", "1729",
                "--g", "1", "--theta", "0", "--epsilon", "0.1", "--output", str(output),
            ])
            with output.open(newline="", encoding="utf-8") as stream:
                row = next(csv.DictReader(stream))
        self.assertEqual(row["relative_l2_fraction"], "n/a")
        self.assertEqual(row["max_absolute_component"], "0.0")
        self.assertEqual(row["seed"], "1729")
        self.assertEqual(row["input_source"], "generated")

    def test_existing_output_and_wrong_duration_fail_before_solving(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.csv"
            args = [
                "--mode", "energy", "--backend", "direct", "--input", str(DEMO),
                "--g", "1", "--theta", "0", "--epsilon", "0.1", "--dt", "0.01",
                "--steps", "2", "--energy-every", "1", "--output", str(output),
            ]
            output.write_text("historical", encoding="ascii")
            with patch.object(validation, "run_backend") as backend, redirect_stderr(io.StringIO()) as stderr:
                for extra, error in (([], "salida ya existe"), (["--duration", "1"], "dt * steps")):
                    with self.assertRaises(SystemExit) as caught:
                        validation.main(args + extra)
                    self.assertEqual(caught.exception.code, 2)
                    self.assertIn(error, stderr.getvalue())
                backend.assert_not_called()
            self.assertEqual(output.read_text(encoding="ascii"), "historical")


if __name__ == "__main__":
    unittest.main()
