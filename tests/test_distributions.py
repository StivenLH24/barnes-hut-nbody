import hashlib
import io
import math
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from benchmarks.physical_validation import ROOT, ValidationConfig, _checked_state, energy_rows, run_backend
from benchmarks.runner import generate_particles
from python.sequential.distributions import (
    CENTER_A, CENTER_B, CONCENTRATED_CENTER, MINIMUM_PARTICLES,
    generate_distribution, main, write_distribution,
)
from python.sequential.initial_conditions import load_initial_conditions


ADVERSARIAL = ("colliding_clusters", "concentrated", "asymmetric")
SEED = 1729


class DistributionTests(unittest.TestCase):
    def test_reproducibility_and_different_seeds(self):
        for name in MINIMUM_PARTICLES:
            with self.subTest(distribution=name):
                state = generate_distribution(name, 11, SEED)
                self.assertEqual(state, generate_distribution(name, 11, SEED))
                self.assertNotEqual(state[0], generate_distribution(name, 11, SEED + 1)[0])
                self.assertEqual([len(field) for field in state], [11, 11, 11])
                self.assertEqual(state[2], [1 / 11] * 11)
                self.assertTrue(all(math.isfinite(value) for field in state[:2]
                                    for vector in field for value in vector))

    def test_uniform_matches_historical_sequence(self):
        historical = generate_particles(13, SEED)
        self.assertEqual(generate_distribution("uniform", 13, SEED), historical)
        self.assertTrue(all(0 <= value < 1 for position in historical[0] for value in position))

    def test_colliding_geometry_velocity_shuffle_and_momentum(self):
        for n in (8, 9):
            with self.subTest(n=n):
                positions, velocities, masses = generate_distribution("colliding_clusters", n, SEED)
                x_velocities = [velocity[0] for velocity in velocities]
                self.assertEqual(x_velocities.count(0.5), (n + 1) // 2)
                self.assertEqual(x_velocities.count(-0.5), n // 2)
                self.assertNotEqual(x_velocities, sorted(x_velocities, reverse=True))
                self.assertNotEqual(x_velocities, sorted(x_velocities))
                for position, velocity in zip(positions, velocities, strict=True):
                    center = CENTER_A if velocity[0] > 0 else CENTER_B
                    self.assertLessEqual(math.dist(position, center), 0.1)
                    self.assertEqual(velocity[1:], [0, 0])
                self.assertAlmostEqual(math.fsum(m * vx for m, vx in zip(masses, x_velocities)),
                                       0.5 * (n % 2) / n)

    def test_concentrated_samples_inside_sphere(self):
        positions, velocities, _ = generate_distribution("concentrated", 12, SEED)
        distances = [math.dist(position, CONCENTRATED_CENTER) for position in positions]
        self.assertTrue(all(distance < 0.1 for distance in distances))
        self.assertLess(min(distances), 0.075)
        self.assertEqual(velocities, [[0, 0, 0]] * 12)

    def test_asymmetric_rounding_and_distinct_geometry(self):
        for n, expected_a in ((2, 1), (9, 8), (10, 9), (12, 10)):
            with self.subTest(n=n):
                positions, velocities, _ = generate_distribution("asymmetric", n, SEED)
                first = [point for point in positions if math.dist(point, CENTER_A) <= 0.05]
                second = [point for point in positions if math.dist(point, CENTER_B) <= 0.15]
                self.assertEqual(len(first), expected_a)
                self.assertEqual(len(second), n - expected_a)
                self.assertEqual(velocities, [[0, 0, 0]] * n)

    def test_custom_radius_and_approach_speed(self):
        positions, velocities, _ = generate_distribution(
            "colliding_clusters", 8, SEED, radius=0.2, approach_speed=0.3,
        )
        for position, velocity in zip(positions, velocities, strict=True):
            self.assertLessEqual(math.dist(position, CENTER_A if velocity[0] > 0 else CENTER_B), 0.2)
            self.assertEqual(abs(velocity[0]), 0.3)
        concentrated, _, _ = generate_distribution("concentrated", 1, SEED, radius=0.2)
        self.assertLessEqual(math.dist(concentrated[0], CONCENTRATED_CENTER), 0.2)

    def test_invalid_inputs_and_geometry(self):
        for args, kwargs in (
            (("unknown", 2, SEED), {}),
            (("uniform", 0, SEED), {}),
            (("uniform", True, SEED), {}),
            (("concentrated", 2, False), {}),
            (("colliding_clusters", 1, SEED), {}),
            (("asymmetric", 1, SEED), {}),
            (("colliding_clusters", 2, SEED), {"radius": 0.26}),
            (("concentrated", 2, SEED), {"radius": float("nan")}),
            (("concentrated", 2, SEED), {"radius": 0}),
            (("colliding_clusters", 2, SEED), {"approach_speed": float("inf")}),
            (("colliding_clusters", 2, SEED), {"approach_speed": -1}),
            (("uniform", 2, SEED), {"radius": 0.1}),
            (("asymmetric", 2, SEED), {"approach_speed": 0.5}),
        ):
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(ValueError):
                generate_distribution(*args, **kwargs)

    def test_cli_reports_checksum_and_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "particles.txt"
            args = ["--distribution", "uniform", "--n", "7", "--seed", str(SEED),
                    "--output", str(output)]
            with redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(args), 0)
            original = output.read_bytes()
            self.assertIn(hashlib.sha256(original).hexdigest(), stdout.getvalue())
            self.assertIn("N=7 distribution=uniform seed=1729 total_mass=1", stdout.getvalue())
            self.assertEqual(load_initial_conditions(output), generate_particles(7, SEED))
            with self.assertRaisesRegex(FileExistsError, "particles.txt"):
                write_distribution(output, "uniform", 8, SEED)
            self.assertEqual(output.read_bytes(), original)

    def test_seven_column_round_trip_in_both_readers(self):
        binary = ROOT / "build" / "test_initial_conditions"
        self.assertTrue(binary.is_file(), "Run make -C c ../build/test_initial_conditions first.")
        with tempfile.TemporaryDirectory() as directory:
            for name in MINIMUM_PARTICLES:
                with self.subTest(distribution=name):
                    state = generate_distribution(name, 9, SEED)
                    path = Path(directory) / f"{name}.txt"
                    duplicate = path.with_suffix(".copy.txt")
                    digest, mass = write_distribution(path, name, 9, SEED)
                    self.assertEqual(write_distribution(duplicate, name, 9, SEED), (digest, mass))
                    self.assertEqual(path.read_bytes(), duplicate.read_bytes())
                    rows = path.read_text(encoding="ascii").splitlines()
                    self.assertEqual(rows, [
                        " ".join(format(x, ".17g") for x in (*p, *v, m))
                        for p, v, m in zip(*state, strict=True)
                    ])
                    self.assertEqual(load_initial_conditions(path), state)
                    result = subprocess.run([str(binary), str(path)], check=True, capture_output=True,
                                            text=True, timeout=10)
                    self.assertEqual([list(map(float, row.split())) for row in result.stdout.splitlines()],
                                     [p + v + [m] for p, v, m in zip(*state, strict=True)])


class DistributionCpuTests(unittest.TestCase):
    def _integrate(self, backend, workers):
        with tempfile.TemporaryDirectory() as directory:
            for name in ADVERSARIAL:
                with self.subTest(backend=backend, distribution=name):
                    path = Path(directory) / f"{name}.txt"
                    write_distribution(path, name, 9, SEED)
                    state = load_initial_conditions(path)
                    config = ValidationConfig("energy", backend, 1, 0.5, 0.01, workers, 0.001, 2, 1)
                    samples, final = run_backend(state, config, timeout=20)
                    _checked_state(final, state)
                    self.assertEqual([row["step"] for row in energy_rows(samples, config)], [0, 1, 2])

    def test_sequential(self):
        self._integrate("sequential", 1)

    def test_multiprocessing(self):
        self._integrate("multiprocessing", 2)

    def test_mpi(self):
        self._integrate("mpi", 2)

    def test_openmp(self):
        self._integrate("openmp", 2)


if __name__ == "__main__":
    unittest.main()
