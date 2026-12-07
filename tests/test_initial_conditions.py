import tempfile
import unittest
from pathlib import Path

from python.sequential.initial_conditions import load_initial_conditions
from python.sequential.leapfrog import integrate


class InitialConditionsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "particles.txt"

    def test_loads_multiple_particles_in_input_order(self):
        self.path.write_text(
            "\n  2 -3 4 0.5 -1 2 7\n \t\n"
            "-1e1\t2.5E+1\t0\t-3e-1\t4\t5\t2.5e0\n"
            "0 0 -5 0 0 0 0\n\n",
            encoding="utf-8",
        )

        positions, velocities, masses = load_initial_conditions(self.path)

        self.assertEqual(positions, [[2.0, -3.0, 4.0], [-10.0, 25.0, 0.0], [0.0, 0.0, -5.0]])
        self.assertEqual(velocities, [[0.5, -1.0, 2.0], [-0.3, 4.0, 5.0], [0.0, 0.0, 0.0]])
        self.assertEqual(masses, [7.0, 2.5, 0.0])

    def test_loads_single_particle_without_final_newline(self):
        self.path.write_text("1 2 3 4 5 6 7", encoding="utf-8")

        self.assertEqual(
            load_initial_conditions(str(self.path)),
            ([[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]], [7.0]),
        )

    def test_missing_file_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            load_initial_conditions(self.path)

    def test_rejects_file_without_particles(self):
        for content in ("", "\n \t\n"):
            with self.subTest(content=content):
                self.path.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "no contiene partículas"):
                    load_initial_conditions(self.path)

    def test_rejects_invalid_rows_and_reports_physical_line_number(self):
        for row, message in (
            ("0 0 0 0 0 1", "se esperaban 7 columnas, se encontraron 6"),
            ("0 0 0 0 0 0 1 2", "se esperaban 7 columnas, se encontraron 8"),
            ("0 0 0 texto 0 0 1", "valor no numérico"),
            ("NaN 0 0 0 0 0 1", "deben ser finitos"),
            ("0 0 0 0 inf 0 1", "deben ser finitos"),
            ("0 0 0 0 0 0 -inf", "deben ser finitos"),
            ("0 0 0 0 0 0 -1", "la masa no puede ser negativa"),
        ):
            with self.subTest(row=row):
                self.path.write_text(f"0 0 0 0 0 0 1\n\t\n{row}\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, f"Línea 3: .*{message}"):
                    load_initial_conditions(self.path)

    def test_loaded_state_runs_in_sequential_integrator(self):
        self.path.write_text("1 -2 3 2 -1 0.5 0\n", encoding="utf-8")

        positions, velocities = integrate(
            *load_initial_conditions(self.path),
            dt=0.5, steps=1, method="barnes_hut", epsilon=0.1, theta=0.5,
        )

        self.assertEqual(positions, [[2.0, -2.5, 3.25]])
        self.assertEqual(velocities, [[2.0, -1.0, 0.5]])


if __name__ == "__main__":
    unittest.main()
