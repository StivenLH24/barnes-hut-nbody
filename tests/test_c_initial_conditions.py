import subprocess
import tempfile
import unittest
from pathlib import Path

from python.sequential.initial_conditions import load_initial_conditions


ROOT = Path(__file__).resolve().parents[1]
INPUT_TEST_BINARY = ROOT / "build" / "test_initial_conditions"


class CInitialConditionsParityTests(unittest.TestCase):
    def test_c_and_python_load_the_same_seven_column_file(self):
        self.assertTrue(
            INPUT_TEST_BINARY.is_file(),
            "Build the input test with make -C c ../build/test_initial_conditions first.",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "particles.txt"
            path.write_text(
                "\n-2\t3 4 5e-1 -6 7E+1 0\n \t\n"
                "3.25 -4.5 1.0 0.1 0 -2e1 2.75\n"
                "1_000 1e-310 1e-400 -0.125 1.5 0 7",
                encoding="ascii",
            )
            positions, velocities, masses = load_initial_conditions(path)
            result = subprocess.run(
                [str(INPUT_TEST_BINARY), str(path)],
                check=True,
                capture_output=True,
                text=True,
            )

        self.assertEqual(
            [list(map(float, row.split())) for row in result.stdout.splitlines()],
            [position + velocity + [mass]
             for position, velocity, mass in zip(positions, velocities, masses)],
        )


if __name__ == "__main__":
    unittest.main()
