import unittest

from benchmarks.convergence import (
    DURATION,
    TIME_STEPS,
    summarize_trajectory,
    validate_time_cases,
)


class ConvergenceTests(unittest.TestCase):
    def test_all_experiment_cases_have_equal_duration(self):
        cases = validate_time_cases()
        self.assertEqual(cases, TIME_STEPS)
        self.assertTrue(all(dt * steps == DURATION for dt, steps in cases))
        self.assertEqual(cases[-1], (0.00125, 800))
        self.assertEqual(len(cases), 5)

    def test_rejects_case_that_does_not_span_requested_duration(self):
        with self.assertRaises(ValueError):
            validate_time_cases(((0.1, 9),), duration=1.0)

    def test_summarizes_endpoint_energy_and_maximum_deviation(self):
        summary = summarize_trajectory([
            (2.0, -4.0, -2.0),
            (3.0, -5.1, -2.1),
            (2.5, -4.4, -1.9),
        ])
        self.assertEqual(summary["kinetic_initial"], 2.0)
        self.assertEqual(summary["kinetic_final"], 2.5)
        self.assertEqual(summary["potential_initial"], -4.0)
        self.assertEqual(summary["potential_final"], -4.4)
        self.assertEqual(summary["total_initial"], -2.0)
        self.assertEqual(summary["total_final"], -1.9)
        self.assertAlmostEqual(summary["maximum_relative_energy_deviation"], 0.05)


if __name__ == "__main__":
    unittest.main()
