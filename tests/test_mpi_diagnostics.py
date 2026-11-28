"""Pruebas pequeñas de instrumentación MPI por fases."""

import unittest

from mpi4py import MPI

from benchmarks.mpi_diagnostic import run_diagnostic_trial
from benchmarks.runner import generate_particles


class MPIDiagnosticsTests(unittest.TestCase):
    def test_trial_reports_local_and_remote_counts_without_losing_ids(self):
        comm = MPI.COMM_WORLD
        count = max(12, comm.Get_size() + 1)
        state = generate_particles(count, 1729) if comm.Get_rank() == 0 else None
        local = run_diagnostic_trial(
            comm, state, count, theta=0.5, gravitational_constant=1.0,
            epsilon=0.01, root=0,
        )
        gathered = comm.gather(local, root=0)
        if comm.Get_rank() == 0:
            self.assertEqual(
                sum(item["metrics"]["local_particle_count"] for item in gathered),
                count,
            )
            self.assertEqual(
                sum(item["metrics"].get("let_records_sent", 0) for item in gathered),
                sum(item["metrics"].get("let_records_received", 0) for item in gathered),
            )
            for item in gathered:
                self.assertGreater(item["rank_seconds"], 0.0)
                self.assertGreaterEqual(
                    item["phase_seconds"]["partition_distribution"], 0.0
                )
                self.assertIn("local_tree_traversal", item["phase_seconds"])
                self.assertIn("remote_tree_traversal", item["phase_seconds"])
                self.assertIn("remote_octree_nodes_built", item["metrics"])
                self.assertIn("remote_nodes_visited", item["metrics"])
                if comm.Get_size() == 1:
                    for name in (
                        "let_records_received", "aggregate_records_received",
                        "particle_records_received", "bytes_received",
                        "remote_record_target_product",
                    ):
                        self.assertEqual(item["metrics"].get(name, 0), 0)
                else:
                    self.assertEqual(
                        item["metrics"]["remote_record_target_product"],
                        item["metrics"]["local_particle_count"]
                        * item["metrics"]["let_records_received"],
                    )


if __name__ == "__main__":
    unittest.main()
