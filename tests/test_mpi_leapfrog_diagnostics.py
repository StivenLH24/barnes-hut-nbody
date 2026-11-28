"""Pruebas de instrumentación opcional por paso del Leapfrog MPI."""

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mpi4py import MPI

from benchmarks.mpi_leapfrog_diagnostic import (
    _parse_args,
    build_csv_rows,
    run_diagnostic_trial,
    write_csvs,
)
from mpi.diagnostics import MPIDiagnostics
from mpi.leapfrog import integrate
from mpi.morton_cost import MortonCostConfig
from mpi.partition import gather_particles
from mpi.partition import ParticleBlock


class MPALeapfrogDiagnosticsTests(unittest.TestCase):
    def test_cli_partition_mode_defaults_to_count_and_accepts_weighted(self):
        common = ["--raw-output", "raw.csv", "--summary-output", "summary.csv"]
        self.assertEqual(_parse_args(common).partition_mode, "count")
        self.assertEqual(
            _parse_args([*common, "--partition-mode", "weighted"]).partition_mode,
            "weighted",
        )
        args = _parse_args([
            *common, "--partition-mode", "weighted_regularized",
            "--max-aabb-volume-ratio", "1.3",
            "--max-aabb-aspect-ratio", "1.4",
        ])
        self.assertEqual(args.partition_mode, "weighted_regularized")
        self.assertEqual(args.max_aabb_volume_ratio, 1.3)
        self.assertEqual(args.max_aabb_aspect_ratio, 1.4)

    def test_diagnostic_forwards_partition_mode_and_exports_actual_fallback(self):
        comm = MPI.COMM_SELF
        state = (((0.0, 0.0, 0.0),), ((0.0, 0.0, 0.0),), (1.0,))
        block = ParticleBlock(
            (0,), state[0], state[1], state[2], (0,), 1,
            ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), (1,),
        )

        def fake_integrate(*args, **kwargs):
            diagnostics = kwargs["diagnostics"]
            diagnostics.begin_step(0, 0, 1)
            diagnostics.end_step(1)
            diagnostics.begin_step(1, 0, 1)
            diagnostics.set("partition_mode_used", "count")
            diagnostics.set("partition_fallback_reason", "stale_global_bounds")
            diagnostics.set("regularized_candidates_examined", 7)
            diagnostics.set("regularized_candidates_valid", 2)
            diagnostics.set("regularized_candidates_rejected", 5)
            diagnostics.set("regularized_candidates_rejected_geometry", 5)
            diagnostics.set("regularized_candidates_rejected_particle_limits", 0)
            diagnostics.set("regularized_proposed_cuts", (12,))
            diagnostics.set("regularized_selected_cuts", (15,))
            diagnostics.set("regularized_count_candidate_included", True)
            diagnostics.set("regularized_count_candidate_index", 1)
            diagnostics.set("regularized_count_candidate_selected", True)
            diagnostics.set("regularized_count_candidate_won_over_weighted", True)
            diagnostics.set(
                "regularized_count_candidate_decision",
                "selected_over_valid_weighted_candidates",
            )
            diagnostics.set("regularized_candidate_diagnostics", ({
                "candidate_index": 0,
                "cuts": (12,),
                "particles_per_rank": (12, 8),
                "valid": False,
                "rejection_reasons": ("rank_1:volume_ratio_exceeds_limit",),
                "ranks": (),
            },))
            diagnostics.set("aabb_selected_regularized",
                            ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5)))
            diagnostics.end_step(1)
            return block

        with patch("benchmarks.mpi_leapfrog_diagnostic.integrate",
                   side_effect=fake_integrate) as integrate_mock:
            records = run_diagnostic_trial(
                comm, state, 1, dt=0.01, theta=0.5, G=1.0,
                epsilon=0.01, steps=1, partition_mode="weighted",
            )

        self.assertEqual(integrate_mock.call_args.kwargs["partition_mode"], "weighted")
        self.assertEqual(records[0][1]["metrics"]["partition_mode_requested"], "weighted")
        self.assertEqual(records[0][1]["metrics"]["partition_mode_used"], "count")
        self.assertEqual(records[0][1]["metrics"]["partition_fallback_reason"],
                         "stale_global_bounds")

        parameters = {
            "seed": 1729, "theta": 0.5, "epsilon": 0.01, "G": 1.0,
            "dt": 0.01, "steps": 1, "partition_mode": "weighted",
            "repetitions": 1, "warmups": 0,
            "morton_interval_bits": "", "morton_samples_per_interval": "",
        }
        metadata = {
            "python_version": "test", "mpi_version": "test", "os": "test",
            "timestamp_utc": "test", "cpu_architecture": "",
            "processor_identifier": "", "physical_cores": "",
            "logical_cores": "", "total_memory_bytes": "",
        }
        raw, summary = build_csv_rows(
            records, particle_count=1, process_count=1, repetition=1,
            parameters=parameters, metadata=metadata,
        )
        self.assertEqual(raw[1]["partition_mode"], "weighted")
        self.assertEqual(raw[1]["partition_mode_requested"], "weighted")
        self.assertEqual(raw[1]["partition_mode_used"], "count")
        self.assertEqual(raw[1]["partition_fallback_reason"], "stale_global_bounds")
        self.assertEqual(summary[1]["partition_mode_used"], "count")
        self.assertEqual(raw[1]["regularized_candidates_examined"], 7)
        self.assertEqual(raw[1]["regularized_candidates_valid"], 2)
        self.assertEqual(raw[1]["regularized_candidates_rejected"], 5)
        self.assertEqual(raw[1]["regularized_candidates_rejected_geometry"], 5)
        self.assertTrue(raw[1]["regularized_count_candidate_included"])
        self.assertEqual(raw[1]["regularized_count_candidate_index"], 1)
        self.assertTrue(raw[1]["regularized_count_candidate_selected"])
        self.assertTrue(raw[1]["regularized_count_candidate_won_over_weighted"])
        self.assertEqual(
            raw[1]["regularized_count_candidate_decision"],
            "selected_over_valid_weighted_candidates",
        )
        self.assertEqual(json.loads(raw[1]["regularized_proposed_cuts"]), [12])
        self.assertEqual(json.loads(raw[1]["regularized_selected_cuts"]), [15])
        self.assertEqual(
            json.loads(raw[1]["regularized_candidate_diagnostics"])[0]["rejection_reasons"],
            ["rank_1:volume_ratio_exceeds_limit"],
        )
        self.assertEqual(summary[1]["regularized_candidates_examined"], 7)
        self.assertEqual(summary[1]["regularized_candidates_valid"], 2)
        self.assertEqual(summary[1]["regularized_candidates_rejected"], 5)
        self.assertEqual(summary[1]["regularized_candidates_rejected_geometry"], 5)
        self.assertTrue(summary[1]["regularized_count_candidate_included"])
        self.assertEqual(summary[1]["regularized_count_candidate_index"], 1)
        self.assertTrue(summary[1]["regularized_count_candidate_selected"])
        self.assertTrue(summary[1]["regularized_count_candidate_won_over_weighted"])
        self.assertEqual(
            summary[1]["regularized_count_candidate_decision"],
            "selected_over_valid_weighted_candidates",
        )
        self.assertEqual(json.loads(summary[1]["regularized_selected_cuts"]), [15])
        self.assertEqual(
            json.loads(summary[1]["regularized_candidate_diagnostics"])[0]["cuts"],
            [12],
        )

    def test_regularized_mode_is_forwarded_and_fallback_is_exported(self):
        comm = MPI.COMM_SELF
        state = (((0.0, 0.0, 0.0),), ((0.0, 0.0, 0.0),), (1.0,))
        block = ParticleBlock(
            (0,), state[0], state[1], state[2], (0,), 1,
            ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), (1,),
        )

        def fake_integrate(*args, **kwargs):
            diagnostics = kwargs["diagnostics"]
            diagnostics.begin_step(0, 0, 1)
            diagnostics.end_step(1)
            diagnostics.begin_step(1, 0, 1)
            diagnostics.set("partition_mode_used", "count")
            diagnostics.set("partition_fallback_reason", "stale_global_bounds")
            diagnostics.end_step(1)
            return block

        with patch("benchmarks.mpi_leapfrog_diagnostic.integrate",
                   side_effect=fake_integrate) as integrate_mock:
            records = run_diagnostic_trial(
                comm, state, 1, dt=0.01, steps=1, theta=0.5, G=1.0,
                epsilon=0.01, partition_mode="weighted_regularized",
            )
        self.assertEqual(integrate_mock.call_args.kwargs["partition_mode"],
                         "weighted_regularized")
        self.assertEqual(records[0][1]["metrics"]["partition_mode_requested"],
                         "weighted_regularized")
        self.assertEqual(records[0][1]["metrics"]["partition_mode_used"], "count")
        self.assertEqual(records[0][1]["metrics"]["partition_fallback_reason"],
                         "stale_global_bounds")

    @staticmethod
    def _state(count):
        positions = tuple(
            (0.0, 0.0, 0.0) if index < 2 else (
                -0.9 + 0.21 * index,
                0.4 * math.sin(index * 0.7),
                0.3 * math.cos(index * 0.4),
            )
            for index in range(count)
        )
        velocities = tuple(
            (0.01 * (index % 3 - 1), -0.008 * (index % 2), 0.006 * (index % 4 - 1))
            for index in range(count)
        )
        masses = tuple(0.0 if index % 5 == 0 else 0.4 + 0.1 * index
                       for index in range(count))
        return positions, velocities, masses

    @classmethod
    def _run(cls, comm, count, theta, diagnostics):
        root = 0
        state = cls._state(count) if comm.Get_rank() == root else None
        local = integrate(
            comm,
            *(state if state is not None else (None, None, None)),
            dt=0.0003, steps=2, theta=theta, G=0.8, epsilon=0.04,
            root=root, diagnostics=diagnostics,
        )
        global_state = gather_particles(comm, local, root=root)
        return global_state

    def test_diagnostics_preserve_state_and_produce_unique_raw_and_summary_rows(self):
        comm = MPI.COMM_WORLD
        count = 2 * comm.Get_size() + 1  # No divisible por P para P>1.
        for theta in (0.0, 0.25):
            with self.subTest(theta=theta):
                plain_state = self._run(comm, count, theta, diagnostics=None)
                diagnostics = MPIDiagnostics()
                measured_state = self._run(comm, count, theta, diagnostics=diagnostics)
                gathered_records = comm.gather(tuple(diagnostics.step_records), root=0)
                if comm.Get_rank() != 0:
                    continue

                self.assertEqual(measured_state, plain_state)
                self.assertEqual(len(measured_state[0]), count)
                self.assertEqual(len(gathered_records), comm.Get_size())
                metadata = {
                    "python_version": "test",
                    "mpi_version": "test",
                    "os": "test",
                    "timestamp_utc": "test",
                    "cpu_architecture": "",
                    "processor_identifier": "",
                    "physical_cores": "",
                    "logical_cores": "",
                    "total_memory_bytes": "",
                }
                parameters = {
                    "seed": 1729, "theta": theta, "epsilon": 0.04,
                    "G": 0.8, "dt": 0.0003, "steps": 2,
                    "repetitions": 1, "warmups": 0,
                }
                raw, summary = build_csv_rows(
                    gathered_records, particle_count=count,
                    process_count=comm.Get_size(), repetition=1,
                    parameters=parameters, metadata=metadata,
                )
                expected_steps = 3  # Aceleración inicial y pasos 1 y 2.
                self.assertEqual(len(raw), comm.Get_size() * expected_steps)
                self.assertEqual(len(summary), expected_steps)
                pairs = [(row["rank"], row["step"]) for row in raw]
                self.assertEqual(len(pairs), len(set(pairs)))
                self.assertEqual(
                    set(pairs),
                    {(rank, step) for rank in range(comm.Get_size())
                     for step in range(expected_steps)},
                )
                for row in summary:
                    self.assertEqual(row["particles_after_total"], count)
                    self.assertEqual(
                        row["migration_first_exchange_particles_sent_total"],
                        row["migration_first_exchange_particles_received_total"],
                    )
                    self.assertEqual(
                        row["migration_second_exchange_particles_sent_total"],
                        row["migration_second_exchange_particles_received_total"],
                    )
                    self.assertEqual(row["let_records_sent_total"],
                                     row["let_records_received_total"])
                    pair_summary = json.loads(row["let_pair_metrics"] or "[]")
                    sent_pairs = [item for item in pair_summary if item["role"] == "send"]
                    received_pairs = [item for item in pair_summary if item["role"] == "receive"]
                    self.assertEqual(
                        len(sent_pairs),
                        comm.Get_size() * max(0, comm.Get_size() - 1),
                    )
                    self.assertEqual(sum(item["bytes_sent"] for item in sent_pairs),
                                     row["bytes_sent_total"])
                    self.assertEqual(sum(item["bytes_received"] for item in received_pairs),
                                     row["bytes_received_total"])
                    self.assertEqual(sum(item["aggregate_records"] for item in sent_pairs),
                                     row["aggregate_records_sent_total"])
                    self.assertEqual(sum(item["particle_records"] for item in sent_pairs),
                                     row["particle_records_sent_total"])
                for item in gathered_records:
                    self.assertEqual([record["step"] for record in item], [0, 1, 2])
                    for record in item:
                        self.assertGreaterEqual(record["step_total_seconds"], 0.0)
                        self.assertEqual(record["rank"], item[0]["rank"])
                        metrics = record["metrics"]
                        self.assertEqual(metrics["particles_local"], record["particles_after"])
                        self.assertIn("dimensions", metrics["receiver_aabb"])
                        self.assertIn("aspect_ratio", metrics["receiver_aabb"])
                        self.assertGreaterEqual(metrics["remote_evaluation_seconds"], 0.0)
                        self.assertGreaterEqual(metrics["coordination_seconds"], 0.0)
                        pair_metrics = metrics.get("let_pair_metrics", ())
                        self.assertEqual(
                            sum(entry["role"] == "send" for entry in pair_metrics),
                            max(0, comm.Get_size() - 1),
                        )
                        self.assertEqual(
                            sum(entry["role"] == "receive" for entry in pair_metrics),
                            max(0, comm.Get_size() - 1),
                        )
                with tempfile.TemporaryDirectory() as directory:
                    raw_path = Path(directory) / "raw.csv"
                    summary_path = Path(directory) / "summary.csv"
                    write_csvs(raw_path, summary_path, raw, summary, comm.Get_size())
                    with raw_path.open(newline="", encoding="utf-8") as stream:
                        self.assertEqual(len(list(csv.DictReader(stream))), len(raw))
                    with summary_path.open(newline="", encoding="utf-8") as stream:
                        saved_summary = list(csv.DictReader(stream))
                        self.assertEqual(len(saved_summary), len(summary))
                        self.assertTrue(saved_summary[0]["receiver_aabb"])
                    with self.assertRaises(FileExistsError):
                        write_csvs(raw_path, summary_path, raw, summary, comm.Get_size())

    def test_morton_interval_metrics_are_exported_as_compact_csv_json(self):
        comm = MPI.COMM_WORLD
        count = 3 * comm.Get_size() + 2
        diagnostics = MPIDiagnostics(
            morton_cost_config=MortonCostConfig(
                interval_bits=2, samples_per_interval=1
            )
        )
        state = self._run(comm, count, theta=0.2, diagnostics=diagnostics)
        gathered_records = comm.gather(tuple(diagnostics.step_records), root=0)
        if comm.Get_rank() != 0:
            return

        metadata = {
            "python_version": "test", "mpi_version": "test", "os": "test",
            "timestamp_utc": "test", "cpu_architecture": "",
            "processor_identifier": "", "physical_cores": "",
            "logical_cores": "", "total_memory_bytes": "",
        }
        parameters = {
            "seed": 1729, "theta": 0.2, "epsilon": 0.04,
            "G": 0.8, "dt": 0.0003, "steps": 2,
            "repetitions": 1, "warmups": 0,
            "morton_interval_bits": 2, "morton_samples_per_interval": 1,
        }
        raw, summary = build_csv_rows(
            gathered_records, particle_count=count,
            process_count=comm.Get_size(), repetition=1,
            parameters=parameters, metadata=metadata,
        )
        acceleration_rows = [row for row in raw if row["step"] > 0 or row["step"] == 0]
        self.assertEqual(len(acceleration_rows), comm.Get_size() * 3)
        for row in acceleration_rows:
            intervals = json.loads(row["morton_interval_costs"])
            self.assertEqual(len(intervals), 4)
            for item in intervals:
                self.assertIn("local_particles", item)
                self.assertIn("local_sampled_targets", item)
                self.assertIn("local_remote_evaluations_observed", item)
                self.assertIn("local_estimated_remote_evaluations", item)
        for row in summary:
            intervals = json.loads(row["morton_interval_costs"])
            self.assertEqual(sum(item["global_particles"] for item in intervals), count)
            self.assertEqual(len(state[0]), count)


if __name__ == "__main__":
    unittest.main()
