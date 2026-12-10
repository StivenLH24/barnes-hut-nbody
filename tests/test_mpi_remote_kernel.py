"""Exact A/B checks for the experimental MPI remote force kernel."""

import csv
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

from mpi4py import MPI

from benchmarks import mpi_diagnostic, mpi_leapfrog_diagnostic, mpi_runner
from mpi import accelerations
from mpi.diagnostics import MPIDiagnostics
from mpi.leapfrog import integrate
from mpi.octree import LocalOctree
from mpi.partition import distribute_particles
from mpi.remote_octree import RemoteOctree, _source_components_precomputed
from python.sequential.barnes_hut import _source_components
from python.sequential.distributions import (
    MINIMUM_PARTICLES,
    generate_distribution,
    write_distribution,
)


def _bits(vectors):
    return [struct.pack("!3d", *vector) for vector in vectors]


class MPIRemoteKernelTests(unittest.TestCase):
    def test_source_components_match_including_signed_zero(self):
        largest = sys.float_info.max
        smallest = math.ulp(0.0)
        cases = (
            ((-1.0, 2.0, 3.0), (4.0, -0.5, 3.0), 0.7, 1.3, 0.01),
            ((0.0, 0.0, 0.0), (-0.0, 1.0, -2.0), 0.0, largest, smallest),
            ((-0.0, 0.0, 0.0), (0.0, -0.0, 0.0), largest, largest, smallest),
            ((0.0, 0.0, 0.0), (-largest, largest, 0.0), smallest, smallest, smallest),
            ((0.0, 0.0, 0.0), (-1e150, 1e150, 0.0), 1e-22, 1.0, 0.01),
            ((0.0, 0.0, 0.0), (1e150, -1e150, 0.0), largest, largest, largest),
        )
        for target, source, mass, G, epsilon in cases:
            with self.subTest(source=source, mass=mass, G=G, epsilon=epsilon):
                prefactor = math.log(G) + math.log(mass) if mass else None
                expected = _source_components(target, source, mass, G, epsilon)
                actual = _source_components_precomputed(target, source, mass, prefactor, epsilon)
                self.assertEqual(_bits([actual]), _bits([expected]))

    def test_unrepresentable_results_raise_the_same_errors(self):
        largest = sys.float_info.max
        for target, source, mass in (
            ((-largest, 0.0, 0.0), (largest, 0.0, 0.0), 0.0),
            ((0.0, 0.0, 0.0), (1e-200, 0.0, 0.0), largest),
            ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), largest),
        ):
            with self.subTest(target=target, source=source, mass=mass):
                G = largest
                epsilon = math.ulp(0.0)
                prefactor = math.log(G) + math.log(mass) if mass else None
                with self.assertRaises(ValueError) as baseline:
                    _source_components(target, source, mass, G, epsilon)
                with self.assertRaises(ValueError) as experimental:
                    _source_components_precomputed(target, source, mass, prefactor, epsilon)
                self.assertEqual(str(experimental.exception), str(baseline.exception))

    def test_distributed_accelerations_and_two_steps_match(self):
        comm = MPI.COMM_WORLD
        for distribution in MINIMUM_PARTICLES:
            state = (generate_distribution(distribution, 12, 1729)
                     if comm.rank == 0 else (None, None, None))
            block = distribute_particles(comm, *state)
            tree = LocalOctree(block)
            for theta in (0.0, 0.5):
                with self.subTest(distribution=distribution, theta=theta):
                    def run(**selector):
                        diagnostics = MPIDiagnostics()
                        plans, records = [], []
                        exchange = accelerations.exchange_let_records
                        prepare = RemoteOctree.prepare_interactions

                        def capture_records(*args, **kwargs):
                            received = exchange(*args, **kwargs)
                            records.extend(received)
                            return received

                        def capture_plan(octree, *args, **kwargs):
                            plan = prepare(octree, *args, **kwargs)
                            plans.append(plan)
                            return plan

                        with patch.object(accelerations, "exchange_let_records", capture_records), \
                                patch.object(RemoteOctree, "prepare_interactions", capture_plan):
                            result = accelerations.compute_local_accelerations(
                                comm, tree, theta, G=1.3, epsilon=0.01,
                                diagnostics=diagnostics, **selector,
                            )
                        metrics = {key: value for key, value in diagnostics.metrics.items()
                                   if key.startswith(("let_", "remote_")) and "seconds" not in key}
                        if "let_pair_metrics" in metrics:
                            metrics["let_pair_metrics"] = tuple(
                                {key: value for key, value in entry.items() if "seconds" not in key}
                                for entry in metrics["let_pair_metrics"]
                            )
                        final = integrate(comm, *state, dt=0.00125, steps=2, theta=theta,
                                          G=1.3, epsilon=0.01, **selector)
                        return result, records, plans, metrics, final

                    with patch.object(accelerations, "prepare_log_prefactors",
                                      wraps=accelerations.prepare_log_prefactors) as prepare:
                        default = run()
                    self.assertGreater(prepare.call_count, 0)
                    baseline = run(remote_kernel="baseline")
                    experimental = run(remote_kernel="precomputed")
                    self.assertEqual(default, experimental)
                    self.assertEqual(baseline, experimental)
                    for result in (default, baseline):
                        self.assertEqual(_bits(result[0].accelerations),
                                         _bits(experimental[0].accelerations))
                        self.assertEqual(_bits(result[-1].positions),
                                         _bits(experimental[-1].positions))
                        self.assertEqual(_bits(result[-1].velocities),
                                         _bits(experimental[-1].velocities))
                    if comm.size == 2:
                        self.assertGreater(experimental[3]["remote_force_evaluations"], 0)

    def test_other_remote_methods_keep_baseline_and_reject_precomputed(self):
        comm = MPI.COMM_WORLD
        state = (generate_distribution("asymmetric", 4, 1729)
                 if comm.rank == 0 else (None, None, None))
        tree = LocalOctree(distribute_particles(comm, *state))
        for method in ("flat", "tree_reference"):
            with self.subTest(method=method):
                with patch.object(accelerations, "prepare_log_prefactors") as prepare:
                    default = accelerations.compute_local_accelerations(
                        comm, tree, 0.5, remote_method=method,
                    )
                prepare.assert_not_called()
                baseline = accelerations.compute_local_accelerations(
                    comm, tree, 0.5, remote_method=method, remote_kernel="baseline",
                )
                self.assertEqual(default, baseline)
                with self.assertRaisesRegex(ValueError, "requiere remote_method='tree'"):
                    accelerations.compute_local_accelerations(
                        comm, tree, 0.5, remote_method=method, remote_kernel="precomputed",
                    )

    def test_cli_records_selected_kernel_in_both_csvs(self):
        comm = MPI.COMM_WORLD
        if comm.rank == 0:
            temporary = tempfile.TemporaryDirectory()
            self.addCleanup(temporary.cleanup)
            write_distribution(Path(temporary.name) / "input.txt", "asymmetric", 4, 1729)
        directory = Path(comm.bcast(temporary.name if comm.rank == 0 else None))
        for module, options, method in (
            (mpi_runner, ["--sizes", "4", "--steps", "2"], "tree"),
            (mpi_diagnostic, ["--particles", "4"], "tree"),
            (mpi_diagnostic, ["--particles", "4", "--remote-method", "flat"], "flat"),
            (mpi_leapfrog_diagnostic, ["--particles", "4", "--steps", "2"], "tree"),
        ):
            selectors = (None, "baseline", "precomputed") if method == "tree" else (None, "baseline")
            for selector in selectors:
                with self.subTest(module=module.__name__, method=method, selector=selector):
                    kernel = selector or ("precomputed" if method == "tree" else "baseline")
                    stem = f"{module.__name__}-{method}-{selector}"
                    raw = directory / f"{stem}.raw.csv"
                    summary = directory / f"{stem}.summary.csv"
                    selection = [] if selector is None else ["--remote-kernel", selector]
                    module.main([*options, *selection, "--input", str(directory / "input.txt"),
                                 "--warmups", "0", "--repetitions", "1",
                                 "--raw-output", str(raw), "--summary-output", str(summary)])
                    if comm.rank == 0:
                        for path in (raw, summary):
                            with path.open(newline="") as stream:
                                reader = csv.DictReader(stream)
                                self.assertEqual(reader.fieldnames[-1], "remote_kernel")
                                rows = list(reader)
                                self.assertEqual({row["remote_kernel"] for row in rows}, {kernel})
                                self.assertEqual({row["input_source"] for row in rows}, {"file"})
