"""Pruebas MPI del integrador temporal distribuido KDK."""

import math
import unittest

from mpi4py import MPI

from benchmarks.validation import calculate_energy
from mpi.leapfrog import (
    _check_weighted_geometry,
    _candidate_aabb_summaries,
    _morton_repartition,
    _regularized_cut_neighborhood,
    _regularized_aabb_shape,
    _weighted_geometry_diagnostics,
    integrate,
)
from mpi.morton_cost import MortonCostConfig, interval_index
from mpi.partition import distribute_particles
from python.sequential.leapfrog import integrate as sequential_integrate


class MPALeapfrogTests(unittest.TestCase):
    @staticmethod
    def _state(count):
        positions = []
        velocities = []
        masses = []
        for index in range(count):
            if index < 2:
                positions.append((0.0, 0.0, 0.0))
            else:
                positions.append((
                    -1.1 + 0.37 * index,
                    0.6 * math.sin(0.7 * index),
                    0.4 * math.cos(0.43 * index),
                ))
            velocities.append((0.025 * (index % 3 - 1),
                               0.018 * (index % 2),
                               -0.012 * (index % 4 - 1)))
            masses.append(0.0 if index == 1 or index % 5 == 0 else 0.5 + 0.13 * index)
        return tuple(positions), tuple(velocities), tuple(masses)

    def _run(self, comm, count, *, steps, dt=0.002, theta=0.0, epsilon=0.035,
             root=0):
        if comm.Get_rank() == root:
            positions, velocities, masses = self._state(count)
        else:
            positions = velocities = masses = None
        local = integrate(
            comm,
            positions, velocities, masses,
            dt=dt, steps=steps, theta=theta, epsilon=epsilon, G=0.8, root=root,
        )
        gathered = comm.gather(
            (local.indices, local.positions, local.velocities, local.masses), root=root
        )
        if comm.Get_rank() != root:
            return None
        final_positions = [None] * count
        final_velocities = [None] * count
        final_masses = [None] * count
        seen = []
        for ids, local_positions, local_velocities, local_masses in gathered:
            for global_id, position, velocity, mass in zip(
                ids, local_positions, local_velocities, local_masses
            ):
                seen.append(global_id)
                final_positions[global_id] = position
                final_velocities[global_id] = velocity
                final_masses[global_id] = mass
        self.assertEqual(sorted(seen), list(range(count)))
        self.assertEqual(len(seen), len(set(seen)))
        self.assertTrue(all(value is not None for value in final_positions))
        self.assertTrue(all(value is not None for value in final_velocities))
        self.assertEqual(tuple(final_masses), masses)
        return tuple(final_positions), tuple(final_velocities), tuple(final_masses)

    def _assert_state_close(self, actual, expected, places=11):
        for actual_state, expected_state in zip(actual[:2], expected[:2]):
            self.assertEqual(len(actual_state), len(expected_state))
            for actual_vector, expected_vector in zip(actual_state, expected_state):
                for value, reference in zip(actual_vector, expected_vector):
                    self.assertAlmostEqual(value, reference, places=places)

    def _assert_state_relative_error(self, actual, expected, maximum_error=0.03):
        errors = self._state_relative_errors(actual, expected)
        for error in errors:
            self.assertLessEqual(error, maximum_error)

    @staticmethod
    def _state_relative_errors(actual, expected):
        errors = []
        for actual_state, expected_state in zip(actual[:2], expected[:2]):
            numerator = math.sqrt(math.fsum(
                (actual_state[index][axis] - expected_state[index][axis]) ** 2
                for index in range(len(expected_state)) for axis in range(3)
            ))
            denominator = math.sqrt(math.fsum(
                expected_state[index][axis] ** 2
                for index in range(len(expected_state)) for axis in range(3)
            ))
            error = numerator / denominator if denominator else numerator
            errors.append(error)
        return tuple(errors)

    def test_zero_steps_preserve_global_ids_and_initial_state(self):
        comm = MPI.COMM_WORLD
        count = max(1, comm.Get_size() - 1)
        actual = self._run(comm, count, steps=0)
        if comm.Get_rank() == 0:
            positions, velocities, masses = self._state(count)
            self.assertEqual(actual, (positions, velocities, masses))

    def test_one_and_multiple_steps_match_sequential_theta_zero(self):
        comm = MPI.COMM_WORLD
        count = 2 * comm.Get_size() + 3
        initial = self._state(count)
        for steps, dt, epsilon in ((1, 0.002, 0.035), (4, 0.001, 0.08)):
            with self.subTest(steps=steps, dt=dt, epsilon=epsilon):
                actual = self._run(comm, count, steps=steps, dt=dt, epsilon=epsilon)
                if comm.Get_rank() == 0:
                    expected_positions, expected_velocities = sequential_integrate(
                        *initial, dt, steps, "barnes_hut", theta=0.0,
                        epsilon=epsilon, G=0.8,
                    )
                    self._assert_state_close(
                        actual,
                        (tuple(map(tuple, expected_positions)),
                         tuple(map(tuple, expected_velocities)), initial[2]),
                        places=11,
                    )

    def test_empty_partitions_and_zero_mass_particles_are_supported(self):
        comm = MPI.COMM_WORLD
        count = max(0, comm.Get_size() - 1)
        actual = self._run(comm, count, steps=2, dt=0.0005)
        if comm.Get_rank() == 0 and count:
            expected = sequential_integrate(
                *self._state(count), 0.0005, 2, "barnes_hut",
                theta=0.0, epsilon=0.035, G=0.8,
            )
            self._assert_state_close(
                actual, (tuple(map(tuple, expected[0])), tuple(map(tuple, expected[1])),
                         self._state(count)[2]), places=11,
            )

    def test_positive_theta_matches_sequential_with_documented_tolerance(self):
        comm = MPI.COMM_WORLD
        count = 2 * comm.Get_size() + 3
        initial = self._state(count) if comm.Get_rank() == 0 else None
        theta, epsilon, dt, steps = 0.2, 0.05, 0.0005, 2
        actual = self._run(comm, count, steps=steps, dt=dt,
                           theta=theta, epsilon=epsilon)
        if comm.Get_rank() == 0:
            expected = sequential_integrate(
                *initial, dt, steps, "barnes_hut", theta=theta,
                epsilon=epsilon, G=0.8,
            )
            self._assert_state_relative_error(
                actual, (tuple(map(tuple, expected[0])), tuple(map(tuple, expected[1])), initial[2]),
                maximum_error=0.03,
            )

    def test_nonzero_root_preserves_ids_and_matches_sequential(self):
        comm = MPI.COMM_WORLD
        root = comm.Get_size() - 1 if comm.Get_size() > 1 else 0
        count = 3 * comm.Get_size() + 2
        initial = self._state(count) if comm.Get_rank() == root else None
        actual = self._run(comm, count, steps=3, dt=0.0005, theta=0.0,
                           epsilon=0.045, root=root)
        if comm.Get_rank() == root:
            expected_positions, expected_velocities = sequential_integrate(
                *initial, 0.0005, 3, "barnes_hut", theta=0.0,
                epsilon=0.045, G=0.8,
            )
            self._assert_state_close(
                actual,
                (tuple(map(tuple, expected_positions)),
                 tuple(map(tuple, expected_velocities)), initial[2]),
                places=11,
            )

    def test_positive_theta_long_run_matches_sequential(self):
        comm = MPI.COMM_WORLD
        count = 36
        initial = self._state(count) if comm.Get_rank() == 0 else None
        theta, epsilon, dt, steps = 0.2, 0.06, 0.0002, 12
        actual = self._run(comm, count, steps=steps, dt=dt, theta=theta,
                           epsilon=epsilon)
        if comm.Get_rank() == 0:
            expected_positions, expected_velocities = sequential_integrate(
                *initial, dt, steps, "barnes_hut", theta=theta,
                epsilon=epsilon, G=0.8,
            )
            expected = (tuple(map(tuple, expected_positions)),
                        tuple(map(tuple, expected_velocities)), initial[2])
            errors = self._state_relative_errors(actual, expected)
            print(f"theta-long nprocs={comm.Get_size()} N={count} steps={steps} "
                  f"relative_L2_position={errors[0]:.8e} "
                  f"relative_L2_velocity={errors[1]:.8e}")
            self.assertEqual(actual[2], initial[2])
            # With fixed N=36, runs across 1/2/4/8 ranks measured <=1.02e-9
            # for positions and <=1.46e-4 for velocities. These bounds retain
            # about 9.8x and 3.4x margin for this deterministic case.
            self.assertLessEqual(errors[0], 1.0e-8)
            self.assertLessEqual(errors[1], 5.0e-4)

    def test_positive_theta_energy_drift_matches_sequential(self):
        comm = MPI.COMM_WORLD
        count = 36
        initial = self._state(count) if comm.Get_rank() == 0 else None
        theta, epsilon, dt, steps = 0.2, 0.06, 0.0002, 12
        actual = self._run(comm, count, steps=steps, dt=dt, theta=theta,
                           epsilon=epsilon)
        if comm.Get_rank() == 0:
            expected = sequential_integrate(
                *initial, dt, steps, "barnes_hut", theta=theta,
                epsilon=epsilon, G=0.8,
            )
            initial_energy = calculate_energy(
                *initial, G=0.8, epsilon=epsilon
            )[2]
            mpi_energy = calculate_energy(
                actual[0], actual[1], actual[2], G=0.8, epsilon=epsilon
            )[2]
            sequential_energy = calculate_energy(
                expected[0], expected[1], initial[2], G=0.8, epsilon=epsilon
            )[2]
            scale = max(abs(initial_energy), 1e-12)
            mpi_drift = abs(mpi_energy - initial_energy) / scale
            sequential_drift = abs(sequential_energy - initial_energy) / scale
            drift_difference = abs(mpi_energy - sequential_energy) / scale
            print(f"theta-energy nprocs={comm.Get_size()} N={count} steps={steps} "
                  f"mpi_relative_drift={mpi_drift:.8e} "
                  f"sequential_relative_drift={sequential_drift:.8e} "
                  f"relative_energy_difference={drift_difference:.8e}")
            self.assertEqual(actual[2], initial[2])
            # For fixed N=36, the largest MPI drift was 1.93e-9 and the
            # largest MPI/sequential energy difference was 1.75e-9
            # (normalized by |E0|). The 1e-8 limit is over 5x that measured
            # envelope and is independent of the theta=0 test's threshold.
            self.assertLessEqual(mpi_drift, 1.0e-8)
            self.assertLessEqual(sequential_drift, 1.0e-8)
            self.assertLessEqual(drift_difference, 1.0e-8)

    def test_energy_drift_is_bounded_and_matches_sequential(self):
        comm = MPI.COMM_WORLD
        count = max(4, 2 * comm.Get_size() + 1)
        initial = self._state(count)
        epsilon, dt = 0.06, 0.0002
        if comm.Get_rank() == 0:
            energy_initial = calculate_energy(*initial, G=0.8, epsilon=epsilon)[2]
            scale = max(abs(energy_initial), 1e-12)
        for steps in range(1, 6):
            actual = self._run(comm, count, steps=steps, dt=dt,
                               theta=0.0, epsilon=epsilon)
            if comm.Get_rank() == 0:
                expected = sequential_integrate(
                    *initial, dt, steps, "barnes_hut", theta=0.0,
                    epsilon=epsilon, G=0.8,
                )
                energy_actual = calculate_energy(
                    actual[0], actual[1], actual[2], G=0.8, epsilon=epsilon
                )[2]
                energy_expected = calculate_energy(
                    expected[0], expected[1], initial[2], G=0.8, epsilon=epsilon
                )[2]
                relative_drift = abs(energy_actual - energy_initial) / scale
                relative_reference_difference = abs(energy_actual - energy_expected) / scale
                self.assertLess(relative_drift, 1e-3)
                self.assertLess(relative_reference_difference, 1e-11)

    def test_returned_blocks_are_locally_morton_sorted_and_balanced(self):
        comm = MPI.COMM_WORLD
        count = 3 * comm.Get_size() + 1
        positions, velocities, masses = self._state(count)
        local = integrate(
            comm,
            positions if comm.Get_rank() == 0 else None,
            velocities if comm.Get_rank() == 0 else None,
            masses if comm.Get_rank() == 0 else None,
            dt=0.0002, steps=2, theta=0.0,
        )
        self.assertEqual(len(local.indices), local.counts[comm.Get_rank()])
        self.assertEqual(len(local.keys), len(local.indices))
        self.assertEqual(tuple(sorted(local.keys)), local.keys)
        all_counts = comm.allgather(len(local.indices))
        self.assertEqual(tuple(all_counts), local.counts)

    def test_invalid_parameters_fail_before_particle_distribution(self):
        with self.assertRaises(ValueError):
            integrate(MPI.COMM_WORLD, dt=0.0, steps=1, theta=0.0)

    def test_invalid_root_state_error_is_propagated_to_every_rank(self):
        comm = MPI.COMM_WORLD
        if comm.Get_rank() == 0:
            positions, velocities, masses = ((0.0, 0.0, 0.0),), (), (1.0,)
        else:
            positions = velocities = masses = None
        with self.assertRaises(ValueError):
            integrate(comm, positions, velocities, masses, dt=0.01,
                      steps=1, theta=0.0)

    def test_weighted_morton_migration_balances_uniform_and_concentrated_costs(self):
        comm = MPI.COMM_WORLD
        count = 257
        config = MortonCostConfig(
            interval_bits=3, samples_per_interval=1,
            max_relative_bounds_change=2.0,
            max_interval_distribution_drift=1.0,
        )
        if comm.Get_rank() == 0:
            positions, velocities, masses = self._state(count)
            initial = distribute_particles(comm, positions, velocities, masses)
        else:
            positions = velocities = masses = None
            initial = distribute_particles(comm)

        local_histogram = [0] * config.interval_count
        local_keys = tuple(initial.keys)
        for key in local_keys:
            local_histogram[interval_index(key, config.interval_bits)] += 1
        histogram_parts = comm.allgather(tuple(local_histogram))
        histogram = tuple(
            sum(part[index] for part in histogram_parts)
            for index in range(config.interval_count)
        )
        hot_interval = max(range(config.interval_count), key=lambda index: histogram[index])

        def make_costs(hot=False):
            entries = []
            for interval, particles in enumerate(histogram):
                rate = 100 if hot and interval == hot_interval else 1
                samples = min(config.samples_per_interval, particles)
                observed = samples * rate
                entries.append({
                    "interval": interval,
                    "global_particles": particles,
                    "global_sampled_targets": samples,
                    "global_remote_evaluations_observed": observed,
                    "global_estimated_remote_evaluations": particles * rate,
                    "geometry_bounds": initial.bounds,
                    "interval_bits": config.interval_bits,
                    "samples_per_interval": config.samples_per_interval,
                })
            return tuple(entries)

        local_records = tuple(
            (global_id, *position, *velocity, mass)
            for global_id, position, velocity, mass in zip(
                initial.indices, initial.positions, initial.velocities, initial.masses
            )
        )

        def repartition(mode, costs=()):
            return _morton_repartition(
                comm, local_records, count, partition_mode=mode,
                morton_cost_config=config if mode in ("weighted", "weighted_regularized") else None,
                interval_costs=costs, min_particles_per_rank=0,
                max_particles_per_rank=count,
                max_aabb_volume_ratio=1.0,
                max_aabb_aspect_ratio=1.0,
            )

        count_balanced = repartition("count")
        uniform_weighted = repartition("weighted", make_costs(hot=False))
        concentrated_weighted = repartition("weighted", make_costs(hot=True))
        repeated_weighted = repartition("weighted", make_costs(hot=True))
        regularized = repartition("weighted_regularized", make_costs(hot=True))

        def local_load(block, hot=False):
            rates = [100 if hot and index == hot_interval else 1
                     for index in range(config.interval_count)]
            return sum(rates[interval_index(key, config.interval_bits)]
                       for key in block.keys)

        gathered = comm.gather((
            count_balanced.indices,
            tuple(len(count_balanced.indices) for _ in (0,)),
            local_load(count_balanced, hot=True),
            uniform_weighted.indices,
            len(uniform_weighted.indices),
            concentrated_weighted.indices,
            len(concentrated_weighted.indices),
            local_load(concentrated_weighted, hot=True),
            repeated_weighted.indices,
            dict(concentrated_weighted.partition_metrics),
            regularized.indices,
            dict(regularized.partition_metrics),
        ), root=0)
        if comm.Get_rank() != 0:
            return

        count_ids = [global_id for part in gathered for global_id in part[0]]
        weighted_ids = [global_id for part in gathered for global_id in part[5]]
        repeated_ids = [global_id for part in gathered for global_id in part[8]]
        regularized_ids = [global_id for part in gathered for global_id in part[10]]
        self.assertEqual(sorted(count_ids), list(range(count)))
        self.assertEqual(len(count_ids), len(set(count_ids)))
        self.assertEqual(sorted(weighted_ids), list(range(count)))
        self.assertEqual(len(weighted_ids), len(set(weighted_ids)))
        self.assertEqual(weighted_ids, repeated_ids)
        self.assertEqual(sorted(regularized_ids), list(range(count)))
        self.assertEqual(len(regularized_ids), len(set(regularized_ids)))
        uniform_sizes = [part[4] for part in gathered]
        self.assertLessEqual(max(uniform_sizes) - min(uniform_sizes), 1)
        count_loads = [part[2] for part in gathered]
        weighted_loads = [part[7] for part in gathered]
        self.assertLessEqual(max(weighted_loads), max(count_loads))
        if comm.Get_size() > 1:
            self.assertLess(max(weighted_loads), max(count_loads))
        for part in gathered:
            metrics = part[9]
            self.assertEqual(metrics["mode_requested"], "weighted")
            self.assertEqual(metrics["mode_used"], "weighted")
            self.assertIn("let_records_sent", metrics)
            self.assertIn("let_bytes_received", metrics)
            self.assertIn("migration_bytes_sent", metrics)
            self.assertIn("particles_local", metrics)
            regularized_metrics = part[11]
            self.assertEqual(regularized_metrics["mode_requested"], "weighted_regularized")
            self.assertIn(regularized_metrics["mode_used"], ("count", "weighted_regularized"))
            self.assertLessEqual(regularized_metrics["regularized_candidates_examined"], 32)
            self.assertLessEqual(
                regularized_metrics["regularized_candidates_valid"],
                regularized_metrics["regularized_candidates_examined"],
            )
            self.assertEqual(
                regularized_metrics["regularized_candidates_examined"],
                regularized_metrics["regularized_candidates_valid"]
                + regularized_metrics["regularized_candidates_rejected"],
            )
            self.assertIn("regularized_proposed_cuts", regularized_metrics)
            self.assertIn("regularized_selected_cuts", regularized_metrics)
            self.assertIn("regularized_count_candidate_included", regularized_metrics)
            self.assertIn("regularized_count_candidate_selected", regularized_metrics)
            self.assertIn("regularized_count_candidate_won_over_weighted",
                          regularized_metrics)
            if regularized_metrics["mode_used"] == "count":
                self.assertTrue(regularized_metrics["fallback_reason"])
            else:
                self.assertIn("aabb_candidate_weighted", regularized_metrics)
                self.assertIn("aabb_reference_count", regularized_metrics)
        if comm.Get_size() > 1:
            self.assertTrue(any(
                part[11]["regularized_count_candidate_included"]
                and part[11]["regularized_count_candidate_selected"]
                for part in gathered
            ))

    def test_regularized_search_includes_count_candidate_when_weighted_options_fail(self):
        comm = MPI.COMM_WORLD
        count = 64
        config = MortonCostConfig(
            interval_bits=1, samples_per_interval=1,
            max_relative_bounds_change=1.0,
            max_interval_distribution_drift=1.0,
        )
        if comm.Get_rank() == 0:
            positions = tuple((0.0, 0.0, index / (count - 1))
                              for index in range(count))
            velocities = tuple((0.0, 0.0, 0.0) for _ in range(count))
            masses = tuple(1.0 for _ in range(count))
            initial = distribute_particles(comm, positions, velocities, masses)
        else:
            initial = distribute_particles(comm)

        local_histogram = [0] * config.interval_count
        for key in initial.keys:
            local_histogram[interval_index(key, config.interval_bits)] += 1
        histograms = comm.allgather(tuple(local_histogram))
        histogram = tuple(sum(part[index] for part in histograms)
                          for index in range(config.interval_count))
        costs = tuple({
            "interval": index,
            "global_particles": particles,
            "global_sampled_targets": min(1, particles),
            "global_remote_evaluations_observed": min(1, particles) * (100 if index == 0 else 1),
            "global_estimated_remote_evaluations": particles * (100 if index == 0 else 1),
            "geometry_bounds": initial.bounds,
            "interval_bits": config.interval_bits,
            "samples_per_interval": config.samples_per_interval,
        } for index, particles in enumerate(histogram))
        records = tuple(
            (global_id, *position, *velocity, mass)
            for global_id, position, velocity, mass in zip(
                initial.indices, initial.positions, initial.velocities, initial.masses
            )
        )

        def repartition(mode, volume_ratio=1.25):
            return _morton_repartition(
                comm, records, count, partition_mode=mode,
                morton_cost_config=config,
                interval_costs=costs,
                min_particles_per_rank=0,
                max_particles_per_rank=count,
                max_aabb_volume_ratio=volume_ratio,
                max_aabb_aspect_ratio=1.25,
            )

        count_block = repartition("count")
        weighted_block = repartition("weighted")
        regularized = repartition("weighted_regularized")
        count_rescue = repartition("weighted_regularized", volume_ratio=1.0)
        gathered = comm.gather((
            count_block.indices, weighted_block.indices,
            regularized.indices, count_rescue.indices,
            dict(weighted_block.partition_metrics),
            dict(regularized.partition_metrics),
            dict(count_rescue.partition_metrics),
        ), root=0)
        for block in (count_block, weighted_block, regularized, count_rescue):
            ids = comm.allgather(block.indices)
            flattened = [global_id for rank_ids in ids for global_id in rank_ids]
            self.assertEqual(sorted(flattened), list(range(count)))
            self.assertEqual(len(flattened), len(set(flattened)))
        if comm.Get_rank() != 0:
            return

        count_ids = [global_id for part in gathered for global_id in part[0]]
        weighted_ids = [global_id for part in gathered for global_id in part[1]]
        regularized_ids = [global_id for part in gathered for global_id in part[2]]
        count_rescue_ids = [global_id for part in gathered for global_id in part[3]]
        expected_count_cuts = tuple(
            sum(len(gathered[index][0]) for index in range(rank + 1))
            for rank in range(comm.Get_size() - 1)
        )
        self.assertEqual(sorted(count_ids), list(range(count)))
        self.assertEqual(sorted(weighted_ids), list(range(count)))
        self.assertEqual(sorted(regularized_ids), list(range(count)))
        self.assertEqual(sorted(count_rescue_ids), list(range(count)))
        self.assertEqual(len(set(weighted_ids)), count)
        self.assertEqual(len(set(regularized_ids)), count)
        if comm.Get_size() == 2:
            accepted_metrics = gathered[0][5]
            count_rescue_metrics = gathered[0][6]
            self.assertEqual(
                accepted_metrics["mode_used"], "weighted_regularized"
            )
            self.assertNotEqual(
                accepted_metrics["regularized_selected_cuts"],
                accepted_metrics["regularized_proposed_cuts"],
            )
            self.assertGreater(
                accepted_metrics["regularized_candidates_rejected_geometry"], 0
            )
            self.assertGreater(accepted_metrics["regularized_candidates_valid"], 0)
            reports = accepted_metrics["regularized_candidate_diagnostics"]
            self.assertEqual(
                len(reports), accepted_metrics["regularized_candidates_examined"]
            )
            selected = accepted_metrics["regularized_selected_cuts"]
            self.assertTrue(any(report["valid"] and report["cuts"] == selected
                                for report in reports))
            self.assertTrue(any(not report["valid"] and report["rejection_reasons"]
                                for report in reports))
            self.assertTrue(accepted_metrics["regularized_count_candidate_included"])
            self.assertGreaterEqual(
                accepted_metrics["regularized_count_candidate_index"], 0
            )
            self.assertEqual(
                sum(report["is_count_candidate"]
                    for report in accepted_metrics["regularized_candidate_diagnostics"]),
                1,
            )
            self.assertEqual(
                accepted_metrics["regularized_candidate_diagnostics"][
                    accepted_metrics["regularized_count_candidate_index"]
                ]["cuts"],
                expected_count_cuts,
            )
            self.assertTrue(count_rescue_metrics["regularized_count_candidate_included"])
            self.assertTrue(count_rescue_metrics["regularized_count_candidate_selected"])
            self.assertEqual(count_rescue_metrics["mode_used"], "weighted_regularized")
            self.assertEqual(
                count_rescue_metrics["regularized_selected_cuts"],
                count_rescue_metrics["regularized_candidate_diagnostics"][
                    count_rescue_metrics["regularized_count_candidate_index"]
                ]["cuts"],
            )
            self.assertEqual(
                count_rescue_metrics["regularized_count_candidate_decision"],
                "selected_as_only_valid_candidate",
            )
            self.assertFalse(
                count_rescue_metrics["regularized_count_candidate_won_over_weighted"]
            )

    def test_uniform_3d_aabb_diagnostics_separate_volume_and_aspect_rejections(self):
        global_bounds = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        count_cube = ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5))

        # Una expansión isotrópica del 20 % por eje da 1.2^3 = 1.728
        # veces el volumen; el límite configurado es sobre volumen total.
        expanded_cube = ((0.0, 0.0, 0.0), (0.6, 0.6, 0.6))
        volume_report, volume_reason = _weighted_geometry_diagnostics(
            (expanded_cube,), (count_cube,), global_bounds, 1.25, 1.25,
            candidate_counts=(80,), reference_counts=(64,),
        )
        volume_rank = volume_report[0]
        self.assertAlmostEqual(volume_rank["volume_ratio"], 1.728)
        self.assertAlmostEqual(volume_rank["candidate_aspect_ratio"], 1.0)
        self.assertEqual(volume_rank["aspect_ratio_ratio"], 1.0)
        self.assertEqual(volume_rank["rejection_reasons"],
                         ("volume_ratio_exceeds_limit",))
        self.assertEqual(volume_reason, "weighted_aabb_volume_limit_rank_0")
        self.assertEqual(volume_rank["candidate_particles"], 80)
        self.assertEqual(volume_rank["reference_particles"], 64)

        # El volumen puede disminuir y aun así fallar por una forma más alargada.
        elongated_box = ((0.0, 0.0, 0.0), (0.8, 0.25, 0.5))
        aspect_report, aspect_reason = _weighted_geometry_diagnostics(
            (elongated_box,), (count_cube,), global_bounds, 1.25, 1.25,
        )
        aspect_rank = aspect_report[0]
        self.assertAlmostEqual(aspect_rank["volume_ratio"], 0.8)
        self.assertAlmostEqual(aspect_rank["aspect_ratio_ratio"], 3.2)
        self.assertEqual(aspect_rank["rejection_reasons"],
                         ("aspect_ratio_exceeds_limit",))
        self.assertEqual(aspect_reason, "weighted_aabb_aspect_limit_rank_0")

    def test_regularized_neighborhood_includes_count_once_even_with_empty_ranks(self):
        same_cuts, _ = _regularized_cut_neighborhood(
            (2, 4, 6), (2, 4, 6, 8), 8, 4, 0, 8,
        )
        self.assertEqual(same_cuts.count((2, 4, 6)), 1)

        # N<P genera extremos repetidos para rangos vacíos; count debe
        # permanecer candidato aunque la vecindad ponderada exija cortes únicos.
        empty_rank_cuts, _ = _regularized_cut_neighborhood(
            (1, 2, 2), (1, 2, 2, 2), 2, 4, 0, 2,
        )
        self.assertEqual(empty_rank_cuts, ((1, 2, 2),))

    def test_weighted_and_count_integrations_preserve_ids_and_theta_zero_state(self):
        comm = MPI.COMM_WORLD
        count = 3 * comm.Get_size() + 5
        initial = self._state(count) if comm.Get_rank() == 0 else None
        config = MortonCostConfig(
            interval_bits=2, samples_per_interval=1,
            max_relative_bounds_change=1.0,
            max_interval_distribution_drift=1.0,
        )

        def run(mode, theta=0.0):
            local = integrate(
                comm,
                *(initial if comm.Get_rank() == 0 else (None, None, None)),
                dt=0.0002, steps=2, theta=theta, epsilon=0.04, G=0.8,
                partition_mode=mode, morton_cost_config=config,
                min_particles_per_rank=1, max_particles_per_rank=count,
            )
            parts = comm.gather((local.indices, local.positions, local.velocities,
                                 local.masses, dict(local.partition_metrics)), root=0)
            if comm.Get_rank() != 0:
                return None
            positions = [None] * count
            velocities = [None] * count
            masses = [None] * count
            ids = []
            for indices, local_positions, local_velocities, local_masses, _ in parts:
                ids.extend(indices)
                for global_id, position, velocity, mass in zip(
                    indices, local_positions, local_velocities, local_masses
                ):
                    positions[global_id] = position
                    velocities[global_id] = velocity
                    masses[global_id] = mass
            return (tuple(positions), tuple(velocities), tuple(masses)), ids, parts

        default = self._run(comm, count, steps=2, dt=0.0002, theta=0.0,
                            epsilon=0.04)
        explicit_count = run("count")
        weighted = run("weighted")
        regularized = run("weighted_regularized")
        positive_count = run("count", theta=0.18)
        positive_weighted = run("weighted", theta=0.18)
        positive_regularized = run("weighted_regularized", theta=0.18)
        if comm.Get_rank() != 0:
            return
        self.assertEqual(default, explicit_count[0])
        self.assertEqual(weighted[1] and sorted(weighted[1]), list(range(count)))
        self.assertEqual(len(weighted[1]), len(set(weighted[1])))
        self._assert_state_close(weighted[0], explicit_count[0], places=10)
        self.assertEqual(weighted[0][2], explicit_count[0][2])
        self.assertEqual(regularized[1] and sorted(regularized[1]), list(range(count)))
        self.assertEqual(len(regularized[1]), len(set(regularized[1])))
        self._assert_state_close(regularized[0], explicit_count[0], places=10)
        self.assertEqual(regularized[0][2], explicit_count[0][2])
        for part in weighted[2]:
            metrics = part[4]
            self.assertEqual(metrics["mode_requested"], "weighted")
            self.assertIn("remote_force_evaluations_observed", metrics)
            self.assertIn("estimated_cost_local_targets", metrics)
        expected_positive = sequential_integrate(
            *initial, 0.0002, 2, "barnes_hut", theta=0.18,
            epsilon=0.04, G=0.8,
        )
        positive_reference = (
            tuple(map(tuple, expected_positive[0])),
            tuple(map(tuple, expected_positive[1])), initial[2],
        )
        self._assert_state_relative_error(
            positive_count[0], positive_reference, maximum_error=0.03
        )
        self._assert_state_relative_error(
            positive_weighted[0], positive_reference, maximum_error=0.03
        )
        self._assert_state_relative_error(
            positive_weighted[0], positive_count[0], maximum_error=0.03
        )
        self.assertEqual(positive_regularized[1] and sorted(positive_regularized[1]),
                         list(range(count)))
        self._assert_state_relative_error(
            positive_regularized[0], positive_reference, maximum_error=0.03
        )

    def test_weighted_mode_supports_fewer_particles_than_ranks(self):
        comm = MPI.COMM_WORLD
        count = max(1, comm.Get_size() - 1)
        initial = self._state(count) if comm.Get_rank() == 0 else None
        local = integrate(
            comm,
            *(initial if comm.Get_rank() == 0 else (None, None, None)),
            dt=0.0001, steps=1, theta=0.0, partition_mode="weighted",
            min_particles_per_rank=0, max_particles_per_rank=count,
        )
        gathered = comm.gather(local.indices, root=0)
        if comm.Get_rank() == 0:
            ids = [global_id for part in gathered for global_id in part]
            self.assertEqual(sorted(ids), list(range(count)))
            self.assertEqual(len(ids), len(set(ids)))

        regularized = integrate(
            comm,
            *(initial if comm.Get_rank() == 0 else (None, None, None)),
            dt=0.0001, steps=1, theta=0.0,
            partition_mode="weighted_regularized",
            min_particles_per_rank=0, max_particles_per_rank=count,
        )
        regularized_ids_by_rank = comm.gather(regularized.indices, root=0)
        if comm.Get_rank() == 0:
            ids = [global_id for part in regularized_ids_by_rank for global_id in part]
            self.assertEqual(sorted(ids), list(range(count)))
            self.assertEqual(len(ids), len(set(ids)))

    def test_candidate_aabbs_are_exact_and_degenerate_boxes_are_regularized(self):
        comm = MPI.COMM_WORLD
        count = 2 * comm.Get_size() + 1
        state = self._state(count) if comm.Get_rank() == 0 else None
        block = distribute_particles(
            comm,
            *(state if state is not None else (None, None, None)),
        )
        counts = block.counts
        ends = []
        offset = 0
        for local_count in counts:
            offset += local_count
            ends.append(offset)
        records = tuple(
            (global_id, *position, *velocity, mass)
            for global_id, position, velocity, mass in zip(
                block.indices, block.positions, block.velocities, block.masses
            )
        )
        prefix = sum(counts[:comm.Get_rank()])
        boxes = _candidate_aabb_summaries(
            comm, records, prefix, (tuple(ends),), count
        )[0]
        if block.positions:
            expected = (
                tuple(min(point[axis] for point in block.positions) for axis in range(3)),
                tuple(max(point[axis] for point in block.positions) for axis in range(3)),
            )
        else:
            expected = None
        self.assertEqual(boxes[comm.Get_rank()], expected)

        degenerate = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        global_bounds = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        shape = _regularized_aabb_shape(degenerate, global_bounds)
        self.assertTrue(all(math.isfinite(value) for value in shape))
        volume_logs, aspects, reason = _check_weighted_geometry(
            (degenerate,), (degenerate,), global_bounds, 1.25, 1.25
        )
        self.assertEqual(volume_logs, [0.0])
        self.assertEqual(aspects, [1.0])
        self.assertIsNone(reason)


if __name__ == "__main__":
    unittest.main()
