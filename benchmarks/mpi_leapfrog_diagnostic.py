"""Instrumentación por rango y paso para la integración MPI Leapfrog KDK.

Ejemplo (los CSV deben ser rutas nuevas)::

    mpirun -n 2 ./.venv/bin/python -m benchmarks.mpi_leapfrog_diagnostic \
        --particles 20000 --steps 100 --dt 0.01 --theta 0.5 \
        --raw-output benchmarks/results/mpi_leapfrog_diag_raw_p2.csv \
        --summary-output benchmarks/results/mpi_leapfrog_diag_summary_p2.csv

La generación inicial y la reconstrucción/validación final de IDs quedan fuera
de los intervalos de integración. Cada llamada colectiva se cronometra como tal;
su duración puede incluir transferencia y espera de otros rangos.
"""

import argparse
import csv
import json
import math
import platform
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

from mpi4py import MPI

from benchmarks.mpi_diagnostic import INPUT_FIELDS, _collective_args, _diagnostic_input
from mpi.remote_octree import REMOTE_KERNELS, resolve_remote_kernel
from benchmarks.mpi_runner import _hardware_metadata, _sync_error
from mpi.diagnostics import MPIDiagnostics
from mpi.leapfrog import (
    _DEFAULT_MAX_AABB_ASPECT_RATIO,
    _DEFAULT_MAX_AABB_VOLUME_RATIO,
    integrate,
)
from mpi.morton_cost import MortonCostConfig
from mpi.partition import gather_particles


PHASES = (
    "initial_particle_distribution",
    "initial_local_octree_construction",
    "initial_acceleration_calculation",
    "kick_initial",
    "drift",
    "morton_migration_total",
    "migration_global_bounds",
    "migration_morton_key_generation",
    "migration_local_sort",
    "migration_sample_generation",
    "migration_sample_exchange_splitters",
    "migration_first_exchange_bucket_prep",
    "migration_first_particle_exchange",
    "migration_first_exchange_packing",
    "migration_first_exchange_count_exchange",
    "migration_first_exchange_buffer_preparation",
    "migration_first_exchange_alltoallv",
    "migration_first_exchange_reconstruction",
    "migration_first_receive_sort",
    "migration_received_count_collection",
    "migration_exact_balance",
    "migration_second_particle_exchange",
    "migration_second_exchange_packing",
    "migration_second_exchange_count_exchange",
    "migration_second_exchange_buffer_preparation",
    "migration_second_exchange_alltoallv",
    "migration_second_exchange_reconstruction",
    "migration_final_sort",
    "migration_particleblock_reconstruction",
    "local_octree_construction",
    "acceleration_calculation",
    "metadata_domains",
    "mpi_error_coordination",
    "remote_octree_build",
    "remote_interaction_plan_build",
    "local_tree_traversal",
    "remote_interaction_evaluation",
    "remote_record_evaluation",
    "remote_tree_traversal",
    "kick_final",
    "let_pack",
    "mpi_buffer_preparation",
    "mpi_exchange",
    "let_reconstruction_validation",
)

BASE_METRICS = (
    "particles_before_migration", "particles_after_migration",
    "migration_local_samples", "migration_global_samples",
    "migration_first_exchange_particles_sent",
    "migration_first_exchange_particles_received",
    "migration_first_exchange_bytes_sent", "migration_first_exchange_bytes_received",
    "migration_second_exchange_particles_sent",
    "migration_second_exchange_particles_received",
    "migration_second_exchange_bytes_sent", "migration_second_exchange_bytes_received",
    "let_records_sent", "let_records_received", "aggregate_records_sent",
    "aggregate_records_received", "particle_records_sent",
    "particle_records_received", "bytes_sent", "bytes_received",
    "remote_record_target_product", "remote_octree_nodes_built",
    "remote_structural_traversals", "remote_nodes_visited",
    "remote_reusable_interactions", "remote_plan_aggregates_accepted",
    "remote_plan_individual_records", "remote_aggregates_accepted",
    "remote_individual_records_evaluated", "remote_force_evaluations",
    "morton_interval_costs",
    "partition_mode_requested", "partition_mode_used", "partition_fallback_reason",
    "weighted_cost_estimated", "weighted_cost_observed_before_migration",
    "weighted_sample_observed_cost_assigned", "weighted_partition_particles",
    "aabb_volume_log_ratio", "aabb_aspect_ratio",
    "aabb_candidate_weighted", "aabb_reference_count",
    "regularized_candidates_examined", "regularized_candidates_valid",
    "regularized_candidates_rejected", "regularized_candidates_rejected_geometry",
    "regularized_candidates_rejected_particle_limits", "regularized_proposed_cuts",
    "regularized_selected_cuts", "regularized_candidate_diagnostics",
    "regularized_count_candidate_included", "regularized_count_candidate_index",
    "regularized_count_candidate_selected",
    "regularized_count_candidate_won_over_weighted",
    "regularized_count_candidate_decision",
    "aabb_selected_regularized",
    "aabb_selected_volume_log_ratio", "aabb_selected_aspect_ratio",
    "migration_state_records_sent", "migration_state_records_received",
    "migration_state_bytes_sent", "migration_state_bytes_received",
    "receiver_aabb", "aabb_before_migration", "aabb_after_migration",
    "let_pair_metrics", "particles_local", "remote_evaluation_seconds",
    "coordination_seconds", "remote_cost_estimated_local_targets",
    "remote_cost_observed_local_targets", "remote_force_evaluations_by_owner",
    "remote_shared_aggregate_evaluations_by_owner",
)

JSON_METRICS = (
    "morton_interval_costs", "receiver_aabb", "aabb_before_migration",
    "aabb_after_migration", "let_pair_metrics",
    "aabb_candidate_weighted", "aabb_reference_count",
    "regularized_proposed_cuts", "regularized_selected_cuts",
    "regularized_candidate_diagnostics", "aabb_selected_regularized",
    "remote_force_evaluations_by_owner",
    "remote_shared_aggregate_evaluations_by_owner",
)

STRING_METRICS = (
    "partition_mode_requested", "partition_mode_used", "partition_fallback_reason",
    "regularized_count_candidate_decision",
)

REPLICATED_NUMERIC_METRICS = (
    "regularized_candidates_examined", "regularized_candidates_valid",
    "regularized_candidates_rejected", "regularized_candidates_rejected_geometry",
    "regularized_candidates_rejected_particle_limits",
    "regularized_count_candidate_included", "regularized_count_candidate_index",
    "regularized_count_candidate_selected",
    "regularized_count_candidate_won_over_weighted",
)
REPLICATED_JSON_METRICS = (
    "regularized_proposed_cuts", "regularized_selected_cuts",
    "regularized_candidate_diagnostics",
)

METADATA_FIELDS = (
    "N", "processes", "seed", "theta", "epsilon", "G", "dt", "steps",
    "partition_mode",
    "repetitions", "warmups", "morton_interval_bits",
    "morton_samples_per_interval",
    "max_aabb_volume_ratio", "max_aabb_aspect_ratio",
    "python_version", "mpi_version", "os", "timestamp_utc",
    "cpu_architecture", "processor_identifier", "physical_cores",
    "logical_cores", "total_memory_bytes",
)


def _metadata():
    try:
        mpi_version = MPI.Get_library_version().replace("\x00", "").strip()
    except Exception:
        mpi_version = ""
    hardware = _hardware_metadata()
    return {
        "python_version": platform.python_version(),
        "mpi_version": mpi_version,
        "os": platform.platform(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **hardware,
        "total_memory_bytes": hardware.get("total_memory_bytes", ""),
    }


def _metric_value(metrics, name):
    value = metrics.get(name, "" if name in JSON_METRICS or name in STRING_METRICS else 0)
    if isinstance(value, (tuple, list, dict)):
        return json.dumps(value, separators=(",", ":"))
    return value


def _migration_vector_fields(process_count):
    fields = []
    for exchange in ("first", "second"):
        for rank in range(process_count):
            fields.extend((
                f"migration_{exchange}_exchange_particles_sent_to_{rank}",
                f"migration_{exchange}_exchange_bytes_sent_to_{rank}",
                f"migration_{exchange}_exchange_particles_received_from_{rank}",
                f"migration_{exchange}_exchange_bytes_received_from_{rank}",
            ))
    return tuple(fields)


def _phases(process_count):
    return (*PHASES, *(f"let_construction_receiver_{rank}"
                       for rank in range(process_count)))


def raw_fields(process_count):
    return (*METADATA_FIELDS, "repetition", "rank", "step", "step_kind",
            "particles_before", "particles_after", "step_total_seconds",
            *(f"{phase}_seconds" for phase in _phases(process_count)), *BASE_METRICS,
            *_migration_vector_fields(process_count), *INPUT_FIELDS, "remote_kernel")


def summary_fields(process_count):
    metric_totals = tuple(dict.fromkeys((
        "particles_before", "particles_after",
        *(name for name in BASE_METRICS
          if name not in JSON_METRICS and name not in STRING_METRICS
          and name not in REPLICATED_NUMERIC_METRICS),
    )))
    vector_totals = []
    for exchange in ("first", "second"):
        for rank in range(process_count):
            vector_totals.extend((
                f"migration_{exchange}_exchange_particles_sent_to_{rank}_total",
                f"migration_{exchange}_exchange_bytes_sent_to_{rank}_total",
                f"migration_{exchange}_exchange_particles_received_from_{rank}_total",
                f"migration_{exchange}_exchange_bytes_received_from_{rank}_total",
            ))
    return (*METADATA_FIELDS, "repetition", "step", "step_kind",
            "step_total_max_seconds", "step_total_mean_seconds",
            *(f"{phase}_max_seconds" for phase in _phases(process_count)),
            *(f"{phase}_mean_seconds" for phase in _phases(process_count)),
            *(f"{metric}_total" for metric in metric_totals),
            *JSON_METRICS, *STRING_METRICS,
            *REPLICATED_NUMERIC_METRICS, *vector_totals, *INPUT_FIELDS, "remote_kernel")


def build_csv_rows(step_records_by_rank, *, particle_count, process_count,
                   repetition, parameters, metadata):
    """Valida unicidad rango/paso y construye filas raw y resumen deterministas."""
    expected_steps = set(range(parameters["steps"] + 1))
    flattened = [record for rank_records in step_records_by_rank for record in rank_records]
    keys = [(record["rank"], record["step"]) for record in flattened]
    expected_keys = {
        (rank, step)
        for rank in range(process_count)
        for step in expected_steps
    }
    if len(keys) != len(set(keys)) or set(keys) != expected_keys:
        raise ValueError("Los registros diagnósticos deben contener cada par rango/paso una vez.")

    common = {
        "N": particle_count,
        "processes": process_count,
        "repetition": repetition,
        **parameters,
        **metadata,
        "remote_kernel": resolve_remote_kernel(parameters.get("remote_kernel")),
    }
    raw = []
    for record in sorted(flattened, key=lambda item: (item["step"], item["rank"])):
        metrics = record["metrics"]
        row = {
            **common,
            "rank": record["rank"],
            "step": record["step"],
            "step_kind": "initial_force" if record["step"] == 0 else "kdk_step",
            "particles_before": record["particles_before"],
            "particles_after": record["particles_after"],
            "step_total_seconds": record["step_total_seconds"],
            **{f"{phase}_seconds": record["phase_seconds"].get(phase, 0.0)
               for phase in _phases(process_count)},
            **{metric: _metric_value(metrics, metric) for metric in BASE_METRICS},
        }
        for exchange in ("first", "second"):
            for other_rank in range(process_count):
                for kind in ("particles", "bytes"):
                    sent = f"{exchange}_exchange_{kind}_sent_to_{other_rank}"
                    received = f"{exchange}_exchange_{kind}_received_from_{other_rank}"
                    row[f"migration_{sent}"] = metrics.get(f"migration_{sent}", 0)
                    row[f"migration_{received}"] = metrics.get(f"migration_{received}", 0)
        raw.append(row)

    summary = []
    for step in sorted(expected_steps):
        rows = [row for row in raw if row["step"] == step]
        summary_row = {
            **common,
            "step": step,
            "step_kind": "initial_force" if step == 0 else "kdk_step",
            "step_total_max_seconds": max(row["step_total_seconds"] for row in rows),
            "step_total_mean_seconds": statistics.fmean(
                row["step_total_seconds"] for row in rows
            ),
        }
        for phase in _phases(process_count):
            values = [row[f"{phase}_seconds"] for row in rows]
            summary_row[f"{phase}_max_seconds"] = max(values)
            summary_row[f"{phase}_mean_seconds"] = statistics.fmean(values)
        for metric in BASE_METRICS:
            if (metric in JSON_METRICS or metric in STRING_METRICS
                    or metric in REPLICATED_NUMERIC_METRICS):
                continue
            values = [float(row[metric]) for row in rows]
            summary_row[f"{metric}_total"] = sum(values)
        for metric in REPLICATED_NUMERIC_METRICS:
            values = [int(row[metric]) for row in rows]
            if any(value != values[0] for value in values):
                raise ValueError(f"El metadato {metric} debe coincidir entre rangos.")
            summary_row[metric] = values[0]
        interval_rows = [
            json.loads(row["morton_interval_costs"])
            for row in rows if row["morton_interval_costs"]
        ]
        if interval_rows:
            merged = []
            for interval in range(len(interval_rows[0])):
                local_names = (
                    "local_particles", "local_sampled_targets",
                    "local_remote_evaluations_observed",
                    "local_estimated_remote_evaluations",
                )
                item = {"interval": interval}
                item.update({
                    name: sum(float(entry[interval][name]) for entry in interval_rows)
                    for name in local_names
                })
                for name in (
                    "global_particles", "global_sampled_targets",
                    "global_remote_evaluations_observed",
                    "global_estimated_remote_evaluations",
                ):
                    item[name] = interval_rows[0][interval][name]
                merged.append(item)
            summary_row["morton_interval_costs"] = json.dumps(
                merged, separators=(",", ":")
            )
        else:
            summary_row["morton_interval_costs"] = ""
        for metric in JSON_METRICS:
            if metric == "morton_interval_costs":
                continue
            if metric in REPLICATED_JSON_METRICS:
                values = [row[metric] for row in rows if row[metric]]
                if values and any(value != values[0] for value in values):
                    raise ValueError(f"El metadato {metric} debe coincidir entre rangos.")
                summary_row[metric] = values[0] if values else ""
                continue
            collected = []
            for row in rows:
                encoded = row[metric]
                if not encoded:
                    continue
                value = json.loads(encoded)
                if metric == "let_pair_metrics":
                    collected.extend(
                        {"reporting_rank": row["rank"], **entry}
                        for entry in value
                    )
                else:
                    collected.append({"rank": row["rank"], "value": value})
            summary_row[metric] = json.dumps(collected, separators=(",", ":")) if collected else ""
        for metric in STRING_METRICS:
            values = [row[metric] for row in rows if row[metric] != ""]
            if values and any(value != values[0] for value in values):
                raise ValueError(f"El metadato {metric} debe coincidir entre rangos.")
            summary_row[metric] = values[0] if values else ""
        summary_row["particles_before_total"] = sum(
            row["particles_before"] for row in rows
        )
        summary_row["particles_after_total"] = sum(
            row["particles_after"] for row in rows
        )
        for exchange in ("first", "second"):
            for other_rank in range(process_count):
                for kind in ("particles", "bytes"):
                    for direction in ("sent_to", "received_from"):
                        field = f"migration_{exchange}_exchange_{kind}_{direction}_{other_rank}"
                        summary_row[f"{field}_total"] = sum(
                            int(row[field]) for row in rows
                        )
        summary.append(summary_row)
    return raw, summary


def _write_csv(path, fields, rows):
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def write_csvs(raw_path, summary_path, raw_rows, summary_rows, process_count):
    raw_output, summary_output = Path(raw_path), Path(summary_path)
    if raw_output.resolve() == summary_output.resolve():
        raise ValueError("Los CSV crudo y resumen deben tener rutas distintas.")
    if raw_output.exists() or summary_output.exists():
        raise FileExistsError("Los CSV de diagnóstico existentes no se sobrescriben.")
    _write_csv(raw_output, raw_fields(process_count), raw_rows)
    _write_csv(summary_output, summary_fields(process_count), summary_rows)


def _validate_output_paths(comm, raw_path, summary_path, root):
    error = None
    if comm.Get_rank() == root:
        if Path(raw_path).resolve() == Path(summary_path).resolve():
            error = "Los CSV crudo y resumen deben usar rutas distintas."
        elif Path(raw_path).exists() or Path(summary_path).exists():
            error = "No se sobrescriben CSV existentes; elige rutas nuevas."
    error = comm.bcast(error, root=root)
    if error:
        raise FileExistsError(error)


def run_diagnostic_trial(comm, state, particle_count, *, dt, theta, G, epsilon,
                         steps, root=0, morton_cost_config=None,
                         partition_mode="count",
                         max_aabb_volume_ratio=_DEFAULT_MAX_AABB_VOLUME_RATIO,
                         max_aabb_aspect_ratio=_DEFAULT_MAX_AABB_ASPECT_RATIO,
                         remote_kernel=None):
    diagnostics = MPIDiagnostics(morton_cost_config=morton_cost_config)
    local_block = integrate(
        comm,
        *(state if comm.Get_rank() == root else (None, None, None)),
        dt=dt, steps=steps, theta=theta, G=G, epsilon=epsilon,
        root=root, diagnostics=diagnostics, partition_mode=partition_mode,
        max_aabb_volume_ratio=max_aabb_volume_ratio,
        max_aabb_aspect_ratio=max_aabb_aspect_ratio, remote_kernel=remote_kernel,
    )
    for step_record in diagnostics.step_records:
        metrics = step_record["metrics"]
        metrics["partition_mode_requested"] = partition_mode
        if step_record["step"] == 0:
            metrics.setdefault("partition_mode_used", "count")
        else:
            metrics.setdefault("partition_mode_used", partition_mode)
    # Reunión y validación fuera de los relojes internos de integrate().
    final_state = gather_particles(comm, local_block, root=root)
    gathered_records = comm.gather(tuple(diagnostics.step_records), root=root)
    if comm.Get_rank() != root:
        return None
    if final_state is None or len(final_state[0]) != particle_count:
        raise ValueError("El estado final no contiene todas las partículas.")
    return gathered_records


def run_diagnostic(comm, *, particle_count=None, seed=None, theta=0.5,
                   epsilon=0.01, G=1.0, dt=0.01, steps=100,
                   repetitions=5, warmups=1, root=0,
                   partition_mode="count",
                   max_aabb_volume_ratio=_DEFAULT_MAX_AABB_VOLUME_RATIO,
                   max_aabb_aspect_ratio=_DEFAULT_MAX_AABB_ASPECT_RATIO,
                   morton_interval_bits=None, morton_samples_per_interval=8,
                   raw_output="benchmarks/results/mpi_leapfrog_diag_raw.csv",
                   summary_output="benchmarks/results/mpi_leapfrog_diag_summary.csv",
                   input_path=None, remote_kernel=None):
    rank, process_count = comm.Get_rank(), comm.Get_size()
    local_error = None
    try:
        remote_kernel = resolve_remote_kernel(remote_kernel)
        if (particle_count is not None and particle_count <= 0) or repetitions <= 0 or warmups < 0 or steps < 0:
            raise ValueError("N/repeticiones deben ser positivos; warmups y steps no negativos.")
        if not 0 <= root < process_count:
            raise ValueError("root debe ser un rango MPI válido.")
        if partition_mode not in ("count", "weighted", "weighted_regularized"):
            raise ValueError(
                "partition_mode debe ser 'count', 'weighted' o 'weighted_regularized'."
            )
        if (not math.isfinite(max_aabb_volume_ratio) or max_aabb_volume_ratio < 1.0
                or not math.isfinite(max_aabb_aspect_ratio)
                or max_aabb_aspect_ratio < 1.0):
            raise ValueError("Los límites AABB deben ser finitos y >= 1.")
        morton_cost_config = (
            MortonCostConfig(morton_interval_bits, morton_samples_per_interval)
            if morton_interval_bits is not None
            else (MortonCostConfig() if partition_mode == "weighted_regularized" else None)
        )
    except Exception as error:
        local_error = error
    _sync_error(comm, local_error, "configuración diagnóstica")
    _validate_output_paths(comm, raw_output, summary_output, root)

    state, particle_count, input_metadata = _diagnostic_input(comm, particle_count, seed, input_path, root)
    metadata = None
    if rank == root:
        metadata = {
            "python_version": platform.python_version(),
            "mpi_version": MPI.Get_library_version().replace("\x00", "").strip(),
            "os": platform.platform(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **_hardware_metadata(),
        }
    metadata = comm.bcast(metadata, root=root)
    parameters = {
        **input_metadata, "theta": theta, "epsilon": epsilon,
        "G": G, "dt": dt, "steps": steps, "remote_kernel": remote_kernel,
        "partition_mode": partition_mode,
        "max_aabb_volume_ratio": max_aabb_volume_ratio,
        "max_aabb_aspect_ratio": max_aabb_aspect_ratio,
        "repetitions": repetitions, "warmups": warmups,
        "morton_interval_bits": "" if morton_cost_config is None else morton_cost_config.interval_bits,
        "morton_samples_per_interval": "" if morton_cost_config is None else morton_cost_config.samples_per_interval,
    }
    all_raw, all_summary = [], []
    for repetition in range(-warmups, repetitions):
        rank_records = run_diagnostic_trial(
            comm, state, particle_count, dt=dt, theta=theta, G=G,
            epsilon=epsilon, steps=steps, root=root,
            morton_cost_config=morton_cost_config,
            partition_mode=partition_mode,
            max_aabb_volume_ratio=max_aabb_volume_ratio,
            max_aabb_aspect_ratio=max_aabb_aspect_ratio, remote_kernel=remote_kernel,
        )
        if rank != root or repetition < 0:
            continue
        raw_rows, summary_rows = build_csv_rows(
            rank_records,
            particle_count=particle_count,
            process_count=process_count,
            repetition=repetition + 1,
            parameters=parameters,
            metadata=metadata,
        )
        all_raw.extend(raw_rows)
        all_summary.extend(summary_rows)

    if rank == root:
        write_csvs(raw_output, summary_output, all_raw, all_summary, process_count)
        print(f"CSV crudo Leapfrog MPI: {raw_output}")
        print(f"CSV resumen Leapfrog MPI: {summary_output}")
        for row in all_summary:
            print(
                f"P={process_count} N={particle_count} rep={row['repetition']} "
                f"paso={row['step']} max={row['step_total_max_seconds']:.6f}s"
            )


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, help="N generado o N esperado con --input.")
    parser.add_argument("--input", type=Path, help="Archivo de partículas de siete columnas.")
    parser.add_argument("--seed", type=int, help="Semilla de generación (por defecto: 1729).")
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--epsilon", type=float, default=0.01)
    parser.add_argument("--G", type=float, default=1.0)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--root", type=int, default=0)
    parser.add_argument("--partition-mode",
                        choices=("count", "weighted", "weighted_regularized"),
                        default="count")
    parser.add_argument("--max-aabb-volume-ratio", type=float,
                        default=_DEFAULT_MAX_AABB_VOLUME_RATIO,
                        help="Máximo volumen AABB weighted/count (>=1).")
    parser.add_argument("--max-aabb-aspect-ratio", type=float,
                        default=_DEFAULT_MAX_AABB_ASPECT_RATIO,
                        help="Máximo aspecto AABB weighted/count (>=1).")
    parser.add_argument("--morton-interval-bits", type=int, default=None,
                        help="Activa estimación por 2**bits intervalos Morton (0..12).")
    parser.add_argument("--morton-samples-per-interval", type=int, default=8)
    parser.add_argument("--remote-kernel", choices=REMOTE_KERNELS,
                        help="Kernel remoto (por defecto: precomputed con tree).")
    parser.add_argument("--raw-output", required=True)
    parser.add_argument("--summary-output", required=True)
    return parser.parse_args(argv)


def main(argv=None):
    comm = MPI.COMM_WORLD
    args = _collective_args(comm, _parse_args, argv)
    try:
        run_diagnostic(
            comm,
            particle_count=args.particles,
            seed=args.seed,
            theta=args.theta,
            epsilon=args.epsilon,
            G=args.G,
            dt=args.dt,
            steps=args.steps,
            repetitions=args.repetitions,
            warmups=args.warmups,
            root=args.root,
            partition_mode=args.partition_mode,
            max_aabb_volume_ratio=args.max_aabb_volume_ratio,
            max_aabb_aspect_ratio=args.max_aabb_aspect_ratio,
            morton_interval_bits=args.morton_interval_bits,
            morton_samples_per_interval=args.morton_samples_per_interval,
            raw_output=args.raw_output,
            summary_output=args.summary_output,
            input_path=args.input, remote_kernel=args.remote_kernel,
        )
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        if comm.Get_rank() == 0:
            print(f"Diagnóstico Leapfrog MPI falló: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
