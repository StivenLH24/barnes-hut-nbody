"""Diagnóstico por fases del workload MPI de aceleraciones Barnes-Hut.

Ejemplo desde la raíz (P lo determina mpirun)::

    mpirun -n 2 ./.venv/bin/python -m benchmarks.mpi_diagnostic \
        --particles 20000 --repetitions 5 --warmups 1 \
        --raw-output benchmarks/results/mpi_diag_raw_p2.csv \
        --summary-output benchmarks/results/mpi_diag_summary_p2.csv

La generación seeded y la validación de IDs quedan fuera del tiempo medido.
Los CSV son exclusivos de esta herramienta y nunca se sobrescriben.
"""

import argparse
import csv
import hashlib
import math
import platform
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

from mpi4py import MPI

from benchmarks.mpi_runner import _sync_error
from benchmarks.physical_validation import _particle_rows
from benchmarks.runner import generate_particles
from mpi.accelerations import compute_local_accelerations
from mpi.remote_octree import REMOTE_KERNELS, resolve_remote_kernel
from mpi.diagnostics import MPIDiagnostics
from mpi.octree import LocalOctree
from mpi.partition import distribute_particles
from python.sequential.initial_conditions import load_initial_conditions


PHASES = (
    "diagnostic_synchronization",
    "partition_distribution",
    "local_octree_construction",
    "metadata_domains",
    "let_pack",
    "mpi_buffer_preparation",
    "mpi_exchange",
    "let_reconstruction_validation",
    "mpi_error_coordination",
    "remote_octree_build",
    "remote_interaction_plan_build",
    "local_tree_traversal",
    "remote_interaction_evaluation",
    "remote_record_evaluation",
    "remote_tree_traversal",
)
RAW_FIELDS = (
    "N", "processes", "repetition", "rank", "local_particle_count",
    "let_records_sent", "let_records_received", "aggregate_records_sent",
    "aggregate_records_received", "particle_records_sent",
    "particle_records_received", "bytes_sent", "bytes_received",
    "remote_record_target_product", "remote_octree_nodes_built",
    "remote_nodes_visited", "remote_structural_traversals",
    "remote_reusable_interactions", "remote_plan_aggregates_accepted",
    "remote_plan_individual_records", "remote_aggregates_accepted",
    "remote_individual_records_evaluated", "remote_force_evaluations",
    "remote_method", "rank_seconds", "theta", "epsilon",
    "G", "seed", "python_version", "mpi_version", "os", "timestamp_utc",
    "unattributed_seconds",
    *(f"{phase}_seconds" for phase in PHASES),
)
SUMMARY_FIELDS = (
    "N", "processes", "repetition", "local_particles_mean",
    "let_records_sent_total", "let_records_received_total",
    "aggregate_records_sent_total", "aggregate_records_received_total",
    "particle_records_sent_total", "particle_records_received_total",
    "bytes_sent_total", "bytes_received_total", "remote_record_target_product_total",
    "remote_octree_nodes_built_total", "remote_nodes_visited_total",
    "remote_structural_traversals_total", "remote_reusable_interactions_total",
    "remote_plan_aggregates_accepted_total", "remote_plan_individual_records_total",
    "remote_aggregates_accepted_total", "remote_individual_records_evaluated_total",
    "remote_force_evaluations_total", "remote_method", "theta", "epsilon", "G",
    "seed", "python_version", "mpi_version",
    "os", "timestamp_utc",
    *(field for phase in PHASES for field in
      (f"{phase}_max_seconds", f"{phase}_mean_seconds")),
    "rank_seconds_max", "rank_seconds_mean", "unattributed_seconds_max",
    "unattributed_seconds_mean",
)


INPUT_FIELDS = ("input_source", "input_path", "state_sha256")


def _diagnostic_input(comm, particle_count, seed, input_path, root):
    state = metadata = error = None
    if comm.Get_rank() == root:
        try:
            if input_path is None:
                count = 20_000 if particle_count is None else particle_count
                seed = 1729 if seed is None else seed
                state = generate_particles(count, seed)
            else:
                if root != 0:
                    raise ValueError("--input requiere --root 0.")
                if seed is not None:
                    raise ValueError("--seed solo se usa para generación interna.")
                state = load_initial_conditions(input_path)
                count = len(state[0])
                if particle_count is not None and particle_count != count:
                    raise ValueError(
                        f"--particles indica {particle_count}, pero --input contiene {count} partículas."
                    )
            digest = hashlib.sha256()
            for row in _particle_rows(state):
                digest.update(row.encode("ascii"))
            metadata = {
                "input_source": "generated" if input_path is None else "file",
                "input_path": "" if input_path is None else str(input_path),
                "seed": seed if input_path is None else "",
                "state_sha256": digest.hexdigest(),
            }
        except Exception as caught:
            error = ValueError(f"--input {input_path}: {caught}") if input_path is not None else caught
            count = None
    else:
        count = None
    _sync_error(comm, error, "condiciones iniciales del diagnóstico")
    count, metadata = comm.bcast((count, metadata), root=root)
    return state, count, metadata


def _collective_args(comm, parse_args, argv):
    args = exit_code = None
    if comm.Get_rank() == 0:
        try:
            args = parse_args(argv)
        except SystemExit as error:
            exit_code = error.code
    args, exit_code = comm.bcast((args, exit_code), root=0)
    if exit_code is not None:
        raise SystemExit(exit_code)
    return args


def _validate_output_paths(comm, raw_path, summary_path, root):
    error = None
    if comm.Get_rank() == root:
        if Path(raw_path).resolve() == Path(summary_path).resolve():
            error = "Los CSV raw y summary deben tener rutas distintas."
        elif Path(raw_path).exists() or Path(summary_path).exists():
            error = "No se sobrescriben CSV diagnósticos existentes. Elige nuevas rutas."
    error = comm.bcast(error, root=root)
    if error:
        raise FileExistsError(error)


def _validate_result(comm, local_indices, accelerations, global_count, root):
    local_error = None
    if len(local_indices) != len(accelerations):
        local_error = "Cantidad de IDs y aceleraciones locales inconsistente."
    elif any(not math.isfinite(value) for vector in accelerations for value in vector):
        local_error = "Se encontraron aceleraciones no finitas."
    errors = comm.allgather(local_error)
    first_error = next((item for item in errors if item is not None), None)
    if first_error:
        raise ValueError(first_error)

    id_parts = comm.gather(tuple(local_indices), root=root)
    error = None
    if comm.Get_rank() == root:
        all_ids = [global_id for part in id_parts for global_id in part]
        if len(all_ids) != global_count or sorted(all_ids) != list(range(global_count)):
            error = "Los IDs reunidos no forman exactamente el rango global esperado."
    error = comm.bcast(error, root=root)
    if error:
        raise ValueError(error)


def run_diagnostic_trial(comm, state, particle_count, theta=0.5,
                         gravitational_constant=1.0, epsilon=0.01, root=0,
                         remote_method="tree", *, remote_kernel=None):
    """Ejecuta una repetición; ``state`` solo se requiere en el rango raíz.

    El retorno es local y contiene tiempos de fase, contadores y tiempo total
    del rango. La comprobación global de IDs se hace después de detener el reloj.
    """
    diagnostics = MPIDiagnostics()
    diagnostics.set("local_particle_count", 0)
    started = MPI.Wtime()
    sync_started = MPI.Wtime()
    comm.Barrier()
    diagnostics.phase_seconds["diagnostic_synchronization"] += MPI.Wtime() - sync_started
    with diagnostics.measure("partition_distribution"):
        block = distribute_particles(
            comm,
            *(state if comm.Get_rank() == root else (None, None, None)),
            root=root,
        )
    sync_started = MPI.Wtime()
    comm.Barrier()
    diagnostics.phase_seconds["diagnostic_synchronization"] += MPI.Wtime() - sync_started
    with diagnostics.measure("local_octree_construction"):
        tree = LocalOctree(block)
    sync_started = MPI.Wtime()
    comm.Barrier()
    diagnostics.phase_seconds["diagnostic_synchronization"] += MPI.Wtime() - sync_started
    result = compute_local_accelerations(
        comm, tree, theta, G=gravitational_constant, epsilon=epsilon,
        diagnostics=diagnostics, remote_method=remote_method, remote_kernel=remote_kernel,
    )
    rank_seconds = MPI.Wtime() - started
    diagnostics.set("local_particle_count", len(block.indices))
    diagnostics.set("remote_record_target_product",
                    len(block.indices) * diagnostics.metrics.get("let_records_received", 0))

    # Validation and ID reconstruction deliberately occur outside rank_seconds.
    _validate_result(comm, result.indices, result.accelerations, particle_count, root)
    local = diagnostics.snapshot()
    local["rank_seconds"] = rank_seconds
    return local


def _metadata():
    try:
        mpi_version = MPI.Get_library_version().strip().replace("\n", " ").replace("\x00", "")
    except Exception:
        mpi_version = ""
    return {
        "python_version": platform.python_version(),
        "mpi_version": mpi_version,
        "os": platform.platform(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _write_csv(path, fields, rows):
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_diagnostic(comm, particle_count=None, repetitions=5, warmups=1,
                   seed=None, theta=0.5, epsilon=0.01, G=1.0,
                   raw_output="benchmarks/results/mpi_diagnostic_raw.csv",
                   summary_output="benchmarks/results/mpi_diagnostic_summary.csv",
                   root=0, remote_method="tree", *, input_path=None,
                   remote_kernel=None):
    process_count = comm.Get_size()
    rank = comm.Get_rank()
    error = None
    try:
        if (particle_count is not None and particle_count <= 0) or repetitions <= 0 or warmups < 0:
            raise ValueError("N y repeticiones deben ser positivos; warmups no negativo.")
        if not 0 <= root < process_count:
            raise ValueError("root debe ser un rango MPI válido.")
        if remote_method not in ("tree", "flat"):
            raise ValueError("remote_method debe ser 'tree' o 'flat'.")
        remote_kernel = resolve_remote_kernel(remote_kernel, remote_method)
    except (TypeError, ValueError) as caught:
        error = caught
    _sync_error(comm, error, "configuración diagnóstica")
    _validate_output_paths(comm, raw_output, summary_output, root)

    state, particle_count, input_metadata = _diagnostic_input(comm, particle_count, seed, input_path, root)

    timestamp = comm.bcast(_metadata() if rank == root else None, root=root)
    phases = PHASES + tuple(
        f"let_construction_receiver_{receiver}"
        for receiver in range(process_count)
    )
    raw_fields = RAW_FIELDS + tuple(
        f"let_construction_receiver_{receiver}_seconds"
        for receiver in range(process_count)
    ) + INPUT_FIELDS + ("remote_kernel",)
    summary_fields = SUMMARY_FIELDS + tuple(
        field
        for receiver in range(process_count)
        for field in (f"let_construction_receiver_{receiver}_max_seconds",
                      f"let_construction_receiver_{receiver}_mean_seconds")
    ) + INPUT_FIELDS + ("remote_kernel",)
    raw_rows = []
    summary_rows = []
    for repetition in range(-warmups, repetitions):
        local = run_diagnostic_trial(
            comm, state, particle_count, theta=theta,
            gravitational_constant=G, epsilon=epsilon, root=root,
            remote_method=remote_method, remote_kernel=remote_kernel,
        )
        gathered = comm.gather(local, root=root)
        if rank != root or repetition < 0:
            continue

        phases_by_rank = [sample["phase_seconds"] for sample in gathered]
        unattributed = [
            sample["rank_seconds"] - sum(sample["phase_seconds"].values())
            for sample in gathered
        ]
        max_phase = {
            phase: max(phase_values.get(phase, 0.0) for phase_values in phases_by_rank)
            for phase in phases
        }
        mean_phase = {
            phase: statistics.fmean(phase_values.get(phase, 0.0) for phase_values in phases_by_rank)
            for phase in phases
        }
        rank_times = [sample["rank_seconds"] for sample in gathered]
        base = {
            "N": particle_count,
            "processes": process_count,
            "repetition": repetition + 1,
            "theta": theta,
            "epsilon": epsilon,
            "G": G,
            **input_metadata,
            "remote_method": remote_method,
            "remote_kernel": remote_kernel,
            **timestamp,
        }
        for process_rank, sample in enumerate(gathered):
            metrics = sample["metrics"]
            row = {
                **base,
                "rank": process_rank,
                "local_particle_count": metrics.get("local_particle_count", 0),
                "rank_seconds": sample["rank_seconds"],
                "unattributed_seconds": unattributed[process_rank],
                **{name: metrics.get(name, 0) for name in (
                    "let_records_sent", "let_records_received",
                    "aggregate_records_sent", "aggregate_records_received",
                    "particle_records_sent", "particle_records_received",
                    "bytes_sent", "bytes_received", "remote_record_target_product",
                    "remote_octree_nodes_built", "remote_nodes_visited",
                    "remote_structural_traversals", "remote_reusable_interactions",
                    "remote_plan_aggregates_accepted", "remote_plan_individual_records",
                    "remote_aggregates_accepted", "remote_individual_records_evaluated",
                    "remote_force_evaluations",
                )},
                **{f"{phase}_seconds": sample["phase_seconds"].get(phase, 0.0)
                   for phase in phases},
            }
            raw_rows.append(row)

        summary = {
            **base,
            "local_particles_mean": statistics.fmean(
                item["metrics"].get("local_particle_count", 0) for item in gathered
            ),
            "rank_seconds_max": max(rank_times),
            "rank_seconds_mean": statistics.fmean(rank_times),
            "unattributed_seconds_max": max(unattributed),
            "unattributed_seconds_mean": statistics.fmean(unattributed),
        }
        for metric in (
            "let_records_sent", "let_records_received", "aggregate_records_sent",
            "aggregate_records_received", "particle_records_sent",
            "particle_records_received", "bytes_sent", "bytes_received",
            "remote_record_target_product", "remote_octree_nodes_built",
            "remote_nodes_visited", "remote_structural_traversals",
            "remote_reusable_interactions", "remote_plan_aggregates_accepted",
            "remote_plan_individual_records", "remote_aggregates_accepted",
            "remote_individual_records_evaluated", "remote_force_evaluations",
        ):
            summary[f"{metric}_total"] = sum(
                item["metrics"].get(metric, 0) for item in gathered
            )
        for phase in phases:
            summary[f"{phase}_max_seconds"] = max_phase[phase]
            summary[f"{phase}_mean_seconds"] = mean_phase[phase]
        summary_rows.append(summary)

    if rank == root:
        _write_csv(raw_output, raw_fields, raw_rows)
        _write_csv(summary_output, summary_fields, summary_rows)
        print(f"CSV crudo: {raw_output}")
        print(f"CSV resumen: {summary_output}")
        for row in summary_rows:
            print(
                f"P={process_count} N={particle_count} rep={row['repetition']} "
                f"rango_max={row['rank_seconds_max']:.6f}s "
                f"remotos={row['let_records_received_total']} "
                f"Nlocal_x_R={row['remote_record_target_product_total']}"
            )


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, help="N generado o N esperado con --input.")
    parser.add_argument("--input", type=Path, help="Archivo de partículas de siete columnas.")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--seed", type=int, help="Semilla de generación (por defecto: 1729).")
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--epsilon", type=float, default=0.01)
    parser.add_argument("--G", type=float, default=1.0)
    parser.add_argument("--root", type=int, default=0)
    parser.add_argument("--remote-method", choices=("tree", "flat"), default="tree")
    parser.add_argument("--remote-kernel", choices=REMOTE_KERNELS,
                        help="Kernel remoto (por defecto: precomputed con tree, baseline con flat).")
    parser.add_argument("--raw-output", default="benchmarks/results/mpi_diagnostic_raw.csv")
    parser.add_argument("--summary-output", default="benchmarks/results/mpi_diagnostic_summary.csv")
    return parser.parse_args(argv)


def main(argv=None):
    comm = MPI.COMM_WORLD
    args = _collective_args(comm, _parse_args, argv)
    try:
        run_diagnostic(
            comm, particle_count=args.particles, repetitions=args.repetitions,
            warmups=args.warmups, seed=args.seed, theta=args.theta, epsilon=args.epsilon,
            G=args.G, raw_output=args.raw_output, summary_output=args.summary_output,
            root=args.root, remote_method=args.remote_method, input_path=args.input,
            remote_kernel=args.remote_kernel,
        )
    except (OSError, TypeError, ValueError, RuntimeError, OverflowError) as error:
        if comm.Get_rank() == 0:
            print(f"Diagnóstico MPI falló: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
