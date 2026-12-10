"""Benchmark MPI reproducible para aceleraciones y Leapfrog Barnes-Hut.

Ejecutar con ``mpirun`` desde la raíz del repositorio. El cronómetro empieza
después de una barrera y excluye el lanzamiento/cierre de procesos por mpirun.
La generación o lectura se hace solo en root y antes del intervalo medido.
"""

import argparse
import csv
import ctypes
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import math
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path

from mpi4py import MPI

from benchmarks.runner import generate_particles
from mpi.accelerations import compute_local_accelerations
from mpi.remote_octree import REMOTE_KERNELS, resolve_remote_kernel
from mpi.leapfrog import integrate as mpi_integrate
from mpi.octree import LocalOctree
from mpi.partition import distribute_particles
from python.sequential.initial_conditions import load_initial_conditions


DEFAULT_SIZES = (20_000, 50_000, 100_000, 200_000)
DEFAULT_WORKLOADS = ("accelerations", "integration")
RAW_FIELDS = (
    "workload", "N", "processes", "repetition", "rank", "rank_seconds",
    "max_seconds", "local_particle_count", "validated_global_id_count",
    "theta", "epsilon", "G", "seed", "dt", "steps", "python_version",
    "mpi_version", "os", "timestamp_utc", "cpu_architecture",
    "processor_identifier", "physical_cores", "logical_cores",
    "total_memory_bytes", "input_source", "input_path", "remote_kernel",
)
SUMMARY_FIELDS = (
    "workload", "N", "processes", "warmups", "repetitions",
    "median_max_seconds", "stdev_max_seconds", "sequential_reference_seconds",
    "speedup", "parallel_efficiency", "theta", "epsilon", "G", "seed",
    "dt", "steps", "python_version", "mpi_version", "os", "timestamp_utc",
    "cpu_architecture", "processor_identifier", "physical_cores",
    "logical_cores", "total_memory_bytes", "input_source", "input_path", "remote_kernel",
)


@dataclass(frozen=True)
class MPIBenchmarkConfig:
    """Parámetros de una ejecución; P procede del comunicador MPI real."""

    sizes: tuple = None
    workloads: tuple = DEFAULT_WORKLOADS
    repetitions: int = 5
    warmups: int = 1
    seed: int = 1729
    G: float = 1.0
    theta: float = 0.5
    epsilon: float = 0.01
    dt: float = 0.01
    steps: int = 100
    root: int = 0
    input_path: Path = None
    remote_kernel: str | None = None

    def __post_init__(self):
        if self.sizes is None and self.input_path is None:
            object.__setattr__(self, "sizes", DEFAULT_SIZES)
        if self.remote_kernel is None:
            object.__setattr__(self, "remote_kernel", resolve_remote_kernel(None))

    def validated(self, process_count):
        resolve_remote_kernel(self.remote_kernel)
        sizes = () if self.sizes is None else self.sizes
        if (self.sizes is not None and not sizes) or any(
            isinstance(size, bool) or not isinstance(size, int) or size <= 0
            for size in sizes
        ):
            raise ValueError("sizes debe contener enteros positivos.")
        if self.input_path is not None and len(sizes) > 1:
            raise ValueError("--input admite un único tamaño explícito en --sizes.")
        if len(set(sizes)) != len(sizes):
            raise ValueError("sizes no puede contener duplicados.")
        if not self.workloads or any(
            workload not in ("accelerations", "integration")
            for workload in self.workloads
        ):
            raise ValueError("workloads solo admite accelerations e integration.")
        if len(set(self.workloads)) != len(self.workloads):
            raise ValueError("workloads no puede contener duplicados.")
        for name, value in (("repetitions", self.repetitions), ("steps", self.steps)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} debe ser un entero positivo.")
        if isinstance(self.warmups, bool) or not isinstance(self.warmups, int) or self.warmups < 0:
            raise ValueError("warmups debe ser un entero no negativo.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed debe ser un entero.")
        for name, value in (("theta", self.theta), ("epsilon", self.epsilon),
                            ("G", self.G), ("dt", self.dt)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} debe ser numérico.")
            if not math.isfinite(value):
                raise ValueError(f"{name} debe ser finito.")
        if self.theta < 0 or self.epsilon <= 0 or self.G <= 0 or self.dt <= 0:
            raise ValueError("theta debe ser no negativo y epsilon, G y dt positivos.")
        if isinstance(self.root, bool) or not isinstance(self.root, int) or not 0 <= self.root < process_count:
            raise ValueError("root debe ser un rango MPI válido.")
        return self


def _sync_error(comm, error, context):
    report = None if error is None else (type(error).__name__, str(error))
    reports = comm.allgather(report)
    for rank, item in enumerate(reports):
        if item is not None:
            name, message = item
            error_type = {"TypeError": TypeError, "ValueError": ValueError,
                          "OverflowError": OverflowError}.get(name, RuntimeError)
            raise error_type(f"{context}, rango {rank}: {message}")


def _config_signature(config):
    return (config.sizes, config.workloads, config.repetitions, config.warmups,
            config.seed, config.G, config.theta, config.epsilon, config.dt,
            config.steps, config.root, config.input_path, config.remote_kernel)


def _reference_source_matches(row, config):
    if config.input_path is None:
        return (row.get("input_source") in (None, "", "generated")
                and row.get("seed") not in (None, "")
                and int(row["seed"]) == config.seed)
    return (row.get("input_source") == "file"
            and row.get("seed") == ""
            and bool(row.get("input_path"))
            and Path(row["input_path"]).resolve() == Path(config.input_path).resolve())


def _load_sequential_reference(path, config):
    """Carga medianas secuenciales solo si los CSV coinciden en parámetros."""
    if path is None:
        return None
    reference = None
    error = None
    try:
        with Path(path).open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        reference = {}
        for size in config.sizes:
            for workload in config.workloads:
                candidates = [row for row in rows
                              if row.get("implementation") == "sequential"
                              and row.get("workload") == workload
                              and int(row["particle_count"]) == size]
                candidates = [row for row in candidates
                              if _reference_source_matches(row, config)
                              and float(row["theta"]) == config.theta
                              and float(row["epsilon"]) == config.epsilon
                              and float(row["G"]) == config.G
                              and (workload != "integration"
                                   or (float(row["dt"]) == config.dt
                                       and int(row["steps"]) == config.steps))]
                if not candidates:
                    raise ValueError(
                        f"El CSV no tiene baseline secuencial compatible para N={size}, {workload}."
                    )
                if len(candidates) != 1:
                    raise ValueError(
                        f"El CSV tiene {len(candidates)} referencias secuenciales compatibles "
                        f"y ambiguas para N={size}, {workload}; se requiere exactamente una."
                    )
                reference[(size, workload)] = float(candidates[0]["median_seconds"])
                if not math.isfinite(reference[(size, workload)]) or reference[(size, workload)] <= 0:
                    raise ValueError("El baseline secuencial debe ser positivo y finito.")
    except Exception as caught:
        reference = None
        error = (type(caught).__name__, str(caught))
    # This helper is called on root only; the caller broadcasts this pair.
    return reference, error


def _verify_ids(comm, indices, local_count, global_count, root):
    local_error = None
    if len(indices) != local_count or len(set(indices)) != len(indices):
        local_error = ValueError("IDs locales duplicados o desalineados con el bloque.")
    _sync_error(comm, local_error, "validación local de IDs")
    id_parts = comm.gather(tuple(indices), root=root)
    error = None
    verified_count = None
    if comm.Get_rank() == root:
        all_ids = [global_id for part in id_parts for global_id in part]
        if len(all_ids) != global_count or sorted(all_ids) != list(range(global_count)):
            error = "Los IDs reunidos no forman exactamente el rango global esperado."
        else:
            verified_count = len(all_ids)
    error, verified_count = comm.bcast((error, verified_count), root=root)
    if error is not None:
        raise ValueError(error)
    return verified_count


def _run_accelerations(comm, positions, velocities, masses, config):
    local_block = distribute_particles(
        comm, positions, velocities, masses, root=config.root
    )
    if config.input_path is None:
        tree = LocalOctree(local_block)
    else:
        # External masses and bounds can fail octree construction on one rank.
        error = None
        tree = None
        try:
            tree = LocalOctree(local_block)
        except Exception as caught:
            error = caught
        _sync_error(comm, error, "construcción inicial del octree local")
    result = compute_local_accelerations(
        comm, tree, config.theta, G=config.G, epsilon=config.epsilon,
        remote_kernel=config.remote_kernel,
    )
    return result.indices, len(result.indices), result.accelerations


def _run_integration(comm, positions, velocities, masses, config):
    result = mpi_integrate(
        comm, positions, velocities, masses, dt=config.dt, steps=config.steps,
        theta=config.theta, G=config.G, epsilon=config.epsilon, root=config.root,
        remote_kernel=config.remote_kernel,
    )
    return result.indices, len(result.indices), result


def _sysctl_value(name):
    try:
        result = subprocess.run(
            ("sysctl", "-n", name), check=True, capture_output=True,
            text=True, timeout=2,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _linux_cpu_metadata():
    processor = ""
    core_ids = set()
    try:
        with Path("/proc/cpuinfo").open(encoding="utf-8") as stream:
            package_id = 0
            core_id = None
            for line in stream:
                if not line.strip():
                    if core_id is not None:
                        core_ids.add((package_id, core_id))
                    package_id = 0
                    core_id = None
                    continue
                key, separator, value = line.partition(":")
                if not separator:
                    continue
                key = key.strip().lower()
                value = value.strip()
                if key in ("model name", "hardware") and not processor:
                    processor = value
                elif key == "physical id":
                    try:
                        package_id = int(value)
                    except ValueError:
                        pass
                elif key == "core id":
                    try:
                        core_id = int(value)
                    except ValueError:
                        pass
            if core_id is not None:
                core_ids.add((package_id, core_id))
    except OSError:
        pass
    return processor, len(core_ids) if core_ids else ""


def _physical_memory_bytes():
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(page_size, int) and pages > 0 and page_size > 0:
                return pages * page_size
        except (OSError, ValueError, TypeError):
            pass
    if sys.platform == "win32":
        try:
            from ctypes import wintypes

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = (
                    ("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                )

            status = MemoryStatusEx()
            status.dwLength = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys)
        except (AttributeError, OSError, TypeError):
            pass
    return ""


def _hardware_metadata():
    """Consulta recursos del sistema; valores ausentes se dejan vacíos."""
    architecture = platform.machine() or ""
    processor = platform.processor() or platform.uname().processor or ""
    generic_processor_ids = {"arm", "arm64", "aarch64", "x86_64", "amd64", "i386", "i686"}
    if processor.strip().lower() in generic_processor_ids | {architecture.lower()}:
        processor = ""
    physical_cores = ""
    if sys.platform == "darwin":
        processor = _sysctl_value("machdep.cpu.brand_string") or processor
        value = _sysctl_value("hw.physicalcpu")
        if value.isdigit() and int(value) > 0:
            physical_cores = int(value)
        logical_value = _sysctl_value("hw.logicalcpu")
    elif sys.platform.startswith("linux"):
        linux_processor, linux_physical_cores = _linux_cpu_metadata()
        processor = linux_processor or processor
        physical_cores = linux_physical_cores
        logical_value = ""
    else:
        logical_value = ""

    if isinstance(physical_cores, str) and not physical_cores:
        physical_cores = ""
    logical_cores = int(logical_value) if logical_value.isdigit() and int(logical_value) > 0 else os.cpu_count()
    if not isinstance(logical_cores, int) or logical_cores <= 0:
        logical_cores = ""
    return {
        "cpu_architecture": architecture,
        "processor_identifier": processor,
        "physical_cores": physical_cores,
        "logical_cores": logical_cores,
        "total_memory_bytes": _physical_memory_bytes(),
    }


def _metadata(comm, config, timestamp):
    if comm.Get_rank() == config.root:
        values = {
            "python_version": platform.python_version(),
            "mpi_version": MPI.Get_library_version().replace("\x00", "").strip(),
            "os": platform.platform(),
            "timestamp_utc": timestamp,
            **_hardware_metadata(),
        }
    else:
        values = None
    return comm.bcast(values, root=config.root)


def run_mpi_benchmarks(comm, config, sequential_reference_csv=None):
    """Ejecuta cargas MPI; solo root recibe filas listas para persistir.

    En cada repetición hay una barrera previa. Cada rango cronometra con
    ``MPI.Wtime`` únicamente la operación medida; el tiempo reportado es el
    máximo de esos tiempos locales. La creación de procesos por ``mpirun`` y
    la generación de partículas ocurren fuera del intervalo.
    """
    process_count = comm.Get_size()
    rank = comm.Get_rank()
    error = None
    try:
        config.validated(process_count)
    except Exception as caught:
        error = caught
    _sync_error(comm, error, "validación de configuración")
    signatures = comm.allgather(_config_signature(config))
    if any(signature != signatures[0] for signature in signatures):
        raise ValueError("Todos los rangos deben usar la misma configuración MPI.")

    external_state = None
    if config.input_path is not None:
        file_count = None
        error = None
        if rank == config.root:
            try:
                external_state = load_initial_conditions(config.input_path)
                file_count = len(external_state[0])
                if config.sizes is not None and config.sizes[0] != file_count:
                    raise ValueError(
                        f"--sizes indica {config.sizes[0]}, pero --input contiene "
                        f"{file_count} partículas."
                    )
            except Exception as caught:
                error = ValueError(f"No se pudo cargar --input {config.input_path}: {caught}")
        _sync_error(comm, error, "carga de condiciones iniciales")
        file_count = comm.bcast(file_count, root=config.root)
        config = replace(config, sizes=(file_count,))

    reference = None
    reference_error = None
    if rank == config.root and sequential_reference_csv is not None:
        reference, reference_error = _load_sequential_reference(
            sequential_reference_csv, config
        )
    reference, reference_error = comm.bcast(
        (reference, reference_error), root=config.root
    )
    if reference_error is not None:
        name, message = reference_error
        error_type = ValueError if name in ("ValueError", "KeyError") else RuntimeError
        raise error_type(f"Baseline secuencial inválido ({name}): {message}")

    timestamp = None
    if rank == config.root:
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    timestamp = comm.bcast(timestamp, root=config.root)
    metadata = _metadata(
        comm, config, timestamp
    )
    metadata.update({
        "input_source": "generated" if config.input_path is None else "file",
        "input_path": "" if config.input_path is None else str(config.input_path),
        "remote_kernel": config.remote_kernel,
    })
    seed = config.seed if config.input_path is None else ""

    raw_rows = []
    summaries = []
    for size in config.sizes:
        input_state = external_state
        if config.input_path is None:
            generation_error = None
            if rank == config.root:
                try:
                    input_state = generate_particles(size, config.seed)
                except Exception as caught:
                    generation_error = caught
            _sync_error(comm, generation_error, f"generación de N={size}")
        positions, velocities, masses = input_state if input_state is not None else (None, None, None)

        for workload in config.workloads:
            operation = _run_accelerations if workload == "accelerations" else _run_integration
            max_times = []
            for repetition in range(-config.warmups, config.repetitions):
                comm.Barrier()
                started = MPI.Wtime()
                local_ids, local_count, local_result = operation(
                    comm, positions, velocities, masses, config
                )
                elapsed = MPI.Wtime() - started

                local_error = None
                try:
                    if workload == "accelerations":
                        if len(local_ids) != len(local_result):
                            raise ValueError("El número de aceleraciones no coincide con los IDs.")
                        if any(not math.isfinite(value) for vector in local_result for value in vector):
                            raise ValueError("El cálculo produjo aceleraciones no finitas.")
                    elif not (len(local_result.indices) == len(local_result.positions)
                              == len(local_result.velocities) == len(local_result.masses)):
                        raise ValueError("Las estructuras del ParticleBlock final tienen longitudes distintas.")
                    elif any(not math.isfinite(value)
                             for state in (local_result.positions, local_result.velocities)
                             for vector in state for value in vector):
                        raise ValueError("El estado final contiene valores no finitos.")
                except Exception as caught:
                    local_error = caught
                _sync_error(comm, local_error, "validación posterior a la medición")
                gathered = comm.gather((elapsed, local_count), root=config.root)
                verified_count = _verify_ids(
                    comm, local_ids, local_count, size, config.root
                )
                if rank == config.root:
                    rank_times = [sample[0] for sample in gathered]
                    max_seconds = max(rank_times)
                    if repetition >= 0:
                        max_times.append(max_seconds)
                        for process_rank, (rank_seconds, local_particle_count) in enumerate(gathered):
                            raw_rows.append({
                                "workload": workload,
                                "N": size,
                                "processes": process_count,
                                "repetition": repetition + 1,
                                "rank": process_rank,
                                "rank_seconds": rank_seconds,
                                "max_seconds": max_seconds,
                                "local_particle_count": local_particle_count,
                                "validated_global_id_count": verified_count,
                                "theta": config.theta,
                                "epsilon": config.epsilon,
                                "G": config.G,
                                "seed": seed,
                                "dt": config.dt if workload == "integration" else "",
                                "steps": config.steps if workload == "integration" else "",
                                **metadata,
                            })
            if rank == config.root:
                baseline = None if reference is None else reference[(size, workload)]
                median_seconds = statistics.median(max_times)
                speedup = None if baseline is None else baseline / median_seconds
                efficiency = None if speedup is None else speedup / process_count
                summaries.append({
                    "workload": workload,
                    "N": size,
                    "processes": process_count,
                    "warmups": config.warmups,
                    "repetitions": config.repetitions,
                    "median_max_seconds": median_seconds,
                    "stdev_max_seconds": (
                        statistics.stdev(max_times) if len(max_times) > 1 else ""
                    ),
                    "sequential_reference_seconds": "" if baseline is None else baseline,
                    "speedup": "" if speedup is None else speedup,
                    "parallel_efficiency": "" if efficiency is None else efficiency,
                    "theta": config.theta,
                    "epsilon": config.epsilon,
                    "G": config.G,
                    "seed": seed,
                    "dt": config.dt if workload == "integration" else "",
                    "steps": config.steps if workload == "integration" else "",
                    **metadata,
                })
    return (raw_rows, summaries) if rank == config.root else None


def _output_paths(raw_path, summary_path):
    outputs = (Path(raw_path), Path(summary_path))
    if outputs[0].resolve() == outputs[1].resolve():
        raise ValueError("Los CSV crudo y resumen deben usar rutas distintas.")
    if any(output.exists() for output in outputs):
        raise FileExistsError("Los archivos de salida ya existen; no se sobrescriben.")
    return outputs


def write_results(result, raw_path, summary_path):
    """Escribe dos CSV nuevos: tiempos por rango/repetición y resumen."""
    if result is None:
        raise ValueError("Solo el rango raíz puede escribir resultados MPI.")
    raw_rows, summaries = result
    outputs = _output_paths(raw_path, summary_path)
    for output, fields, rows in ((outputs[0], RAW_FIELDS, raw_rows),
                                 (outputs[1], SUMMARY_FIELDS, summaries)):
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return Path(raw_path), Path(summary_path)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=("accelerations", "integration", "both"), default="both")
    parser.add_argument("--sizes", nargs="+", type=int, help="Tamaños generados o N esperado con --input.")
    parser.add_argument("--input", type=Path, help="Archivo de partículas de siete columnas.")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--seed", type=int, help="Semilla de generación (por defecto: 1729).")
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--epsilon", type=float, default=0.01)
    parser.add_argument("--G", type=float, default=1.0)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--root", type=int, default=0)
    parser.add_argument("--sequential-csv")
    parser.add_argument("--remote-kernel", choices=REMOTE_KERNELS,
                        help="Kernel remoto (por defecto: precomputed con tree).")
    parser.add_argument("--raw-output", required=True)
    parser.add_argument("--summary-output", required=True)
    args = parser.parse_args(argv)
    if args.input is not None and args.seed is not None:
        parser.error("--seed solo se usa para generación interna.")
    workloads = ("accelerations", "integration") if args.workload == "both" else (args.workload,)
    return MPIBenchmarkConfig(
        sizes=tuple(args.sizes) if args.sizes is not None else None, workloads=workloads,
        repetitions=args.repetitions, warmups=args.warmups,
        seed=1729 if args.seed is None else args.seed,
        G=args.G, theta=args.theta, epsilon=args.epsilon, dt=args.dt,
        steps=args.steps, root=args.root, input_path=args.input,
        remote_kernel=args.remote_kernel,
    ), args


def main(argv=None):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    parsed = None
    exit_code = None
    if rank == 0:
        try:
            parsed = _parse_args(argv)
        except SystemExit as error:
            exit_code = error.code
    parsed, exit_code = comm.bcast((parsed, exit_code), root=0)
    if exit_code is not None:
        raise SystemExit(exit_code)
    config, args = parsed
    try:
        error = None
        if rank == config.root:
            try:
                _output_paths(args.raw_output, args.summary_output)
            except (OSError, ValueError, RuntimeError) as caught:
                error = caught
        _sync_error(comm, error, "validación de salidas")
        result = run_mpi_benchmarks(comm, config, sequential_reference_csv=args.sequential_csv)
        error = None
        if rank == config.root:
            try:
                raw_path, summary_path = write_results(result, args.raw_output, args.summary_output)
            except (OSError, ValueError, RuntimeError) as caught:
                error = caught
        _sync_error(comm, error, "escritura de resultados")
        if rank == config.root:
            print(f"CSV crudo MPI: {raw_path}")
            print(f"Resumen MPI: {summary_path}")
    except (OSError, TypeError, ValueError, RuntimeError, OverflowError) as error:
        if rank == 0:
            print(f"Benchmark MPI falló: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
