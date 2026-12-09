"""Benchmarks reproducibles para Barnes-Hut secuencial y multiprocessing."""

import argparse
import csv
import hashlib
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass
from numbers import Real
from pathlib import Path

from python.multiprocessing.barnes_hut import _ParallelAccelerationPool
from python.multiprocessing.leapfrog import integrate as parallel_integrate
from python.sequential.barnes_hut import compute_accelerations
from python.sequential.leapfrog import integrate as sequential_integrate
from python.sequential.octree import Octree


MIN_PARTICLES = 20_000
MAX_PARTICLES = 200_000
QUICK_PARTICLE_COUNT = 96
DEFAULT_SIZES = (20_000, 50_000, 100_000, 200_000)
DEFAULT_PROCESS_COUNTS = (1, 2, 4, 8)
CSV_FIELDS = (
    "particle_count",
    "workload",
    "implementation",
    "processes",
    "block_size",
    "theta",
    "G",
    "epsilon",
    "dt",
    "steps",
    "seed",
    "repetitions",
    "median_seconds",
    "standard_deviation_seconds",
    "speedup",
    "parallel_efficiency",
    "pool_initialization_median_seconds",
    "acceleration_calculation_median_seconds",
    "pool_shutdown_median_seconds",
    "tree_build_median_seconds",
    "integration_total_median_seconds",
    "input_source",
    "input_path",
)
WORKER_CSV_FIELDS = (
    "particle_count", "workload", "processes_requested", "processes_effective",
    "block_size", "repetition", "evaluation", "theta", "epsilon", "G",
    "dt", "steps", "input_source", "input_path", "seed",
    "pid", "blocks", "targets", "tree_rebuilds", "tree_seconds",
    "force_seconds", "work_seconds",
)


def _finite_real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} debe ser un número real.")
    try:
        value = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{name} no se puede representar como float finito.") from error
    if not math.isfinite(value):
        raise ValueError(f"{name} debe ser finito.")
    return value


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} debe ser un entero positivo.")
    if value <= 0:
        raise ValueError(f"{name} debe ser un entero positivo.")
    return value


@dataclass(frozen=True)
class BenchmarkConfig:
    """Configuración de una corrida; theta y epsilon siempre son explícitos."""

    theta: float
    epsilon: float
    G: float = 1.0
    sizes: tuple = None
    process_counts: tuple = DEFAULT_PROCESS_COUNTS
    repetitions: int = 3
    block_size: int = 128
    seed: int = 1729
    workload: str = "both"
    dt: float = None
    steps: int = None
    quick: bool = False
    input_path: Path = None
    sequential_only: bool = False

    def validated(self):
        theta = _finite_real(self.theta, "theta")
        epsilon = _finite_real(self.epsilon, "epsilon")
        G = _finite_real(self.G, "G")
        if theta < 0:
            raise ValueError("theta debe ser no negativo.")
        if epsilon <= 0:
            raise ValueError("epsilon debe ser mayor que cero.")
        if G <= 0:
            raise ValueError("G debe ser mayor que cero.")
        if self.workload not in ("accelerations", "integration", "both"):
            raise ValueError("workload debe ser accelerations, integration o both.")
        if not isinstance(self.quick, bool):
            raise TypeError("quick debe ser booleano.")
        repetitions = _positive_int(self.repetitions, "repetitions")
        block_size = _positive_int(self.block_size, "block_size")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed debe ser un entero.")
        if self.input_path is not None and self.quick:
            raise ValueError("--input y --quick son incompatibles.")
        sizes = DEFAULT_SIZES if self.sizes is None else self.sizes
        if self.input_path is not None and self.sizes is not None and len(sizes) != 1:
            raise ValueError("--input admite un único tamaño explícito en --sizes.")
        if not sizes:
            raise ValueError("sizes no puede estar vacío.")
        for size in sizes:
            _positive_int(size, "particle_count")
            if self.input_path is None and not self.quick and not MIN_PARTICLES <= size <= MAX_PARTICLES:
                raise ValueError(
                    f"particle_count debe estar entre {MIN_PARTICLES} y {MAX_PARTICLES}."
                )
        if len(set(sizes)) != len(sizes):
            raise ValueError("sizes no puede contener valores repetidos.")
        if not self.process_counts:
            raise ValueError("process_counts no puede estar vacío.")
        for process_count in self.process_counts:
            _positive_int(process_count, "process_count")
        if len(set(self.process_counts)) != len(self.process_counts):
            raise ValueError("process_counts no puede contener valores repetidos.")
        if self.workload in ("integration", "both"):
            dt = _finite_real(self.dt, "dt")
            if dt <= 0:
                raise ValueError("dt debe ser mayor que cero.")
            _positive_int(self.steps, "steps")
        return self

    @property
    def effective_sizes(self):
        if self.quick:
            return (QUICK_PARTICLE_COUNT,)
        return DEFAULT_SIZES if self.sizes is None else self.sizes

    @property
    def effective_repetitions(self):
        return 1 if self.quick else self.repetitions


@dataclass(frozen=True)
class _Sample:
    particle_count: int
    workload: str
    implementation: str
    processes: int
    block_size: int
    repetition: int
    elapsed_seconds: float
    pool_initialization_seconds: float = None
    acceleration_calculation_seconds: float = None
    pool_shutdown_seconds: float = None
    tree_build_seconds: float = None
    integration_total_seconds: float = None


def generate_particles(particle_count, seed):
    """Genera condiciones iniciales uniformes, reproducibles y con masa 1/N."""
    particle_count = _positive_int(particle_count, "particle_count")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed debe ser un entero.")
    generator = random.Random(seed)
    positions = [
        [generator.random(), generator.random(), generator.random()]
        for _ in range(particle_count)
    ]
    velocities = [[0.0, 0.0, 0.0] for _ in range(particle_count)]
    masses = [1.0 / particle_count] * particle_count
    return positions, velocities, masses


def calculate_speedup(sequential_seconds, measured_seconds):
    sequential_seconds = _finite_real(sequential_seconds, "sequential_seconds")
    measured_seconds = _finite_real(measured_seconds, "measured_seconds")
    if sequential_seconds <= 0 or measured_seconds <= 0:
        raise ValueError("Los tiempos deben ser mayores que cero.")
    speedup = sequential_seconds / measured_seconds
    if not math.isfinite(speedup):
        raise ValueError("speedup no es representable como un float finito.")
    return speedup


def calculate_efficiency(speedup, processes):
    speedup = _finite_real(speedup, "speedup")
    processes = _positive_int(processes, "processes")
    if speedup <= 0:
        raise ValueError("speedup debe ser mayor que cero.")
    efficiency = speedup / processes
    if not math.isfinite(efficiency):
        raise ValueError("efficiency no es representable como un float finito.")
    return efficiency


def _measure_sequential_accelerations(positions, masses, theta, G, epsilon):
    started = time.perf_counter()
    tree_start = time.perf_counter()
    tree = Octree(positions, masses)
    tree_build = time.perf_counter() - tree_start
    acceleration_start = time.perf_counter()
    compute_accelerations(tree, theta, G=G, epsilon=epsilon)
    acceleration = time.perf_counter() - acceleration_start
    return time.perf_counter() - started, tree_build, acceleration


def _measure_parallel_accelerations(
    positions, masses, processes, block_size, theta, G, epsilon, *, diagnostics=None
):
    started = time.perf_counter()
    pool = _ParallelAccelerationPool(
        len(positions), processes, block_size, theta, G, epsilon, diagnostics=diagnostics
    )
    initialized = time.perf_counter()
    try:
        pool.compute(positions, masses)
        calculated = time.perf_counter()
    except BaseException:
        pool.close(terminate=True)
        raise
    pool.close()
    closed = time.perf_counter()
    return (
        closed - started,
        initialized - started,
        calculated - initialized,
        closed - calculated,
    )


def _aggregate(samples, config):
    by_case = {}
    for sample in samples:
        key = (
            sample.particle_count,
            sample.workload,
            sample.implementation,
            sample.processes,
            sample.block_size,
        )
        by_case.setdefault(key, []).append(sample)

    sequential_medians = {}
    for (particle_count, workload, implementation, _, _), case_samples in by_case.items():
        if implementation == "sequential":
            sequential_medians[(particle_count, workload)] = statistics.median(
                sample.elapsed_seconds for sample in case_samples
            )

    rows = []
    for key in sorted(by_case):
        particle_count, workload, implementation, processes, block_size = key
        case_samples = by_case[key]
        elapsed_values = [sample.elapsed_seconds for sample in case_samples]
        median_seconds = statistics.median(elapsed_values)
        stddev = statistics.stdev(elapsed_values) if len(elapsed_values) > 1 else None
        speedup = calculate_speedup(
            sequential_medians[(particle_count, workload)], median_seconds
        )
        efficiency = (
            None if implementation == "sequential"
            else calculate_efficiency(speedup, processes)
        )

        def phase_median(attribute):
            values = [getattr(sample, attribute) for sample in case_samples]
            values = [value for value in values if value is not None]
            return statistics.median(values) if values else None

        rows.append({
            "particle_count": particle_count,
            "workload": workload,
            "implementation": implementation,
            "processes": processes,
            "block_size": block_size if implementation == "multiprocessing" else None,
            "theta": config.theta,
            "G": config.G,
            "epsilon": config.epsilon,
            "dt": config.dt if workload == "integration" else None,
            "steps": config.steps if workload == "integration" else None,
            "seed": config.seed if config.input_path is None else None,
            "repetitions": len(case_samples),
            "median_seconds": median_seconds,
            "standard_deviation_seconds": stddev,
            "speedup": speedup,
            "parallel_efficiency": efficiency,
            "pool_initialization_median_seconds": phase_median("pool_initialization_seconds"),
            "acceleration_calculation_median_seconds": phase_median("acceleration_calculation_seconds"),
            "pool_shutdown_median_seconds": phase_median("pool_shutdown_seconds"),
            "tree_build_median_seconds": phase_median("tree_build_seconds"),
            "integration_total_median_seconds": phase_median("integration_total_seconds"),
            "input_source": "generated" if config.input_path is None else "file",
            "input_path": config.input_path,
        })
    return rows


def _worker_callback(rows, config, particle_count, workload, processes, repetition):
    if rows is None:
        return {}
    metadata = {
        "particle_count": particle_count,
        "workload": workload,
        "processes_requested": processes,
        "block_size": config.block_size,
        "repetition": repetition + 1,
        "theta": config.theta,
        "epsilon": config.epsilon,
        "G": config.G,
        "dt": config.dt if workload == "integration" else None,
        "steps": config.steps if workload == "integration" else None,
        "input_source": "generated" if config.input_path is None else "file",
        "input_path": config.input_path,
        "seed": config.seed if config.input_path is None else None,
    }

    def record(evaluation, metrics):
        rows.extend({
            **metadata, "evaluation": evaluation, "processes_effective": len(metrics),
            **asdict(worker),
        } for worker in metrics)

    return {"diagnostics": record}


def run_benchmarks(config, *, worker_rows=None):
    """Ejecuta pruebas agregadas; las entradas físicas son iguales por caso."""
    config.validated()
    if worker_rows is not None and config.sequential_only:
        raise ValueError("El diagnóstico por trabajador requiere multiprocessing.")
    samples = []
    repetitions = config.effective_repetitions
    process_counts = () if config.sequential_only else config.process_counts

    if config.input_path is None:
        states = (generate_particles(size, config.seed) for size in config.effective_sizes)
    else:
        # The BHIC exporter already imports generate_particles from this module.
        from python.sequential.initial_conditions import load_initial_conditions

        try:
            state = load_initial_conditions(config.input_path)
        except (OSError, ValueError) as error:
            raise ValueError(f"No se pudo cargar --input {config.input_path}: {error}") from error
        actual_count = len(state[0])
        if config.sizes is not None and config.sizes[0] != actual_count:
            raise ValueError(
                f"--sizes indica {config.sizes[0]}, pero --input contiene {actual_count} partículas."
            )
        states = (state,)

    for positions, velocities, masses in states:
        particle_count = len(positions)
        if config.workload in ("accelerations", "both"):
            for repetition in range(repetitions):
                elapsed, tree_build, acceleration = _measure_sequential_accelerations(
                    positions, masses, config.theta, config.G, config.epsilon
                )
                samples.append(_Sample(
                    particle_count, "accelerations", "sequential", 1, None,
                    repetition + 1, elapsed, acceleration_calculation_seconds=acceleration,
                    tree_build_seconds=tree_build,
                ))
                for processes in process_counts:
                    diagnostic = _worker_callback(
                        worker_rows, config, particle_count, "accelerations", processes, repetition,
                    )
                    elapsed, initialized, calculated, closed = _measure_parallel_accelerations(
                        positions, masses, processes, config.block_size,
                        config.theta, config.G, config.epsilon, **diagnostic,
                    )
                    samples.append(_Sample(
                        particle_count, "accelerations", "multiprocessing", processes,
                        config.block_size, repetition + 1, elapsed,
                        pool_initialization_seconds=initialized,
                        acceleration_calculation_seconds=calculated,
                        pool_shutdown_seconds=closed,
                    ))

        if config.workload in ("integration", "both"):
            for repetition in range(repetitions):
                started = time.perf_counter()
                sequential_integrate(
                    positions, velocities, masses, config.dt, config.steps,
                    "barnes_hut", theta=config.theta, epsilon=config.epsilon, G=config.G,
                )
                elapsed = time.perf_counter() - started
                samples.append(_Sample(
                    particle_count, "integration", "sequential", 1, None,
                    repetition + 1, elapsed, integration_total_seconds=elapsed,
                ))
                for processes in process_counts:
                    diagnostic = _worker_callback(
                        worker_rows, config, particle_count, "integration", processes, repetition,
                    )
                    started = time.perf_counter()
                    parallel_integrate(
                        positions, velocities, masses, config.dt, config.steps,
                        processes, config.theta, config.epsilon, config.block_size, config.G,
                        **diagnostic,
                    )
                    elapsed = time.perf_counter() - started
                    samples.append(_Sample(
                        particle_count, "integration", "multiprocessing", processes,
                        config.block_size, repetition + 1, elapsed,
                        integration_total_seconds=elapsed,
                    ))
    return _aggregate(samples, config)


def write_csv(rows, output_path, *, overwrite=True, fields=CSV_FIELDS):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w" if overwrite else "x", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def format_summary(rows):
    headers = ("N", "workload", "implementation", "P", "median(s)", "stddev(s)", "speedup", "efficiency")
    values = [headers]
    for row in rows:
        values.append((
            row["particle_count"],
            row["workload"],
            row["implementation"],
            row["processes"],
            f"{row['median_seconds']:.6f}",
            "" if row["standard_deviation_seconds"] is None else f"{row['standard_deviation_seconds']:.6f}",
            f"{row['speedup']:.3f}",
            "" if row["parallel_efficiency"] is None else f"{row['parallel_efficiency']:.3f}",
        ))
    widths = [max(len(str(row[index])) for row in values) for index in range(len(headers))]
    return "\n".join("  ".join(str(value).ljust(widths[index]) for index, value in enumerate(row)) for row in values)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Usa un caso pequeño de smoke test (N=96, una repetición).")
    parser.add_argument("--workload", choices=("accelerations", "integration", "both"), default="both")
    parser.add_argument("--sizes", nargs="+", type=int, help="Tamaños generados o N esperado con --input.")
    parser.add_argument("--input", type=Path, help="Archivo de partículas de siete columnas.")
    implementations = parser.add_mutually_exclusive_group()
    implementations.add_argument("--processes", nargs="+", type=int, default=DEFAULT_PROCESS_COUNTS)
    implementations.add_argument("--sequential-only", action="store_true",
                                 help="Ejecuta únicamente la referencia secuencial.")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--seed", type=int, help="Semilla de generación (por defecto: 1729).")
    parser.add_argument("--theta", type=float, required=True)
    parser.add_argument("--epsilon", type=float, required=True)
    parser.add_argument("--G", type=float, default=1.0)
    parser.add_argument("--dt", type=float)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--output", required=True, help="Ruta de salida para el CSV agregado.")
    parser.add_argument("--worker-output", type=Path,
                        help="CSV nuevo de diagnóstico por trabajador y evaluación de fuerzas.")
    args = parser.parse_args(argv)
    if args.input is not None and args.seed is not None:
        parser.error("--seed solo se usa para generación interna.")
    if args.worker_output is not None and args.sequential_only:
        parser.error("--worker-output requiere multiprocessing.")
    if args.workload in ("integration", "both") and (args.dt is None or args.steps is None):
        parser.error("--dt y --steps son obligatorios para integration o both.")
    return args


def main(argv=None):
    args = _parse_args(argv)
    config = BenchmarkConfig(
        theta=args.theta,
        epsilon=args.epsilon,
        G=args.G,
        sizes=tuple(args.sizes) if args.sizes is not None else None,
        process_counts=tuple(args.processes),
        repetitions=args.repetitions,
        block_size=args.block_size,
        seed=1729 if args.seed is None else args.seed,
        workload=args.workload,
        dt=args.dt,
        steps=args.steps,
        quick=args.quick,
        input_path=args.input,
        sequential_only=args.sequential_only,
    )
    worker_rows = [] if args.worker_output is not None else None
    try:
        if worker_rows is not None:
            if args.worker_output.resolve() == Path(args.output).resolve():
                raise ValueError("--worker-output y --output requieren rutas distintas.")
            if args.worker_output.exists() or args.worker_output.is_symlink():
                raise ValueError(f"--worker-output ya existe: {args.worker_output}")
        if (args.input is not None or worker_rows is not None) and Path(args.output).exists():
            raise ValueError(f"--output ya existe: {args.output}")
        rows = run_benchmarks(config, worker_rows=worker_rows)
    except (TypeError, ValueError) as error:
        raise SystemExit(f"Configuración inválida: {error}") from error
    try:
        output_path = write_csv(
            rows, args.output, overwrite=args.input is None and worker_rows is None,
        )
        if worker_rows is not None:
            worker_path = write_csv(worker_rows, args.worker_output, overwrite=False,
                                    fields=WORKER_CSV_FIELDS)
            print(f"CSV por trabajador: {worker_path}")
    except OSError as error:
        raise SystemExit(f"No se pudo escribir --output: {error}") from error
    print(format_summary(rows))
    print(f"\nCSV: {output_path}")


if __name__ == "__main__":
    main()
