"""Mide errores de fuerza y deriva energética sin instrumentar benchmarks."""

import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from benchmarks.convergence import validate_time_cases
from benchmarks.runner import generate_particles
from benchmarks.validation import calculate_energy, maximum_relative_energy_deviation, relative_error
from python.multiprocessing.barnes_hut import compute_accelerations as parallel_accelerations
from python.multiprocessing.leapfrog import integrate as parallel_integrate
from python.sequential.barnes_hut import compute_accelerations as sequential_accelerations
from python.sequential.direct_force import compute_accelerations as direct_accelerations
from python.sequential.initial_conditions import load_initial_conditions
from python.sequential.leapfrog import integrate
from python.sequential.octree import Octree


ROOT = Path(__file__).resolve().parents[1]
C_VALIDATOR = ROOT / "build" / "bh_cross_validation"
BACKENDS = ("direct", "sequential", "multiprocessing", "mpi", "openmp")
BLOCK_SIZE = 128


@dataclass(frozen=True)
class ValidationConfig:
    mode: str
    backend: str
    G: float
    theta: float
    epsilon: float
    workers: int = 1
    dt: float = None
    steps: int = None
    energy_every: int = None


def _particle_rows(state):
    for position, velocity, mass in zip(*state, strict=True):
        yield " ".join(format(value, ".17g") for value in (*position, *velocity, mass)) + "\n"


def _vectors_by_id(pairs, count):
    ordered = sorted(pairs)
    if [particle_id for particle_id, _ in ordered] != list(range(count)):
        raise ValueError("Los IDs deben ser una permutación completa del estado de entrada.")
    vectors = [vector for _, vector in ordered]
    if any(len(vector) != 3 or not all(map(math.isfinite, vector)) for vector in vectors):
        raise ValueError("El resultado contiene vectores inválidos o no finitos.")
    return vectors


def _checked_state(state, source):
    if tuple(state[2]) != tuple(source[2]):
        raise ValueError("La integración cambió las masas o el número de partículas.")
    for vectors in state[:2]:
        _vectors_by_id(enumerate(vectors), len(source[2]))
    return state


def force_metrics(reference, actual):
    differences = [
        tuple(value - expected for expected, value in zip(ref_vector, actual_vector, strict=True))
        for ref_vector, actual_vector in zip(reference, actual, strict=True)
    ]
    maximum_component = max(abs(component) for vector in differences for component in vector)
    maximum_vector = max(math.hypot(*vector) for vector in differences)
    if not math.isfinite(maximum_vector):
        raise ValueError("El error absoluto de aceleración no cabe en un float finito.")
    individual = [
        relative_error([ref_vector], [actual_vector])
        for ref_vector, actual_vector in zip(reference, actual, strict=True)
    ]
    defined = [value for value in individual if value is not None]
    return {
        "relative_l2_fraction": relative_error(reference, actual),
        "max_absolute_component": maximum_component,
        "max_absolute_vector_norm": maximum_vector,
        "mean_individual_relative_fraction": math.fsum(value / len(defined) for value in defined)
        if defined else None,
        "max_individual_relative_fraction": max(defined, default=None),
        "undefined_individual_relative_count": len(individual) - len(defined),
    }


def energy_rows(samples, config):
    expected = list(range(0, config.steps, config.energy_every)) + [config.steps]
    if [step for step, *_ in samples] != expected:
        raise ValueError(f"Los pasos de muestreo deben ser {expected}.")
    if any(not all(map(math.isfinite, sample[1:])) for sample in samples):
        raise ValueError("La trayectoria contiene energías no finitas.")
    totals = [sample[3] for sample in samples]
    initial = totals[0]
    differences = [abs(value - initial) for value in totals]
    if not all(map(math.isfinite, differences)):
        raise ValueError("La deriva absoluta no cabe en un float finito.")
    maximum = maximum_relative_energy_deviation(totals)
    final = maximum_relative_energy_deviation([initial, totals[-1]])
    return [{
        "step": step, "physical_time": step * config.dt,
        "kinetic": kinetic, "potential": potential, "total": total, "total_initial": initial,
        "absolute_drift": difference,
        "relative_drift_fraction": maximum_relative_energy_deviation([initial, total]),
        "max_observed_relative_drift_fraction": maximum,
        "final_relative_drift_fraction": final,
    } for (step, kinetic, potential, total), difference in zip(samples, differences, strict=True)]


def _energy_sample(step, state, config):
    return (step, *calculate_energy(*state, G=config.G, epsilon=config.epsilon))


def _python_result(state, config, *, observe):
    positions, velocities, masses = state
    if config.mode == "forces":
        if config.backend == "direct":
            values = direct_accelerations(positions, masses, G=config.G, epsilon=config.epsilon)
        elif config.backend == "sequential":
            values = sequential_accelerations(Octree(positions, masses), config.theta,
                                              G=config.G, epsilon=config.epsilon)
        else:
            values = parallel_accelerations(positions, masses, config.workers, config.theta,
                                            config.G, config.epsilon, BLOCK_SIZE)
        return list(enumerate(values))

    samples = [_energy_sample(0, state, config)] if observe else []

    def observer(step, points, speeds, weights):
        if step % config.energy_every == 0 or step == config.steps:
            current = _checked_state((points, speeds, weights), state)
            samples.append(_energy_sample(step, current, config))

    callback = observer if observe else None
    if config.backend == "multiprocessing":
        final = parallel_integrate(*state, config.dt, config.steps, config.workers, config.theta,
                                   config.epsilon, BLOCK_SIZE, config.G, observer=callback)
    else:
        method = "direct" if config.backend == "direct" else "barnes_hut"
        final = integrate(*state, config.dt, config.steps, method, G=config.G, epsilon=config.epsilon,
                          theta=config.theta, observer=callback)
    return samples, (*final, masses)


def _mpi_worker(path, config, observe=True):
    from mpi4py import MPI
    from mpi.accelerations import compute_local_accelerations
    from mpi.leapfrog import _sync_error, integrate as mpi_integrate
    from mpi.octree import LocalOctree
    from mpi.partition import distribute_particles, gather_particles

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    state = (None, None, None)
    samples = []
    error = None
    if rank == 0:
        try:
            state = load_initial_conditions(path)
            if config.mode == "energy" and observe:
                samples.append(_energy_sample(0, state, config))
        except Exception as caught:
            error = caught
    _sync_error(comm, error, "carga de la validación física")
    if config.mode == "forces":
        block = distribute_particles(comm, *state)
        error = None
        tree = None
        try:
            tree = LocalOctree(block)
        except Exception as caught:
            error = caught
        _sync_error(comm, error, "árbol de la validación física")
        forces = compute_local_accelerations(comm, tree, config.theta, G=config.G, epsilon=config.epsilon)
        parts = comm.gather(list(zip(forces.indices, forces.accelerations, strict=True)), root=0)
        if rank == 0:
            print(json.dumps([pair for part in parts for pair in part], allow_nan=False))
        return

    final = None

    def observer(step, block):
        nonlocal final
        current = gather_particles(comm, block)
        if rank == 0:
            samples.append(_energy_sample(step, _checked_state(current, state), config))
            if step == config.steps:
                final = current

    block = mpi_integrate(comm, *state, dt=config.dt, steps=config.steps, theta=config.theta,
                          G=config.G, epsilon=config.epsilon, observer=observer if observe else None,
                          observe_every=config.energy_every)
    if not observe:
        final = gather_particles(comm, block)
    if rank == 0:
        print(json.dumps((samples, final), allow_nan=False))


def _run(command, timeout):
    result = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, text=True, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(f"{command[0]} terminó con código {result.returncode}.")
    return result.stdout


def _openmp_result(path, config, timeout, observe):
    if not C_VALIDATOR.is_file():
        raise FileNotFoundError("Compila con make -C c ../build/bh_cross_validation.")
    command = [str(C_VALIDATOR), str(path), *map(str, (
        config.workers, config.theta, config.G, config.epsilon, config.dt or 1.0, config.steps or 0,
    ))]
    if config.mode == "forces":
        command.append("--forces")
    elif observe:
        command.extend(("--energy", str(config.energy_every)))
    lines = [line.split() for line in _run(command, timeout).splitlines()]
    if config.mode == "forces":
        return [(int(row[1]), list(map(float, row[9:12]))) for row in lines]
    samples = [(int(row[1]), *map(float, row[2:])) for row in lines if row[0] == "energy"]
    final = sorted((int(row[1]), *map(float, row[2:9]))
                   for row in lines if row[0] == ("state" if observe else "final"))
    if [record[0] for record in final] != list(range(len(final))):
        raise ValueError("IDs inválidos en el estado final OpenMP.")
    return samples, ([list(row[2:5]) for row in final], [list(row[5:8]) for row in final],
                     [row[1] for row in final])


def run_backend(state, config, *, timeout=None, observe=True):
    """Return force ID/vector pairs or (energy samples, final state)."""
    if config.backend in ("direct", "sequential", "multiprocessing"):
        return _python_result(state, config, observe=observe)
    with tempfile.TemporaryDirectory(prefix="bh-physical-") as directory:
        path = Path(directory) / "input.txt"
        with path.open("w", encoding="ascii") as stream:
            stream.writelines(_particle_rows(state))
        if config.backend == "openmp":
            return _openmp_result(path, config, timeout, observe)
        if any(key in os.environ for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK")):
            raise ValueError("Ejecuta la validación directamente, sin un mpirun exterior.")
        return json.loads(_run([
            os.environ.get("MPIEXEC", "mpirun"), "-n", str(config.workers),
            os.environ.get("MPI_PYTHON", sys.executable), "-B", "-m", "benchmarks.physical_validation",
            "--mpi-worker", str(path), json.dumps(asdict(config)), str(int(observe)),
        ], timeout))


def _parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("forces", "energy"), required=True)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument("--n", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--g", type=float, required=True)
    parser.add_argument("--theta", type=float, required=True)
    parser.add_argument("--epsilon", type=float, required=True)
    parser.add_argument("--dt", type=float)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--duration", type=float, help="Duración esperada, dt * steps, para energía.")
    parser.add_argument("--energy-every", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.n is not None and (args.n <= 0 or args.seed is None):
        parser.error("--n debe ser positivo y requiere --seed explícita.")
    if args.input is not None and args.seed is not None:
        parser.error("--seed se reserva para generación.")
    if args.workers <= 0 or (args.backend in ("direct", "sequential") and args.workers != 1):
        parser.error("--workers debe ser positivo; direct y sequential requieren 1.")
    if not all(map(math.isfinite, (args.g, args.theta, args.epsilon))) or (
        args.g <= 0 or args.epsilon <= 0 or args.theta < 0
    ):
        parser.error("Se requieren G y epsilon positivos, theta no negativo y valores finitos.")
    if args.backend == "direct" and args.theta != 0:
        parser.error("El backend direct requiere --theta 0.")
    if args.mode == "energy":
        if (args.dt is None or not math.isfinite(args.dt) or args.dt <= 0
                or args.steps is None or args.steps <= 0
                or args.energy_every is None or args.energy_every <= 0):
            parser.error("energy requiere --dt, --steps y --energy-every positivos.")
        try:
            if not math.isfinite(args.dt * args.steps):
                raise ValueError("La duración debe ser finita.")
            if args.duration is not None:
                validate_time_cases(((args.dt, args.steps),), args.duration)
        except (ValueError, OverflowError) as error:
            parser.error(str(error))
    elif any(value is not None for value in (args.dt, args.steps, args.energy_every, args.duration)):
        parser.error("Los parámetros temporales se reservan para energy.")
    return parser, args


def main(argv=None):
    parser, args = _parse(argv)
    if os.path.lexists(args.output):
        parser.error(f"La salida ya existe: {args.output}")
    config = ValidationConfig(args.mode, args.backend, args.g, args.theta, args.epsilon,
                              args.workers, args.dt, args.steps, args.energy_every)
    try:
        state = (load_initial_conditions(args.input) if args.input is not None
                 else generate_particles(args.n, args.seed))
        count = len(state[2])
        digest = hashlib.sha256()
        for row in _particle_rows(state):
            digest.update(row.encode("ascii"))
        metadata = {
            **asdict(config), "N": count,
            "duration": None if args.dt is None else args.dt * args.steps,
            "input_source": "generated" if args.input is None else "file",
            "input_path": "" if args.input is None else str(args.input.absolute()),
            "seed": "" if args.seed is None else args.seed,
            "state_sha256": digest.hexdigest(),
        }
        if args.mode == "forces":
            reference = direct_accelerations(state[0], state[2], G=config.G, epsilon=config.epsilon)
            pairs = enumerate(reference) if config.backend == "direct" else run_backend(state, config)
            rows = [force_metrics(reference, _vectors_by_id(pairs, count))]
        else:
            samples, final = run_backend(state, config)
            _checked_state(final, state)
            rows = energy_rows(samples, config)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=(*metadata, *rows[0]))
            writer.writeheader()
            writer.writerows({key: "n/a" if value is None else value
                              for key, value in {**metadata, **row}.items()} for row in rows)
    except (OSError, ValueError, RuntimeError, OverflowError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(f"CSV: {args.output}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--mpi-worker"]:
        _mpi_worker(sys.argv[2], ValidationConfig(**json.loads(sys.argv[3])), sys.argv[4] == "1")
    else:
        main()
