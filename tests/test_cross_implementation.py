"""Compare full CPU states on common seven-column fixtures."""

import copy
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from benchmarks.validation import relative_error
from python.multiprocessing.barnes_hut import compute_accelerations as parallel_accelerations
from python.multiprocessing.leapfrog import integrate as parallel_integrate
from python.sequential.barnes_hut import compute_accelerations as sequential_accelerations
from python.sequential.direct_force import compute_accelerations as direct_accelerations
from python.sequential.initial_conditions import load_initial_conditions
from python.sequential.leapfrog import integrate
from python.sequential.octree import Octree


ROOT = Path(__file__).resolve().parents[1]
C_VALIDATOR = ROOT / "build" / "bh_cross_validation"
G, EPSILON, DT, STEPS = 1.0, 0.1, 0.01, 2
BLOCK_SIZE = 1
TOLERANCE = 1e-12
PHASES = ("initial", "final")
ASYMMETRIC = """\
-3.2 -0.4 0.2 0.05 -0.06 0.01 0.9
3.4 0.5 1.6 -0.04 0.03 -0.02 0.13
-3 -0.3 0.25 0.01 0.1 -0.05 0.2
3.5 0.6 1.5 -0.07 0.01 -0.01 0.45
-3.25 -0.1 0.1 0.03 0.01 0.06 0.14
3.25 0.3 1.65 0.09 -0.05 0.03 0.35
-3.1 -0.45 0.3 -0.02 0.08 -0.06 0.31
3.45 0.4 1.25 0.05 -0.02 -0.08 0.18
0.25 0.6 0.8 0.02 0.03 -0.01 0.15
3.3 0.2 1.55 -0.05 0.07 0.03 0.23
-3.4 -0.25 0.6 0.01 -0.09 0.07 0
0.9 0.2 0.3 0.09 0.01 -0.04 0.3
"""


def _records(ids, positions, velocities, masses, accelerations):
    return [
        (particle_id, mass, list(position), list(velocity), list(acceleration))
        for particle_id, position, velocity, mass, acceleration
        in zip(ids, positions, velocities, masses, accelerations, strict=True)
    ]


def _python_states(source, theta, processes=None):
    positions, velocities, masses = copy.deepcopy(source)
    if theta is None:
        def accelerate(points):
            return direct_accelerations(points, masses, G=G, epsilon=EPSILON)
    elif processes is None:
        def accelerate(points):
            return sequential_accelerations(Octree(points, masses), theta, G=G, epsilon=EPSILON)
    else:
        def accelerate(points):
            return parallel_accelerations(points, masses, processes, theta, G, EPSILON, BLOCK_SIZE)

    # Both Python APIs return input order. The pool also reads back the
    # acceleration slot for each original index.
    ids = range(len(masses))
    initial = _records(ids, positions, velocities, masses, accelerate(positions))
    if processes is None:
        final_positions, final_velocities = integrate(
            positions, velocities, masses, DT, STEPS,
            "direct" if theta is None else "barnes_hut", theta=theta, epsilon=EPSILON, G=G,
        )
    else:
        final_positions, final_velocities = parallel_integrate(
            positions, velocities, masses, DT, STEPS, processes, theta, EPSILON, BLOCK_SIZE, G,
        )
    final = _records(ids, final_positions, final_velocities, masses, accelerate(final_positions))
    return {"initial": initial, "final": final}


def _mpi_worker(theta, paths):
    from mpi4py import MPI
    from mpi.accelerations import compute_local_accelerations
    from mpi.leapfrog import integrate as mpi_integrate
    from mpi.octree import LocalOctree
    from mpi.partition import distribute_particles

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    for path in paths:
        state = load_initial_conditions(path) if rank == 0 else (None, None, None)
        block = distribute_particles(comm, *state)
        initial_force = compute_local_accelerations(comm, LocalOctree(block), theta, G=G, epsilon=EPSILON)
        final = mpi_integrate(comm, *state, dt=DT, steps=STEPS, theta=theta, G=G, epsilon=EPSILON)
        final_force = compute_local_accelerations(comm, LocalOctree(final), theta, G=G, epsilon=EPSILON)
        parts = comm.gather(((block, initial_force), (final, final_force)), root=0)
        if rank == 0:
            result = {phase: [] for phase in PHASES}
            for part in parts:
                for phase, (local, force) in zip(PHASES, part, strict=True):
                    if force.indices != local.indices:
                        raise ValueError(f"Misaligned MPI acceleration IDs in {path} ({phase})")
                    result[phase].extend(_records(
                        local.indices, local.positions, local.velocities, local.masses, force.accelerations,
                    ))
            print(json.dumps(result, allow_nan=False), flush=True)


def _run(command, timeout):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(f"{command!r} exited {result.returncode}:\n{result.stderr}")
    return result.stdout


def _mpi_states(paths, theta, workers):
    output = _run([
        os.environ.get("MPIEXEC", "mpirun"), "-n", str(workers),
        os.environ.get("MPI_PYTHON", sys.executable), "-B", "-m", "tests.test_cross_implementation",
        "--mpi-worker", str(theta), *map(str, paths),
    ], timeout=30)
    return dict(zip(paths, map(json.loads, output.splitlines()), strict=True))


def _c_states(path, theta, workers):
    output = _run([
        str(C_VALIDATOR), str(path), *map(str, (workers, theta, G, EPSILON, DT, STEPS)),
    ], timeout=15)
    records = {phase: [] for phase in PHASES}
    for line in output.splitlines():
        phase, particle_id, mass, *components = line.split()
        if len(components) != 9:
            raise ValueError(f"Expected nine vector components in C row: {line}")
        values = list(map(float, components))
        records[phase].append((int(particle_id), float(mass), values[:3], values[3:6], values[6:]))
    return records


class CrossImplementationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if any(name in os.environ for name in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK")):
            raise RuntimeError("Run this test with Python directly. It launches its own MPI workers.")
        if not C_VALIDATOR.is_file():
            raise FileNotFoundError("Build with make -C c ../build/bh_cross_validation.")
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        pair = directory / "pair.txt"
        pair.write_text("0.75 0.25 -0.8 -0.02 0.07 0.1 0.31\n-0.4 -0.1 0.9 0.06 -0.03 -0.04 1.7\n",
                        encoding="ascii")
        asymmetric = directory / "asymmetric.txt"
        asymmetric.write_text(ASYMMETRIC, encoding="ascii")
        cls.paths = (pair, asymmetric, ROOT / "data" / "demo" / "initial_conditions.txt")

    def _normalize(self, records, source, phase):
        positions, velocities, masses = source
        ordered = sorted(records, key=lambda row: row[0])
        self.assertEqual([row[0] for row in ordered], list(range(len(masses))),
                         f"{phase}: missing, duplicate or extra IDs")
        for particle_id, mass, position, velocity, acceleration in ordered:
            self.assertEqual(mass, masses[particle_id], f"{phase}: mass for ID {particle_id}")
            for vector in (position, velocity, acceleration):
                self.assertEqual(len(vector), 3)
                self.assertTrue(all(map(math.isfinite, vector)), f"{phase}: nonfinite ID {particle_id}")
            if phase == "initial":
                self.assertEqual(position, positions[particle_id], f"input position for ID {particle_id}")
                self.assertEqual(velocity, velocities[particle_id], f"input velocity for ID {particle_id}")
        return ordered

    def _compare(self, expected, actual, *, field, strict):
        pairs = tuple(zip(expected, actual, strict=True))
        differences = [
            (abs(value - reference), particle_id, axis, reference, value)
            for particle_id, (reference_vector, actual_vector) in enumerate(pairs)
            for axis, (reference, value) in enumerate(zip(reference_vector, actual_vector, strict=True))
        ]
        if strict:
            for error, particle_id, axis, reference, value in differences:
                self.assertTrue(
                    math.isclose(value, reference, rel_tol=TOLERANCE, abs_tol=TOLERANCE),
                    f"{field} ID={particle_id} axis={axis}: {value:.17g} vs {reference:.17g}; error={error:.6g}",
                )
        return max(row[0] for row in differences), relative_error(expected, actual)

    def _check_theta(self, theta):
        mpi = {workers: _mpi_states(self.paths, theta, workers) for workers in (1, 2)}
        approximation_observed = False
        for path in self.paths:
            source = load_initial_conditions(path)
            reference = _python_states(source, None)
            configurations = itertools.chain(
                (("python-sequential", 1),),
                itertools.product(("multiprocessing", "mpi", "c-openmp"), (1, 2)),
            )
            for implementation, workers in configurations:
                with self.subTest(case=path.stem, implementation=implementation, workers=workers, theta=theta):
                    if implementation == "mpi":
                        result = mpi[workers][path]
                    elif implementation == "c-openmp":
                        result = _c_states(path, theta, workers)
                    else:
                        result = _python_states(source, theta, workers if implementation == "multiprocessing" else None)
                    actual = {phase: self._normalize(result[phase], source, phase) for phase in PHASES}
                    metrics = {}
                    for field, phase, column in (
                        ("a_initial", "initial", 4), ("position", "final", 2),
                        ("velocity", "final", 3), ("a_final", "final", 4),
                    ):
                        metrics[field] = self._compare(
                            [row[column] for row in reference[phase]], [row[column] for row in actual[phase]],
                            field=field, strict=theta == 0,
                        )
                    if theta > 0 and path.stem == "asymmetric":
                        approximation_observed |= metrics["a_initial"][0] > TOLERANCE
                    formatted = " ".join(
                        f"{field}:max={absolute:.6e},L2={'n/a' if relative is None else format(relative, '.6e')}"
                        for field, (absolute, relative) in metrics.items()
                    )
                    print(f"case={path.stem} N={len(source[2])} impl={implementation} P={workers} "
                          f"theta={theta} epsilon={EPSILON} G={G} dt={DT} steps={STEPS} "
                          f"{'PASS' if theta == 0 else 'CHARACTERIZED'} {formatted}", flush=True)
        if theta > 0:
            self.assertTrue(approximation_observed, "The asymmetric case did not exhibit approximation error")

    def test_theta_zero_matches_direct_for_full_state(self):
        self._check_theta(0.0)

    def test_positive_theta_characterizes_error(self):
        self._check_theta(0.5)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--mpi-worker"]:
        _mpi_worker(float(sys.argv[2]), sys.argv[3:])
    else:
        unittest.main()
