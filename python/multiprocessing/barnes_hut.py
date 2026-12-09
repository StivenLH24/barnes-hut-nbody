"""Cálculo Barnes-Hut por procesos con estado numérico en memoria compartida."""

import math
import multiprocessing as std_multiprocessing
import os
from dataclasses import dataclass
from multiprocessing import shared_memory
from multiprocessing.util import Finalize
from numbers import Real
from time import perf_counter

from python.sequential import barnes_hut as sequential_barnes_hut
from python.sequential.octree import Octree


_WORKER_HANDLES = ()
_WORKER_POSITIONS = None
_WORKER_MASSES = None
_WORKER_ACCELERATIONS = None
_WORKER_TREE = None
_WORKER_STEP = None
_WORKER_THETA = None
_WORKER_G = None
_WORKER_EPSILON = None
_WORKER_DIAGNOSTIC_PID = None


@dataclass
class WorkerMetrics:
    pid: int
    blocks: int = 0
    targets: int = 0
    tree_rebuilds: int = 0
    tree_seconds: float = 0.0
    force_seconds: float = 0.0
    work_seconds: float = 0.0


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


def _validate_particles(positions, masses):
    for name, values in (("positions", positions), ("masses", masses)):
        if isinstance(values, (str, bytes)):
            raise TypeError(f"{name} debe ser una secuencia numérica.")
        try:
            len(values)
        except TypeError as error:
            raise TypeError(f"{name} debe ser una secuencia numérica.") from error
    if len(positions) != len(masses):
        raise ValueError("La cantidad de posiciones debe coincidir con la cantidad de masas.")

    copied_positions = []
    for index, position in enumerate(positions):
        if isinstance(position, (str, bytes)):
            raise TypeError(f"La posición {index} debe contener tres coordenadas.")
        try:
            coordinate_count = len(position)
        except TypeError as error:
            raise TypeError(f"La posición {index} debe ser una secuencia de tres coordenadas.") from error
        if coordinate_count != 3:
            raise ValueError(f"La posición {index} debe contener exactamente tres coordenadas.")
        copied_positions.append(tuple(
            _finite_real(value, f"La coordenada {axis} de la posición {index}")
            for axis, value in enumerate(position)
        ))

    copied_masses = []
    for index, mass in enumerate(masses):
        mass = _finite_real(mass, f"La masa {index}")
        if mass < 0:
            raise ValueError(f"La masa {index} no puede ser negativa.")
        copied_masses.append(mass)
    return copied_positions, copied_masses


def _make_blocks(particle_count, block_size):
    return [(start, min(start + block_size, particle_count))
            for start in range(0, particle_count, block_size)]


def _close_worker_memory():
    global _WORKER_HANDLES, _WORKER_POSITIONS, _WORKER_MASSES, _WORKER_ACCELERATIONS
    for view_name in ("_WORKER_POSITIONS", "_WORKER_MASSES", "_WORKER_ACCELERATIONS"):
        view = globals()[view_name]
        if view is not None:
            try:
                view.release()
            except ValueError:
                pass
            globals()[view_name] = None
    for handle in _WORKER_HANDLES:
        try:
            handle.close()
        except BufferError:
            pass
    _WORKER_HANDLES = ()


def _initialize_worker(position_name, mass_name, acceleration_name, particle_count, diagnostic=False):
    global _WORKER_HANDLES, _WORKER_POSITIONS, _WORKER_MASSES, _WORKER_ACCELERATIONS
    global _WORKER_TREE, _WORKER_STEP
    global _WORKER_DIAGNOSTIC_PID
    opened_handles = []
    try:
        opened_handles.append(shared_memory.SharedMemory(name=position_name))
        opened_handles.append(shared_memory.SharedMemory(name=mass_name))
        opened_handles.append(shared_memory.SharedMemory(name=acceleration_name))
    except BaseException:
        for handle in opened_handles:
            handle.close()
        raise
    position_memory, mass_memory, acceleration_memory = opened_handles
    _WORKER_HANDLES = tuple(opened_handles)
    _WORKER_POSITIONS = position_memory.buf.cast("d")[:particle_count * 3]
    _WORKER_MASSES = mass_memory.buf.cast("d")[:particle_count]
    _WORKER_ACCELERATIONS = acceleration_memory.buf.cast("d")[:particle_count * 3]
    _WORKER_TREE = None
    _WORKER_STEP = None
    _WORKER_DIAGNOSTIC_PID = os.getpid() if diagnostic else None
    Finalize(None, _close_worker_memory, exitpriority=10)


def _accelerations_for_block(tree, start, end, theta, G, epsilon):
    """Recorre solo los objetivos asignados, conservando los helpers secuenciales."""
    output = []
    for target_index in range(start, end):
        target_position = tree.positions[target_index]
        component_terms = [[], [], []]
        if tree.root is not None:
            stack = [tree.root]
            while stack:
                node = stack.pop()
                if node.mass == 0.0:
                    continue

                contains_target = tree.contains(node, target_index)
                if node.is_leaf:
                    source_indices = sequential_barnes_hut._leaf_particle_indices(
                        tree, node, target_index
                    )
                    for source_index in source_indices:
                        components = sequential_barnes_hut._source_components(
                            target_position,
                            tree.positions[source_index],
                            tree.masses[source_index],
                            G,
                            epsilon,
                        )
                        for axis, component in enumerate(components):
                            component_terms[axis].append(component)
                elif (
                    not contains_target
                    and sequential_barnes_hut._node_is_accepted(node, target_position, theta)
                ):
                    components = sequential_barnes_hut._source_components(
                        target_position, node.center_of_mass, node.mass, G, epsilon
                    )
                    for axis, component in enumerate(components):
                        component_terms[axis].append(component)
                else:
                    stack.extend(child for child in reversed(node.children) if child is not None)

        try:
            acceleration = tuple(math.fsum(terms) for terms in component_terms)
        except OverflowError as error:
            raise ValueError("La aceleración resultante no cabe en un float finito.") from error
        if any(not math.isfinite(value) for value in acceleration):
            raise ValueError("La aceleración resultante no es finita.")
        output.append(acceleration)
    return output


def _compute_block(task):
    global _WORKER_TREE, _WORKER_STEP, _WORKER_THETA, _WORKER_G, _WORKER_EPSILON
    step, start, end, theta, G, epsilon = task
    diagnostic = _WORKER_DIAGNOSTIC_PID is not None
    work_start = perf_counter() if diagnostic else None
    rebuild = step != _WORKER_STEP
    tree_seconds = 0.0
    if rebuild:
        positions = [
            tuple(_WORKER_POSITIONS[index * 3 + axis] for axis in range(3))
            for index in range(len(_WORKER_MASSES))
        ]
        masses = [_WORKER_MASSES[index] for index in range(len(_WORKER_MASSES))]
        tree_start = perf_counter() if diagnostic else None
        _WORKER_TREE = Octree(positions, masses)
        sequential_barnes_hut._validate_tree(_WORKER_TREE)
        if diagnostic:
            tree_seconds = perf_counter() - tree_start
        _WORKER_STEP = step
        _WORKER_THETA = theta
        _WORKER_G = G
        _WORKER_EPSILON = epsilon
    elif (theta, G, epsilon) != (_WORKER_THETA, _WORKER_G, _WORKER_EPSILON):
        raise ValueError("Los parámetros físicos no pueden cambiar dentro de un mismo paso.")

    force_start = perf_counter() if diagnostic else None
    values = _accelerations_for_block(_WORKER_TREE, start, end, theta, G, epsilon)
    force_seconds = perf_counter() - force_start if diagnostic else 0.0
    for offset, vector in enumerate(values, start):
        for axis, value in enumerate(vector):
            _WORKER_ACCELERATIONS[offset * 3 + axis] = value
    if diagnostic:
        return (start, end, _WORKER_DIAGNOSTIC_PID, int(rebuild), tree_seconds,
                force_seconds, perf_counter() - work_start)
    return start, end


class _ParallelAccelerationPool:
    """Pool persistente y segmentos compartidos para una simulación."""

    def __init__(self, particle_count, num_processes, block_size, theta, G, epsilon, *, diagnostics=None):
        self.particle_count = particle_count
        self.num_processes = num_processes
        self.block_size = block_size
        self.theta = theta
        self.G = G
        self.epsilon = epsilon
        self._memories = []
        self._views = []
        self._pool = None
        self._closed = False
        self._step = 0
        self._diagnostics = diagnostics
        try:
            position_memory = shared_memory.SharedMemory(
                create=True, size=max(8, particle_count * 3 * 8)
            )
            self._memories.append(position_memory)
            mass_memory = shared_memory.SharedMemory(
                create=True, size=max(8, particle_count * 8)
            )
            self._memories.append(mass_memory)
            acceleration_memory = shared_memory.SharedMemory(
                create=True, size=max(8, particle_count * 3 * 8)
            )
            self._memories.append(acceleration_memory)
            self._position_view = position_memory.buf.cast("d")[:particle_count * 3]
            self._mass_view = mass_memory.buf.cast("d")[:particle_count]
            self._acceleration_view = acceleration_memory.buf.cast("d")[:particle_count * 3]
            self._views.extend((
                self._position_view, self._mass_view, self._acceleration_view
            ))
            context = std_multiprocessing.get_context("spawn")
            self._pool = context.Pool(
                processes=num_processes,
                initializer=_initialize_worker,
                initargs=(
                    position_memory.name,
                    mass_memory.name,
                    acceleration_memory.name,
                    particle_count,
                    diagnostics is not None,
                ),
            )
        except BaseException:
            self.close(terminate=True)
            raise

    def compute(self, positions, masses):
        if self._closed:
            raise RuntimeError("El pool paralelo ya está cerrado.")
        for index, position in enumerate(positions):
            for axis, value in enumerate(position):
                self._position_view[index * 3 + axis] = value
        for index, mass in enumerate(masses):
            self._mass_view[index] = mass

        step = self._step
        self._step += 1
        tasks = (
            (step, start, end, self.theta, self.G, self.epsilon)
            for start, end in _make_blocks(self.particle_count, self.block_size)
        )
        # Consuming the full iterator is the barrier before the parent can
        # publish positions for the next geometry.
        if self._diagnostics is None:
            for _ in self._pool.imap_unordered(_compute_block, tasks, chunksize=1):
                pass
        else:
            metrics = self._collect_worker_metrics(tasks)
            self._diagnostics(step, metrics)
        return [
            [self._acceleration_view[index * 3 + axis] for axis in range(3)]
            for index in range(self.particle_count)
        ]

    def _worker_pids(self):
        # multiprocessing.Pool has no public roster of worker processes.
        return [process.pid for process in self._pool._pool[:]]

    def _collect_worker_metrics(self, tasks):
        metrics = {pid: WorkerMetrics(pid) for pid in self._worker_pids()}
        for start, end, pid, rebuilt, tree, force, work in self._pool.imap_unordered(
            _compute_block, tasks, chunksize=1,
        ):
            if pid not in metrics:
                metrics[pid] = WorkerMetrics(pid)
            worker = metrics[pid]
            worker.blocks += 1
            worker.targets += end - start
            worker.tree_rebuilds += rebuilt
            worker.tree_seconds += tree
            worker.force_seconds += force
            worker.work_seconds += work
        for pid in self._worker_pids():
            if pid not in metrics:
                metrics[pid] = WorkerMetrics(pid)
        return tuple(metrics[pid] for pid in sorted(metrics))

    def close(self, terminate=False):
        if self._closed:
            return
        self._closed = True
        try:
            if self._pool is not None:
                pool = self._pool
                self._pool = None
                if terminate:
                    pool.terminate()
                else:
                    pool.close()
                pool.join()
        finally:
            for view in self._views:
                try:
                    view.release()
                except ValueError:
                    pass
            self._views.clear()
            for memory in self._memories:
                try:
                    memory.close()
                finally:
                    try:
                        memory.unlink()
                    except FileNotFoundError:
                        pass
            self._memories.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close(terminate=exc_type is not None)


def compute_accelerations(
    positions, masses, num_processes, theta, G, epsilon, block_size, *, diagnostics=None
):
    """Calcula aceleraciones Barnes-Hut con memoria compartida y procesos.

    Todos los parámetros se reciben explícitamente para no introducir valores
    predeterminados físicos o de configuración de bloques.
    diagnostics, si se indica, recibe (evaluación, métricas por trabajador)
    en el proceso principal. La primera evaluación tiene índice cero.
    """
    num_processes = _positive_int(num_processes, "num_processes")
    block_size = _positive_int(block_size, "block_size")
    theta = _finite_real(theta, "theta")
    G = _finite_real(G, "G")
    epsilon = _finite_real(epsilon, "epsilon")
    if theta < 0:
        raise ValueError("theta debe ser no negativo.")
    if G <= 0:
        raise ValueError("G debe ser mayor que cero.")
    if epsilon <= 0:
        raise ValueError("epsilon debe ser mayor que cero.")
    positions, masses = _validate_particles(positions, masses)
    if not positions:
        return []

    with _ParallelAccelerationPool(
        len(positions), num_processes, block_size, theta, G, epsilon, diagnostics=diagnostics
    ) as pool:
        return pool.compute(positions, masses)

