"""Integrador Leapfrog KDK que obtiene aceleraciones con multiprocessing."""

import math

from python.multiprocessing.barnes_hut import _ParallelAccelerationPool, _positive_int
from python.sequential.leapfrog import _finite_real, _validate_state


def integrate(
    positions,
    velocities,
    masses,
    dt,
    steps,
    num_processes,
    theta,
    epsilon,
    block_size,
    G=1.0,
    *,
    observer=None,
    diagnostics=None,
):
    """Integra con KDK; diagnostics recibe métricas por evaluación desde el pool."""
    dt = _finite_real(dt, "dt")
    if dt <= 0:
        raise ValueError("dt debe ser mayor que cero.")
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise TypeError("steps debe ser un entero no negativo.")
    if steps < 0:
        raise ValueError("steps debe ser un entero no negativo.")
    num_processes = _positive_int(num_processes, "num_processes")
    block_size = _positive_int(block_size, "block_size")
    theta = _finite_real(theta, "theta")
    G = _finite_real(G, "G")
    epsilon = _finite_real(epsilon, "epsilon")
    if theta < 0:
        raise ValueError("theta debe ser no negativo.")
    if G <= 0 or epsilon <= 0:
        raise ValueError("G y epsilon deben ser mayores que cero.")

    positions, velocities, masses = _validate_state(positions, velocities, masses)
    if steps == 0 or not positions:
        return positions, velocities

    with _ParallelAccelerationPool(
        len(positions), num_processes, block_size, theta, G, epsilon, diagnostics=diagnostics
    ) as pool:
        accelerations = pool.compute(positions, masses)
        half_dt = 0.5 * dt
        for step in range(1, steps + 1):
            half_velocities = [
                [velocities[i][axis] + half_dt * accelerations[i][axis] for axis in range(3)]
                for i in range(len(positions))
            ]
            next_positions = [
                [positions[i][axis] + dt * half_velocities[i][axis] for axis in range(3)]
                for i in range(len(positions))
            ]
            next_accelerations = pool.compute(next_positions, masses)
            next_velocities = [
                [half_velocities[i][axis] + half_dt * next_accelerations[i][axis] for axis in range(3)]
                for i in range(len(positions))
            ]
            positions, velocities, accelerations = (
                next_positions, next_velocities, next_accelerations
            )
            if observer is not None:
                observer(step, positions, velocities, masses)

        if any(
            not math.isfinite(value)
            for vector in positions + velocities
            for value in vector
        ):
            raise ValueError("La integración produjo posiciones o velocidades no finitas.")
        return positions, velocities

