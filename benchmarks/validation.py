"""Validación reproducible de fuerzas y energía para Barnes-Hut."""

import argparse
import csv
import math
import sys
import time
from pathlib import Path

from python.multiprocessing.barnes_hut import compute_accelerations as parallel_accelerations
from python.multiprocessing.leapfrog import integrate as parallel_integrate
from python.sequential.barnes_hut import compute_accelerations as barnes_hut_accelerations
from python.sequential.direct_force import compute_accelerations as direct_accelerations
from python.sequential.leapfrog import integrate as sequential_integrate
from python.sequential.octree import Octree
from benchmarks.runner import generate_particles


PARTICLE_COUNT = 256
SEED = 1729
G = 1.0
EPSILON = 0.01
THETA = 0.5
DT = 0.01
STEPS = 100
PROCESSES = 4
BLOCK_SIZE = 128
ENERGY_FIELDS = ("implementation", "step", "kinetic", "potential", "total")


def relative_error(reference, actual):
    """Frobenius relative error; return None when its reference norm is invalid."""
    if len(reference) != len(actual):
        raise ValueError("reference y actual deben tener la misma longitud.")
    reference_terms = []
    error_terms = []
    for reference_vector, actual_vector in zip(reference, actual):
        if len(reference_vector) != 3 or len(actual_vector) != 3:
            raise ValueError("Cada aceleración debe tener tres componentes.")
        for expected, value in zip(reference_vector, actual_vector):
            if not math.isfinite(expected) or not math.isfinite(value):
                return None
            reference_terms.append(expected * expected)
            error_terms.append((value - expected) ** 2)
    denominator_squared = math.fsum(reference_terms)
    if not math.isfinite(denominator_squared) or denominator_squared == 0.0:
        return None
    result = math.sqrt(math.fsum(error_terms)) / math.sqrt(denominator_squared)
    return result if math.isfinite(result) else None


def calculate_energy(positions, velocities, masses, G=1.0, epsilon=0.01):
    """Return kinetic, Plummer-softened potential, and total energy."""
    if not (len(positions) == len(velocities) == len(masses)):
        raise ValueError("positions, velocities y masses deben tener la misma longitud.")
    if not math.isfinite(G) or G <= 0 or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("G y epsilon deben ser finitos y mayores que cero.")
    kinetic_terms = []
    for position, velocity, mass in zip(positions, velocities, masses):
        if len(position) != 3 or len(velocity) != 3:
            raise ValueError("Cada posición y velocidad debe tener tres componentes.")
        if not math.isfinite(mass) or mass < 0:
            raise ValueError("Las masas deben ser finitas y no negativas.")
        kinetic_terms.append(0.5 * mass * math.fsum(value * value for value in velocity))
    potential_terms = []
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            distance_squared = math.fsum(
                (positions[i][axis] - positions[j][axis]) ** 2 for axis in range(3)
            )
            potential_terms.append(
                -G * masses[i] * masses[j]
                / math.sqrt(distance_squared + epsilon * epsilon)
            )
    kinetic = math.fsum(kinetic_terms)
    potential = math.fsum(potential_terms)
    return kinetic, potential, kinetic + potential


def maximum_relative_energy_deviation(energies, initial_scale=None):
    """Return deviation from E0, or None if E0 is zero/ill-conditioned."""
    if not energies:
        raise ValueError("Se requiere al menos una energía.")
    initial = energies[0]
    if any(not math.isfinite(value) for value in energies):
        return None
    # Cancellation makes relative normalization unreliable at machine precision.
    scale = abs(initial)
    if initial_scale is not None:
        if not math.isfinite(initial_scale) or initial_scale < 0:
            return None
        if scale <= sys.float_info.epsilon * initial_scale:
            return None
    elif scale == 0.0:
        return None
    deviations = [abs(value - initial) / scale for value in energies]
    result = max(deviations)
    return result if math.isfinite(result) else None


def _energy_row(implementation, step, state):
    kinetic, potential, total = calculate_energy(*state, G=G, epsilon=EPSILON)
    return {
        "implementation": implementation,
        "step": step,
        "kinetic": kinetic,
        "potential": potential,
        "total": total,
    }


def _run_trajectory(implementation, positions, velocities, masses):
    rows = [_energy_row(implementation, 0, (positions, velocities, masses))]
    position_state, velocity_state = positions, velocities
    started = time.perf_counter()
    for step in range(1, STEPS + 1):
        if implementation == "direct_sequential":
            position_state, velocity_state = sequential_integrate(
                position_state, velocity_state, masses, DT, 1, "direct",
                G=G, epsilon=EPSILON,
            )
        elif implementation == "barnes_hut_sequential":
            position_state, velocity_state = sequential_integrate(
                position_state, velocity_state, masses, DT, 1, "barnes_hut",
                G=G, epsilon=EPSILON, theta=THETA,
            )
        else:
            position_state, velocity_state = parallel_integrate(
                position_state, velocity_state, masses, DT, 1, PROCESSES,
                THETA, EPSILON, BLOCK_SIZE, G,
            )
        rows.append(_energy_row(implementation, step, (position_state, velocity_state, masses)))
    elapsed = time.perf_counter() - started
    return rows, elapsed


def run_validation(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    positions, velocities, masses = generate_particles(PARTICLE_COUNT, SEED)
    direct = direct_accelerations(positions, masses, G=G, epsilon=EPSILON)
    bh = barnes_hut_accelerations(Octree(positions, masses), THETA, G=G, epsilon=EPSILON)
    parallel = parallel_accelerations(
        positions, masses, PROCESSES, THETA, G, EPSILON, BLOCK_SIZE
    )
    force_metrics = {
        "barnes_hut_vs_direct": relative_error(direct, bh),
        "multiprocessing_vs_direct": relative_error(direct, parallel),
        "barnes_hut_vs_multiprocessing": relative_error(bh, parallel),
    }
    force_metrics["barnes_hut_multiprocessing_absolute_difference"] = math.sqrt(
        math.fsum((bh[i][axis] - parallel[i][axis]) ** 2
                  for i in range(PARTICLE_COUNT) for axis in range(3))
    )
    force_path = output_dir / "validation_forces.csv"
    with force_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("metric", "relative_error", "N", "seed", "theta", "G", "epsilon", "processes", "block_size"))
        for metric, error in force_metrics.items():
            writer.writerow((metric, "" if error is None else error, PARTICLE_COUNT, SEED, THETA, G, EPSILON, PROCESSES, BLOCK_SIZE))

    energy_rows = []
    runtimes = {}
    for implementation in ("direct_sequential", "barnes_hut_sequential", "barnes_hut_multiprocessing"):
        rows, elapsed = _run_trajectory(implementation, positions, velocities, masses)
        energy_rows.extend(rows)
        runtimes[implementation] = elapsed
    energy_path = output_dir / "validation_energy.csv"
    with energy_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=ENERGY_FIELDS)
        writer.writeheader()
        writer.writerows(energy_rows)

    deviations = {}
    for implementation in runtimes:
        totals = [row["total"] for row in energy_rows if row["implementation"] == implementation]
        initial_row = next(row for row in energy_rows if row["implementation"] == implementation)
        initial_scale = abs(initial_row["kinetic"]) + abs(initial_row["potential"])
        deviations[implementation] = maximum_relative_energy_deviation(totals, initial_scale)
    print(f"Validación: N={PARTICLE_COUNT}, seed={SEED}, G={G}, epsilon={EPSILON}, theta={THETA}")
    print(f"Integración: dt={DT}, steps={STEPS}, procesos={PROCESSES}, block_size={BLOCK_SIZE}")
    print("Errores relativos globales (None indica denominador cero/no finito):")
    for name, value in force_metrics.items():
        print(f"  {name}: {value}")
    print("Desviación máxima relativa de energía (None indica normalización inválida):")
    for name, value in deviations.items():
        print(f"  {name}: {value}; tiempo={runtimes[name]:.6f} s")
    print(f"CSV de fuerzas: {force_path}")
    print(f"CSV de energía: {energy_path}")
    return force_metrics, deviations, runtimes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="benchmarks/results")
    args = parser.parse_args()
    run_validation(args.output_dir)


if __name__ == "__main__":
    main()
