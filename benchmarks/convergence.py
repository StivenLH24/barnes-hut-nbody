"""Experimento de convergencia temporal para integradores secuenciales."""

import argparse
import csv
import time
from pathlib import Path

from benchmarks.runner import generate_particles
from benchmarks.validation import (
    EPSILON,
    G,
    PARTICLE_COUNT,
    SEED,
    THETA,
    calculate_energy,
    maximum_relative_energy_deviation,
)
from python.sequential.leapfrog import integrate


DURATION = 1.0
TIME_STEPS = (
    (0.02, 50),
    (0.01, 100),
    (0.005, 200),
    (0.0025, 400),
    (0.00125, 800),
)
IMPLEMENTATIONS = ("direct", "barnes_hut")
CSV_FIELDS = (
    "implementation", "N", "seed", "G", "epsilon", "theta", "duration",
    "dt", "steps", "kinetic_initial", "kinetic_final", "potential_initial",
    "potential_final", "total_initial", "total_final",
    "maximum_relative_energy_deviation", "runtime_seconds",
)


def validate_time_cases(cases=TIME_STEPS, duration=DURATION):
    """Check positive cases all span the requested total simulation time."""
    if not cases:
        raise ValueError("Se requiere al menos un caso temporal.")
    validated = []
    for dt, steps in cases:
        if dt <= 0 or steps <= 0:
            raise ValueError("dt y steps deben ser positivos.")
        if dt * steps != duration:
            raise ValueError(f"dt * steps debe ser exactamente {duration}.")
        validated.append((dt, steps))
    return tuple(validated)


def summarize_trajectory(energy_rows):
    """Extract endpoint energies and maximum relative total-energy deviation."""
    if not energy_rows:
        raise ValueError("La trayectoria debe incluir el estado inicial.")
    initial = energy_rows[0]
    final = energy_rows[-1]
    deviation = maximum_relative_energy_deviation(
        [row[2] for row in energy_rows], abs(initial[0]) + abs(initial[1])
    )
    return {
        "kinetic_initial": initial[0],
        "kinetic_final": final[0],
        "potential_initial": initial[1],
        "potential_final": final[1],
        "total_initial": initial[2],
        "total_final": final[2],
        "maximum_relative_energy_deviation": deviation,
    }


def _simulate(implementation, initial_positions, initial_velocities, masses, dt, steps):
    positions, velocities = initial_positions, initial_velocities
    energy_rows = [calculate_energy(positions, velocities, masses, G=G, epsilon=EPSILON)]
    elapsed = 0.0
    for _ in range(steps):
        started = time.perf_counter()
        positions, velocities = integrate(
            positions,
            velocities,
            masses,
            dt,
            1,
            implementation,
            epsilon=EPSILON,
            theta=THETA if implementation == "barnes_hut" else None,
            G=G,
        )
        elapsed += time.perf_counter() - started
        energy_rows.append(calculate_energy(positions, velocities, masses, G=G, epsilon=EPSILON))
    return summarize_trajectory(energy_rows), elapsed


def run_convergence(output_path="benchmarks/results/convergence_extended.csv"):
    cases = validate_time_cases()
    positions, velocities, masses = generate_particles(PARTICLE_COUNT, SEED)
    rows = []
    for implementation in IMPLEMENTATIONS:
        for dt, steps in cases:
            measurements, runtime = _simulate(
                implementation, positions, velocities, masses, dt, steps
            )
            rows.append({
                "implementation": implementation,
                "N": PARTICLE_COUNT,
                "seed": SEED,
                "G": G,
                "epsilon": EPSILON,
                "theta": THETA,
                "duration": DURATION,
                "dt": dt,
                "steps": steps,
                **measurements,
                "runtime_seconds": runtime,
            })

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"Convergencia temporal: N={PARTICLE_COUNT}, seed={SEED}, T={DURATION}, "
        f"G={G}, epsilon={EPSILON}, theta={THETA}"
    )
    print("implementation       dt       steps   E_total_final       max_rel_deviation   runtime_s")
    for row in rows:
        deviation = row["maximum_relative_energy_deviation"]
        deviation_text = "inválida" if deviation is None else f"{deviation:.8g}"
        print(
            f"{row['implementation']:<20} {row['dt']:<8g} {row['steps']:<7d} "
            f"{row['total_final']:<18.10g} {deviation_text:<19} {row['runtime_seconds']:.6f}"
        )
    print(f"CSV: {output_path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="benchmarks/results/convergence_extended.csv")
    args = parser.parse_args()
    run_convergence(args.output)


if __name__ == "__main__":
    main()
