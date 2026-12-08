"""Genera condiciones iniciales reproducibles de siete columnas."""

import argparse
import hashlib
import math
from pathlib import Path
import random

from benchmarks.runner import generate_particles


MINIMUM_PARTICLES = {
    "uniform": 1,
    "colliding_clusters": 2,
    "concentrated": 1,
    "asymmetric": 2,
}
CENTER_A = (0.25, 0.5, 0.5)
CENTER_B = (0.75, 0.5, 0.5)
CONCENTRATED_CENTER = (0.25, 0.25, 0.25)


def _sphere_point(generator, center, radius):
    while True:
        offset = [generator.uniform(-1.0, 1.0) for _ in center]
        if sum(component * component for component in offset) <= 1.0:
            return [coordinate + radius * component
                    for coordinate, component in zip(center, offset, strict=True)]


def generate_distribution(distribution, n, seed, *, radius=None, approach_speed=None):
    """Devuelve listas de posiciones, velocidades y masas en el orden del archivo."""
    if distribution not in MINIMUM_PARTICLES:
        raise ValueError(f"Distribución desconocida: {distribution}")
    minimum = MINIMUM_PARTICLES[distribution]
    if isinstance(n, bool) or not isinstance(n, int) or n < minimum:
        raise ValueError(f"n debe ser un entero mayor o igual a {minimum} para {distribution}.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed debe ser un entero.")
    if radius is not None:
        if distribution not in ("colliding_clusters", "concentrated"):
            raise ValueError("--radius solo se admite en colliding_clusters y concentrated.")
        if not math.isfinite(radius) or not 0 < radius <= 0.25:
            raise ValueError("--radius debe ser finito y estar en (0, 0.25].")
    if approach_speed is not None:
        if distribution != "colliding_clusters":
            raise ValueError("--approach-speed solo se admite en colliding_clusters.")
        if not math.isfinite(approach_speed) or approach_speed <= 0:
            raise ValueError("--approach-speed debe ser finita y positiva.")

    if distribution == "uniform":
        return generate_particles(n, seed)

    generator = random.Random(seed)
    radius = 0.1 if radius is None else radius
    speed = 0.5 if approach_speed is None else approach_speed
    if distribution == "concentrated":
        clusters = ((n, CONCENTRATED_CENTER, radius, 0.0),)
    elif distribution == "colliding_clusters":
        first = (n + 1) // 2
        clusters = ((first, CENTER_A, radius, speed), (n - first, CENTER_B, radius, -speed))
    else:
        # Round 85% to nearest, with ties up, while keeping both clusters populated.
        first = min(n - 1, (85 * n + 50) // 100)
        clusters = ((first, CENTER_A, 0.05, 0.0), (n - first, CENTER_B, 0.15, 0.0))

    particles = [
        (_sphere_point(generator, center, cluster_radius), [vx, 0.0, 0.0])
        for count, center, cluster_radius, vx in clusters
        for _ in range(count)
    ]
    if len(clusters) == 2:
        generator.shuffle(particles)
    return [position for position, _ in particles], [velocity for _, velocity in particles], [1.0 / n] * n


def write_distribution(path, distribution, n, seed, *, radius=None, approach_speed=None):
    """Escribe un archivo nuevo y devuelve su SHA-256 y su masa total."""
    positions, velocities, masses = generate_distribution(
        distribution, n, seed, radius=radius, approach_speed=approach_speed,
    )
    if not (len(positions) == len(velocities) == len(masses) == n):
        raise ValueError("El número de partículas generadas no coincide con n.")
    if (any(not math.isfinite(mass) or mass <= 0 for mass in masses)
            or any(len(vector) != 3 or not all(map(math.isfinite, vector))
                   for field in (positions, velocities) for vector in field)):
        raise ValueError("El estado generado contiene valores no finitos o masas inválidas.")

    digest = hashlib.sha256()
    with Path(path).open("xb") as output:
        for position, velocity, mass in zip(positions, velocities, masses, strict=True):
            row = (" ".join(format(value, ".17g") for value in (*position, *velocity, mass))
                   + "\n").encode("ascii")
            output.write(row)
            digest.update(row)
    return digest.hexdigest(), math.fsum(masses)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distribution", choices=MINIMUM_PARTICLES, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--radius", type=float, help="Radio común en colliding_clusters o concentrated.")
    parser.add_argument("--approach-speed", type=float, help="Rapidez de cada cúmulo en colliding_clusters.")
    args = parser.parse_args(argv)
    try:
        digest, total_mass = write_distribution(
            args.output, args.distribution, args.n, args.seed,
            radius=args.radius, approach_speed=args.approach_speed,
        )
    except (OSError, ValueError, OverflowError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(f"N={args.n} distribution={args.distribution} seed={args.seed} total_mass={total_mass:.17g}")
    print(f"SHA-256: {digest}")
    print(f"Archivo: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
