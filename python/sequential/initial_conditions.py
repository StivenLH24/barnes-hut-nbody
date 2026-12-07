"""Export canonical initial states for the C/OpenMP Barnes-Hut runner."""

import argparse
import math
import random
from pathlib import Path

from benchmarks.runner import generate_particles


MAGIC = "BHIC 1"


def load_initial_conditions(path):
    """Lee un archivo UTF-8 con filas ``x y z vx vy vz mass``.

    Cada fila no vacía debe contener siete números finitos separados por
    espacios o tabulaciones. La masa puede ser cero y debe ser no negativa.
    Devuelve ``(positions, velocities, masses)`` en el orden del archivo:
    dos listas de vectores de tres floats y una lista de masas float.

    Lanza ValueError si el contenido es inválido o no contiene partículas.
    Los errores de fila indican su número de línea. Propaga OSError si
    falla la apertura o lectura, incluido FileNotFoundError.
    """
    positions = []
    velocities = []
    masses = []
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            columns = line.split()
            if not columns:
                continue
            if len(columns) != 7:
                raise ValueError(
                    f"Línea {line_number}: se esperaban 7 columnas, "
                    f"se encontraron {len(columns)}."
                )
            try:
                values = [float(column) for column in columns]
            except ValueError as error:
                raise ValueError(f"Línea {line_number}: valor no numérico.") from error
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Línea {line_number}: los valores deben ser finitos.")
            if values[6] < 0:
                raise ValueError(f"Línea {line_number}: la masa no puede ser negativa.")

            positions.append(values[:3])
            velocities.append(values[3:6])
            masses.append(values[6])

    if not positions:
        raise ValueError("El archivo no contiene partículas.")
    return positions, velocities, masses


def generate_initial_conditions(particle_count, seed, bounds=((0.0, 1.0),) * 3):
    if isinstance(particle_count, bool) or not isinstance(particle_count, int) or particle_count <= 0:
        raise ValueError("particle_count debe ser un entero positivo.")
    if isinstance(seed, bool) or not isinstance(seed, int) or not -(2**63) <= seed < 2**63:
        raise ValueError("seed debe ser un entero con signo de 64 bits.")
    if len(bounds) != 3:
        raise ValueError("bounds debe contener tres pares de límites.")
    normalized_bounds = []
    for axis_bounds in bounds:
        if len(axis_bounds) != 2:
            raise ValueError("Cada eje debe tener límite inferior y superior.")
        lower, upper = map(float, axis_bounds)
        if (not math.isfinite(lower) or not math.isfinite(upper) or lower > upper
                or not math.isfinite(upper - lower)):
            raise ValueError("Los límites deben ser finitos y lower <= upper.")
        normalized_bounds.append((lower, upper))

    if normalized_bounds == [(0.0, 1.0)] * 3:
        positions, velocities, masses = generate_particles(particle_count, seed)
    else:
        generator = random.Random(seed)
        positions = [
            [lower + generator.random() * (upper - lower) for lower, upper in normalized_bounds]
            for _ in range(particle_count)
        ]
        velocities = [[0.0, 0.0, 0.0] for _ in range(particle_count)]
        masses = [1.0 / particle_count] * particle_count
    return {
        "count": particle_count,
        "seed": seed,
        "bounds": normalized_bounds,
        "positions": positions,
        "velocities": velocities,
        "masses": masses,
    }


def write_initial_conditions(path, particle_count, seed, bounds=((0.0, 1.0),) * 3):
    state = generate_initial_conditions(particle_count, seed, bounds)
    path = Path(path)
    with path.open("w", encoding="ascii", newline="\n") as output:
        output.write(f"{MAGIC}\n")
        output.write(f"N {state['count']}\n")
        output.write(f"SEED {state['seed']}\n")
        limits = [pair[0] for pair in state["bounds"]]
        limits.extend(pair[1] for pair in state["bounds"])
        output.write("BOUNDS " + " ".join(format(value, ".17g") for value in limits) + "\n")
        output.write("DATA\n")
        for index, (position, velocity, mass) in enumerate(
            zip(state["positions"], state["velocities"], state["masses"])
        ):
            values = (*position, *velocity, mass)
            output.write(
                str(index) + " " + " ".join(format(value, ".17g") for value in values) + "\n"
            )
        output.write("END\n")
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--bounds", type=float, nargs=6,
        metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
        default=(0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
    )
    args = parser.parse_args(argv)
    lower = args.bounds[:3]
    upper = args.bounds[3:]
    bounds = tuple((lower[axis], upper[axis]) for axis in range(3))
    write_initial_conditions(args.output, args.n, args.seed, bounds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
