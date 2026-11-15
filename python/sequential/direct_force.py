
import math
from numbers import Real


def _validate_finite_real(value, name):
    """Validate a real numeric value, excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} debe ser un número real.")
    if not math.isfinite(value):
        raise ValueError(f"{name} debe ser finito.")


def compute_accelerations(positions, masses, G=1.0, epsilon=0.01):
    """
    Calcula la aceleración gravitacional de cada partícula
    mediante el método directo O(N²).
    """

    if len(positions) != len(masses):
        raise ValueError("La cantidad de posiciones debe coincidir con la cantidad de masas.")

    _validate_finite_real(G, "G")
    if G <= 0:
        raise ValueError("G debe ser mayor que cero.")

    _validate_finite_real(epsilon, "Epsilon")
    if epsilon <= 0:
        raise ValueError("Epsilon debe ser mayor que cero.")

    n = len(positions)

    for i, position in enumerate(positions):
        try:
            coordinate_count = len(position)
        except TypeError as error:
            raise TypeError(f"La posición {i} debe ser una secuencia de tres coordenadas.") from error
        if coordinate_count != 3:
            raise ValueError(f"La posición {i} debe contener exactamente tres coordenadas.")
        for axis, coordinate in enumerate(position):
            name = f"La coordenada {axis} de la posición {i}"
            _validate_finite_real(coordinate, name)

    for i, mass in enumerate(masses):
        _validate_finite_real(mass, f"La masa {i}")
        if mass < 0:
            raise ValueError(f"La masa {i} no puede ser negativa.")

    accelerations = [[0.0, 0.0, 0.0] for _ in range(n)]

    for i in range(n):
        for j in range(n):

            if i == j:
                continue

            dx = positions[j][0] - positions[i][0]
            dy = positions[j][1] - positions[i][1]
            dz = positions[j][2] - positions[i][2]

            distance_squared = dx**2 + dy**2 + dz**2

            softened_distance_squared = distance_squared + epsilon**2

            denominator = softened_distance_squared**1.5

            factor = G * masses[j] / denominator

            accelerations[i][0] += factor * dx
            accelerations[i][1] += factor * dy
            accelerations[i][2] += factor * dz

    return accelerations
