"""Integración temporal secuencial Kick-Drift-Kick para partículas 3D."""

import math
from numbers import Real

from python.sequential.barnes_hut import compute_accelerations as barnes_hut_accelerations
from python.sequential.direct_force import compute_accelerations as direct_accelerations
from python.sequential.octree import Octree


def _finite_real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} debe ser un número real.")
    try:
        value = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{name} debe poder representarse como float finito.") from error
    if not math.isfinite(value):
        raise ValueError(f"{name} debe ser finito.")
    return value


def _validate_state(positions, velocities, masses):
    for name, values in (("positions", positions), ("velocities", velocities), ("masses", masses)):
        if isinstance(values, (str, bytes)):
            raise TypeError(f"{name} debe ser una secuencia numérica.")
        try:
            len(values)
        except TypeError as error:
            raise TypeError(f"{name} debe ser una secuencia numérica.") from error
    if len(positions) != len(velocities) or len(positions) != len(masses):
        raise ValueError("positions, velocities y masses deben tener la misma longitud.")

    copied_positions = []
    copied_velocities = []
    copied_masses = []
    for name, vectors, destination in (
        ("posición", positions, copied_positions),
        ("velocidad", velocities, copied_velocities),
    ):
        for index, vector in enumerate(vectors):
            if isinstance(vector, (str, bytes)):
                raise TypeError(f"La {name} {index} debe contener tres coordenadas.")
            try:
                if len(vector) != 3:
                    raise ValueError(f"La {name} {index} debe contener exactamente tres coordenadas.")
            except TypeError as error:
                raise TypeError(f"La {name} {index} debe contener tres coordenadas.") from error
            destination.append([
                _finite_real(value, f"Componente {axis} de la {name} {index}")
                for axis, value in enumerate(vector)
            ])
    for index, mass in enumerate(masses):
        mass = _finite_real(mass, f"La masa {index}")
        if mass < 0:
            raise ValueError(f"La masa {index} no puede ser negativa.")
        copied_masses.append(mass)
    return copied_positions, copied_velocities, copied_masses


def _checked_accelerations(positions, masses, method, G, epsilon, theta):
    if method == "direct":
        values = direct_accelerations(positions, masses, G=G, epsilon=epsilon)
    else:
        # El árbol se reconstruye para cada geometría actualizada.
        tree = Octree(positions, masses)
        values = barnes_hut_accelerations(tree, theta=theta, G=G, epsilon=epsilon)
    if len(values) != len(positions):
        raise ValueError("El cálculo de aceleraciones devolvió una cantidad inválida.")
    result = []
    for index, vector in enumerate(values):
        if len(vector) != 3:
            raise ValueError(f"La aceleración {index} debe contener tres componentes.")
        result.append([
            _finite_real(value, f"Componente {axis} de la aceleración {index}")
            for axis, value in enumerate(vector)
        ])
    return result


def integrate(positions, velocities, masses, dt, steps, method, *, epsilon, theta=None, G=1.0,
              observer=None):
    """Integra y devuelve copias de ``(positions, velocities)`` al tiempo final.

    ``method`` es ``"direct"`` o ``"barnes_hut"``. Barnes-Hut requiere
    ``theta``; ``epsilon`` siempre se especifica explícitamente. ``G`` conserva
    el valor predeterminado establecido por los módulos de fuerza del proyecto.
    El observador opcional recibe (paso, posiciones, velocidades, masas)
    después de cada kick final. Los datos prestados son de solo lectura.
    """
    dt = _finite_real(dt, "dt")
    if dt <= 0:
        raise ValueError("dt debe ser mayor que cero.")
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise TypeError("steps debe ser un entero no negativo.")
    if steps < 0:
        raise ValueError("steps debe ser un entero no negativo.")
    if method not in ("direct", "barnes_hut"):
        raise ValueError("method debe ser 'direct' o 'barnes_hut'.")
    G = _finite_real(G, "G")
    epsilon = _finite_real(epsilon, "epsilon")
    if G <= 0 or epsilon <= 0:
        raise ValueError("G y epsilon deben ser mayores que cero.")
    if method == "barnes_hut":
        if theta is None:
            raise ValueError("theta es obligatorio para Barnes-Hut.")
        theta = _finite_real(theta, "theta")
        if theta < 0:
            raise ValueError("theta debe ser no negativo.")
    elif theta is not None:
        theta = _finite_real(theta, "theta")
        if theta < 0:
            raise ValueError("theta debe ser no negativo.")

    positions, velocities, masses = _validate_state(positions, velocities, masses)
    if steps == 0:
        return positions, velocities

    accelerations = _checked_accelerations(positions, masses, method, G, epsilon, theta)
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
        next_accelerations = _checked_accelerations(
            next_positions, masses, method, G, epsilon, theta
        )
        next_velocities = [
            [half_velocities[i][axis] + half_dt * next_accelerations[i][axis] for axis in range(3)]
            for i in range(len(positions))
        ]
        positions, velocities, accelerations = next_positions, next_velocities, next_accelerations
        if observer is not None:
            observer(step, positions, velocities, masses)

    if any(not math.isfinite(value) for vector in positions + velocities for value in vector):
        raise ValueError("La integración produjo posiciones o velocidades no finitas.")
    return positions, velocities
