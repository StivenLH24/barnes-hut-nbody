"""Construcción secuencial de un octree 3D para Barnes-Hut.

El árbol se construye desde cero para cada conjunto de posiciones. La
configuración inicial usa una capacidad de hoja de 1 y profundidad máxima de
32; esta profundidad es provisional y configurable. ``min_cell_size`` no
limita la construcción cuando vale ``None``.

Este módulo solo construye y agrega el árbol. Todavía no implementa el
recorrido de fuerzas ni el integrador temporal.
"""

from dataclasses import dataclass, field
import math
from numbers import Real


def _finite_real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} debe ser un número real.")
    try:
        value = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{name} no se puede representar como un float finito.") from error
    if not math.isfinite(value):
        raise ValueError(f"{name} debe ser finito.")
    return value


@dataclass
class OctreeNode:
    """Una celda cúbica y su intervalo contiguo en la permutación del árbol."""

    center: tuple
    size: float
    start: int
    end: int
    depth: int
    children: list = field(default_factory=lambda: [None] * 8)
    mass: float = 0.0
    center_of_mass: tuple = (0.0, 0.0, 0.0)

    @property
    def is_leaf(self):
        return all(child is None for child in self.children)

    @property
    def particle_count(self):
        return self.end - self.start


class Octree:
    """Octree 3D con permutación estable de índices originales."""

    def __init__(
        self,
        positions,
        masses,
        max_leaf_size=1,
        max_depth=32,
        min_cell_size=None,
    ):
        if len(positions) != len(masses):
            raise ValueError("La cantidad de posiciones debe coincidir con la cantidad de masas.")
        if isinstance(max_leaf_size, bool) or not isinstance(max_leaf_size, int) or max_leaf_size < 1:
            raise ValueError("max_leaf_size debe ser un entero positivo.")
        if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
            raise ValueError("max_depth debe ser un entero no negativo.")
        if min_cell_size is not None:
            min_cell_size = _finite_real(min_cell_size, "min_cell_size")
            if min_cell_size <= 0:
                raise ValueError("min_cell_size debe ser positivo o None.")

        self.positions = tuple(self._validate_position(position, index) for index, position in enumerate(positions))
        self.masses = tuple(
            self._validate_mass(mass, index) for index, mass in enumerate(masses)
        )
        self.max_leaf_size = max_leaf_size
        self.max_depth = max_depth
        self.min_cell_size = min_cell_size
        self.num_particles = len(self.positions)
        self.permutation = list(range(self.num_particles))
        self.inverse_permutation = list(range(self.num_particles))
        self.root = None

        if self.num_particles == 0:
            return

        center, size = self._root_cube(self.positions)
        self.root = OctreeNode(center, size, 0, self.num_particles, 0)
        scratch = [0] * self.num_particles
        self._build_node(self.root, scratch)
        self._aggregate(self.root)
        self._refresh_inverse_permutation()

    @staticmethod
    def _validate_position(position, index):
        try:
            if len(position) != 3:
                raise ValueError(f"La posición {index} debe contener exactamente tres coordenadas.")
        except TypeError as error:
            raise TypeError(f"La posición {index} debe ser una secuencia de tres coordenadas.") from error
        return tuple(_finite_real(value, f"Coordenada {axis} de la posición {index}")
                     for axis, value in enumerate(position))

    @staticmethod
    def _validate_mass(mass, index):
        mass = _finite_real(mass, f"Masa {index}")
        if mass < 0:
            raise ValueError(f"La masa {index} no puede ser negativa.")
        return mass

    @staticmethod
    def _root_cube(positions):
        lower = tuple(min(position[axis] for position in positions) for axis in range(3))
        upper = tuple(max(position[axis] for position in positions) for axis in range(3))
        spans = tuple(upper[axis] - lower[axis] for axis in range(3))
        if not all(math.isfinite(span) for span in spans):
            raise ValueError("La extensión de las posiciones no cabe en un cubo float finito.")

        midpoint = tuple(lower[axis] / 2.0 + upper[axis] / 2.0 for axis in range(3))
        # Cada eje necesita un ancho mínimo que produzca límites distintos a
        # su centro representable. Esto también cubre ejes planos en datos
        # cuyo valor absoluto es grande.
        distinguishable_sizes = tuple(2.0 * math.ulp(abs(value)) for value in midpoint)
        size = max(max(spans), *distinguishable_sizes)
        if max(spans) == 0.0 and max(abs(value) for position in positions for value in position) <= 1.0:
            # Respaldo geométrico independiente de epsilon gravitacional.
            size = max(size, 1.0)

        while True:
            if not math.isfinite(size) or size <= 0.0:
                raise ValueError("No se pudo representar un cubo raíz con lado finito y positivo.")
            half_size = size / 2.0
            if half_size == 0.0:
                expanded_size = math.nextafter(size, math.inf)
                if expanded_size == size or not math.isfinite(expanded_size):
                    raise ValueError("El lado del cubo raíz no es representable.")
                size = expanded_size
                continue

            center = []
            lower_corner = []
            upper_corner = []
            for axis in range(3):
                coordinate_center = midpoint[axis]
                low = coordinate_center - half_size
                high = coordinate_center + half_size

                # Si el punto medio desborda en un borde, ancla la celda al
                # límite de datos correspondiente y vuelve a calcular ambos.
                if not math.isfinite(low):
                    coordinate_center = lower[axis] + half_size
                if not math.isfinite(high):
                    coordinate_center = upper[axis] - half_size
                low = coordinate_center - half_size
                high = coordinate_center + half_size
                if not all(math.isfinite(value) for value in (coordinate_center, low, high)):
                    raise ValueError(
                        "No es posible construir límites finitos para el cubo raíz."
                    )
                center.append(coordinate_center)
                lower_corner.append(low)
                upper_corner.append(high)

            if all(
                lower_corner[axis] <= lower[axis]
                and upper_corner[axis] >= upper[axis]
                and lower_corner[axis] < upper_corner[axis]
                for axis in range(3)
            ):
                return tuple(center), size
            expanded_size = math.nextafter(size, math.inf)
            if expanded_size == size or not math.isfinite(expanded_size):
                raise ValueError("No se pudo ampliar el cubo raíz para contener las posiciones.")
            size = expanded_size

    @staticmethod
    def _finite_cube_limits(center, size):
        if not math.isfinite(size) or size <= 0.0:
            return None
        half_size = size / 2.0
        if not math.isfinite(half_size) or half_size <= 0.0:
            return None
        lower = []
        upper = []
        for coordinate in center:
            if not math.isfinite(coordinate):
                return None
            low = coordinate - half_size
            high = coordinate + half_size
            if not math.isfinite(low) or not math.isfinite(high) or low >= high:
                return None
            lower.append(low)
            upper.append(high)
        return tuple(lower), tuple(upper)

    @staticmethod
    def _child_center(center, size, octant):
        offset = size / 4.0
        return tuple(
            center[axis] + (offset if octant & (1 << axis) else -offset)
            for axis in range(3)
        )

    @staticmethod
    def _octant(position, center):
        return sum((1 << axis) for axis in range(3) if position[axis] >= center[axis])

    def _can_split_geometrically(self, node):
        child_size = node.size / 2.0
        offset = node.size / 4.0
        if child_size <= 0.0 or child_size == node.size or offset == 0.0:
            return False
        # Rechaza la división si cualquiera de los ocho hijos tendría un
        # centro o unos límites no finitos, o si un eje no puede dividirse
        # de forma distinguible en la precisión de float.
        for octant in range(8):
            child_center = self._child_center(node.center, node.size, octant)
            if not all(math.isfinite(value) for value in child_center):
                return False
            if self._finite_cube_limits(child_center, child_size) is None:
                return False
        return all(
            node.center[axis] - offset < node.center[axis]
            and node.center[axis] + offset > node.center[axis]
            for axis in range(3)
        )

    def _build_node(self, node, scratch):
        count = node.particle_count
        if count <= self.max_leaf_size or node.depth >= self.max_depth:
            return
        if self.min_cell_size is not None and node.size <= self.min_cell_size:
            return
        if not self._can_split_geometrically(node):
            return

        # Posiciones exactamente coincidentes no pueden separarse en octantes.
        first_position = self.positions[self.permutation[node.start]]
        if all(
            self.positions[self.permutation[position_index]] == first_position
            for position_index in range(node.start + 1, node.end)
        ):
            return

        counts = [0] * 8
        octants = [0] * count
        for offset, permuted_index in enumerate(range(node.start, node.end)):
            octant = self._octant(self.positions[self.permutation[permuted_index]], node.center)
            octants[offset] = octant
            counts[octant] += 1

        starts = [node.start] * 8
        cursor = node.start
        for octant in range(8):
            starts[octant] = cursor
            cursor += counts[octant]
        write_positions = starts.copy()
        for offset, octant in enumerate(octants):
            original_index = self.permutation[node.start + offset]
            scratch[write_positions[octant]] = original_index
            write_positions[octant] += 1
        self.permutation[node.start:node.end] = scratch[node.start:node.end]

        child_size = node.size / 2.0
        for octant, child_count in enumerate(counts):
            if child_count == 0:
                continue
            child_start = starts[octant]
            child_end = child_start + child_count
            child = OctreeNode(
                self._child_center(node.center, node.size, octant),
                child_size,
                child_start,
                child_end,
                node.depth + 1,
            )
            node.children[octant] = child
            self._build_node(child, scratch)

    def _aggregate(self, node):
        if node.is_leaf:
            entries = (
                (self.masses[self.permutation[index]], self.positions[self.permutation[index]])
                for index in range(node.start, node.end)
            )
            entries = list(entries)
            particle_positions = [position for _, position in entries]
        else:
            child_bounds = []
            for child in node.children:
                if child is not None:
                    child_bounds.append(self._aggregate(child))
            entries = (
                (child.mass, child.center_of_mass)
                for child in node.children
                if child is not None
            )
            entries = list(entries)
            particle_lower = tuple(min(bounds[0][axis] for bounds in child_bounds) for axis in range(3))
            particle_upper = tuple(max(bounds[1][axis] for bounds in child_bounds) for axis in range(3))

        if node.is_leaf:
            particle_lower = tuple(min(position[axis] for position in particle_positions) for axis in range(3))
            particle_upper = tuple(max(position[axis] for position in particle_positions) for axis in range(3))
        try:
            node.mass = math.fsum(mass for mass, _ in entries)
        except OverflowError as error:
            raise ValueError("La masa total del nodo no cabe en un float finito.") from error
        if not math.isfinite(node.mass):
            raise ValueError("La masa total del nodo no es finita.")
        if node.mass == 0.0:
            # Respaldo geométrico; no es un centro de masa físico.
            node.center_of_mass = node.center
            return particle_lower, particle_upper

        weighted_entries = [entry for entry in entries if entry[0] > 0.0]
        max_mass = max(mass for mass, _ in weighted_entries)
        scaled_masses = [mass / max_mass for mass, _ in weighted_entries]
        scaled_total = math.fsum(scaled_masses)
        node.center_of_mass = tuple(
            self._weighted_coordinate(
                weighted_entries,
                scaled_masses,
                scaled_total,
                axis,
                (particle_lower[axis], particle_upper[axis]),
            )
            for axis in range(3)
        )
        return particle_lower, particle_upper

    @staticmethod
    def _weighted_coordinate(entries, scaled_masses, scaled_total, axis, coordinate_bounds=None):
        reference = entries[0][1][axis]
        differences = [center[axis] - reference for _, center in entries]
        if all(math.isfinite(difference) for difference in differences):
            difference_scale = max(abs(difference) for difference in differences)
            if difference_scale == 0.0:
                result = reference
            else:
                normalized_difference = math.fsum(
                    scaled_mass * (difference / difference_scale)
                    for scaled_mass, difference in zip(scaled_masses, differences)
                ) / scaled_total
                result = reference + normalized_difference * difference_scale
        else:
            # Diferencias entre extremos de signo opuesto pueden desbordar;
            # en ese caso normaliza las coordenadas absolutas.
            coordinate_scale = max(abs(center[axis]) for _, center in entries)
            normalized_sum = math.fsum(
                scaled_mass * (center[axis] / coordinate_scale)
                for scaled_mass, (_, center) in zip(scaled_masses, entries)
            )
            result = (normalized_sum / scaled_total) * coordinate_scale
        if not math.isfinite(result):
            raise ValueError("El centro de masa calculado no es finito.")
        if coordinate_bounds is None:
            coordinates = [center[axis] for _, center in entries]
            lower_bound, upper_bound = min(coordinates), max(coordinates)
        else:
            lower_bound, upper_bound = coordinate_bounds
        if result < lower_bound or result > upper_bound:
            raise ValueError("El centro de masa calculado queda fuera del intervalo de coordenadas.")
        return result

    def _refresh_inverse_permutation(self):
        for permuted_position, original_index in enumerate(self.permutation):
            self.inverse_permutation[original_index] = permuted_position

    def contains(self, node, original_index):
        """Return whether a node's interval contains an original particle index."""
        if not 0 <= original_index < self.num_particles:
            raise IndexError("El índice de partícula está fuera de rango.")
        permuted_position = self.inverse_permutation[original_index]
        return node.start <= permuted_position < node.end
