"""Construcción de un octree local con geometría cúbica global compartida.

Las partículas, masas, índices y nodos de ``LocalOctree`` pertenecen al proceso
actual. ``global_bounds`` y ``cube_center/cube_size`` son metadatos globales
distribuidos por la etapa Morton. No se reúnen partículas ni subárboles.
Precondición: todos los procesos que comparten la simulación reciben exactamente
los mismos límites globales. El constructor no realiza colectivas MPI para
verificarlo.
"""

from itertools import product

from mpi.partition import ParticleBlock
from python.sequential.octree import Octree, OctreeNode


def _validate_global_bounds(bounds):
    try:
        if len(bounds) != 2 or any(len(side) != 3 for side in bounds):
            raise ValueError
    except (TypeError, ValueError) as error:
        raise ValueError("global_bounds debe contener tres límites inferiores y superiores.") from error

    lower = Octree._validate_position(bounds[0], "límite inferior global")
    upper = Octree._validate_position(bounds[1], "límite superior global")
    if any(lower[axis] > upper[axis] for axis in range(3)):
        raise ValueError("Los límites inferiores globales no pueden superar los superiores.")
    return lower, upper


def global_cube(bounds):
    """Deriva un cubo finito común que contiene la caja global rectangular."""
    lower, upper = _validate_global_bounds(bounds)
    corners = tuple(product(*((lower[axis], upper[axis]) for axis in range(3))))
    return Octree._root_cube(corners)


class LocalOctree(Octree):
    """Octree de las partículas locales usando el cubo global común.

    Reutiliza el nodo, la partición estable, las protecciones geométricas y la
    agregación del octree secuencial. ``permutation`` contiene offsets locales;
    ``global_indices`` traduce cada offset local a su índice global original.
    """

    def __init__(self, block, max_leaf_size=1, max_depth=32, min_cell_size=None):
        if not isinstance(block, ParticleBlock):
            raise TypeError("block debe ser un ParticleBlock.")
        if isinstance(max_leaf_size, bool) or not isinstance(max_leaf_size, int) or max_leaf_size < 1:
            raise ValueError("max_leaf_size debe ser un entero positivo.")
        if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
            raise ValueError("max_depth debe ser un entero no negativo.")
        if min_cell_size is not None:
            min_cell_size = Octree._validate_mass(min_cell_size, "min_cell_size")
            if min_cell_size <= 0:
                raise ValueError("min_cell_size debe ser positivo o None.")

        self.global_bounds = _validate_global_bounds(block.bounds)
        self.cube_center, self.cube_size = global_cube(self.global_bounds)
        if (
            isinstance(block.global_count, bool)
            or not isinstance(block.global_count, int)
            or block.global_count < 0
        ):
            raise ValueError("global_count debe ser un entero no negativo.")
        self.positions = tuple(
            Octree._validate_position(position, index)
            for index, position in enumerate(block.positions)
        )
        self.masses = tuple(
            Octree._validate_mass(mass, index) for index, mass in enumerate(block.masses)
        )
        self.global_indices = tuple(block.indices)
        self.max_leaf_size = max_leaf_size
        self.max_depth = max_depth
        self.min_cell_size = min_cell_size
        self.num_particles = len(self.positions)

        if not (
            len(self.masses) == len(self.global_indices) == len(block.velocities)
        ):
            raise ValueError("Las estructuras locales del ParticleBlock deben tener igual longitud.")
        if len(set(self.global_indices)) != len(self.global_indices):
            raise ValueError("Los índices globales locales deben ser únicos.")
        if any(
            isinstance(index, bool)
            or not isinstance(index, int)
            or index < 0
            or index >= block.global_count
            for index in self.global_indices
        ):
            raise ValueError("Un índice local está fuera del rango global.")
        self._global_to_local = {
            global_index: local_index
            for local_index, global_index in enumerate(self.global_indices)
        }
        for index, position in enumerate(self.positions):
            if any(
                position[axis] < self.global_bounds[0][axis]
                or position[axis] > self.global_bounds[1][axis]
                for axis in range(3)
            ):
                raise ValueError(f"La posición local {index} queda fuera de global_bounds.")

        self.permutation = list(range(self.num_particles))
        self.inverse_permutation = list(range(self.num_particles))
        self.root = None
        if self.num_particles == 0:
            return

        self.root = OctreeNode(self.cube_center, self.cube_size, 0, self.num_particles, 0)
        scratch = [0] * self.num_particles
        self._build_node(self.root, scratch)
        self._aggregate(self.root)
        self._refresh_inverse_permutation()

    def global_index(self, local_index):
        """Devuelve el índice global del offset original dentro del bloque local."""
        if isinstance(local_index, bool) or not isinstance(local_index, int):
            raise TypeError("local_index debe ser un entero.")
        if not 0 <= local_index < self.num_particles:
            raise IndexError("El índice local está fuera de rango.")
        return self.global_indices[local_index]

    def local_index_for_global(self, global_index):
        """Devuelve el offset local original, o ``None`` si este rango no lo posee."""
        if isinstance(global_index, bool) or not isinstance(global_index, int):
            raise TypeError("global_index debe ser un entero.")
        return self._global_to_local.get(global_index)

    def permuted_position_for_local(self, local_index):
        """Devuelve la posición actual del offset local usando inverse_permutation."""
        if isinstance(local_index, bool) or not isinstance(local_index, int):
            raise TypeError("local_index debe ser un entero.")
        if not 0 <= local_index < self.num_particles:
            raise IndexError("El índice local está fuera de rango.")
        return self.inverse_permutation[local_index]

    def permuted_position_for_global(self, global_index):
        """Traduce un ID global a posición permutada, o ``None`` si es remoto."""
        local_index = self.local_index_for_global(global_index)
        if local_index is None:
            return None
        return self.permuted_position_for_local(local_index)

    def global_index_at_permuted_position(self, permuted_position):
        """Traduce una posición de la permutación del árbol al índice global."""
        if isinstance(permuted_position, bool) or not isinstance(permuted_position, int):
            raise TypeError("permuted_position debe ser un entero.")
        if not 0 <= permuted_position < self.num_particles:
            raise IndexError("La posición permutada está fuera de rango.")
        local_index = self.permutation[permuted_position]
        return self.global_indices[local_index]
