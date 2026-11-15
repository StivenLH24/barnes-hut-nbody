"""Recorrido secuencial Barnes-Hut para calcular aceleraciones 3D."""

import math
import sys
from numbers import Real

from python.sequential.octree import Octree, OctreeNode


def _validate_parameter(value, name, minimum, strict_minimum=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} debe ser un número real.")
    try:
        value = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{name} no se puede representar como un float finito.") from error
    if not math.isfinite(value):
        raise ValueError(f"{name} debe ser finito.")
    is_below_minimum = value <= minimum if strict_minimum else value < minimum
    if is_below_minimum:
        relation = "mayor que cero" if strict_minimum else "no negativo"
        raise ValueError(f"{name} debe ser {relation}.")
    return value


def _validate_tree(tree):
    if not isinstance(tree, Octree):
        raise TypeError("tree debe ser una instancia de Octree.")

    try:
        count = tree.num_particles
        positions = tree.positions
        masses = tree.masses
        permutation = tree.permutation
        inverse = tree.inverse_permutation
        root = tree.root
    except AttributeError as error:
        raise ValueError("El objeto Octree está incompleto o no es válido.") from error

    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("El número de partículas del Octree no es válido.")
    if any(len(values) != count for values in (positions, masses, permutation, inverse)):
        raise ValueError("Las estructuras del Octree no coinciden con su número de partículas.")

    for index, position in enumerate(positions):
        if len(position) != 3 or any(not math.isfinite(value) for value in position):
            raise ValueError(f"La posición {index} del Octree no es válida.")
    if any(not math.isfinite(mass) or mass < 0 for mass in masses):
        raise ValueError("Las masas del Octree no son válidas.")

    if sorted(permutation) != list(range(count)):
        raise ValueError("La permutación de índices del Octree no es válida.")
    for permuted_index, original_index in enumerate(permutation):
        if inverse[original_index] != permuted_index:
            raise ValueError("El mapa inverso del Octree no coincide con su permutación.")

    if count == 0:
        if root is not None:
            raise ValueError("Un Octree vacío debe tener raíz None.")
        return
    if not isinstance(root, OctreeNode) or root.start != 0 or root.end != count:
        raise ValueError("La raíz del Octree no cubre todas las partículas.")

    def validate_node(node, parent_depth=None):
        if not isinstance(node, OctreeNode):
            raise ValueError("El Octree contiene un nodo inválido.")
        if not (0 <= node.start < node.end <= count):
            raise ValueError("Un nodo tiene un intervalo inválido.")
        if parent_depth is not None and node.depth != parent_depth + 1:
            raise ValueError("La profundidad de un nodo no coincide con su padre.")
        if (
            not math.isfinite(node.size)
            or node.size <= 0
            or len(node.center) != 3
            or any(not math.isfinite(value) for value in node.center)
            or not math.isfinite(node.mass)
            or node.mass < 0
            or len(node.center_of_mass) != 3
            or any(not math.isfinite(value) for value in node.center_of_mass)
            or len(node.children) != 8
        ):
            raise ValueError("Un nodo contiene propiedades numéricas inválidas.")

        if node.is_leaf:
            return
        cursor = node.start
        for child in node.children:
            if child is None:
                continue
            validate_node(child, node.depth)
            if child.start != cursor:
                raise ValueError("Los intervalos de los hijos no particionan su nodo.")
            cursor = child.end
        if cursor != node.end:
            raise ValueError("Los intervalos de los hijos no cubren su nodo.")

    validate_node(root)


def _leaf_particle_indices(tree, node, target_index):
    """Yield leaf particle indices except the target's original index."""
    for permuted_index in range(node.start, node.end):
        source_index = tree.permutation[permuted_index]
        if source_index != target_index:
            yield source_index


def _log_softened_distance(dx, dy, dz, epsilon):
    scale = max(abs(dx), abs(dy), abs(dz), epsilon)
    normalized_squared = math.fsum(
        (component / scale) ** 2 for component in (dx, dy, dz, epsilon)
    )
    return math.log(scale) + 0.5 * math.log(normalized_squared)


def _plummer_component(displacement, source_mass, G, log_softened_distance):
    if displacement == 0.0 or source_mass == 0.0:
        return 0.0
    log_magnitude = (
        math.log(G)
        + math.log(source_mass)
        + math.log(abs(displacement))
        - 3.0 * log_softened_distance
    )
    if log_magnitude > math.log(sys.float_info.max):
        raise ValueError("La aceleración calculada no cabe en un float finito.")
    try:
        magnitude = math.exp(log_magnitude)
    except OverflowError as error:
        raise ValueError("La aceleración calculada no cabe en un float finito.") from error
    if not math.isfinite(magnitude):
        raise ValueError("La aceleración calculada no es finita.")
    return math.copysign(magnitude, displacement)


def _source_components(target_position, source_position, source_mass, G, epsilon):
    displacement = tuple(
        source_position[axis] - target_position[axis] for axis in range(3)
    )
    if any(not math.isfinite(value) for value in displacement):
        raise ValueError("La separación entre partículas no es representable como float finito.")
    log_distance = _log_softened_distance(*displacement, epsilon)
    return tuple(
        _plummer_component(component, source_mass, G, log_distance)
        for component in displacement
    )


def _node_is_accepted(node, target_position, theta):
    displacement = tuple(
        node.center_of_mass[axis] - target_position[axis] for axis in range(3)
    )
    if any(not math.isfinite(value) for value in displacement):
        raise ValueError("La distancia al centro de masa no es representable como float finito.")
    distance = math.hypot(*displacement)
    if distance == 0.0:
        return False
    ratio = node.size / distance
    return ratio < theta


def compute_accelerations(tree, theta, G=1.0, epsilon=0.01):
    """Calcula aceleraciones Barnes-Hut en el orden original de partículas.

    La función solo evalúa fuerzas: no modifica posiciones, masas ni el árbol.
    ``theta`` usa el criterio de apertura ``s / d < theta``.
    """
    _validate_tree(tree)
    theta = _validate_parameter(theta, "theta", 0.0)
    G = _validate_parameter(G, "G", 0.0, strict_minimum=True)
    epsilon = _validate_parameter(epsilon, "epsilon", 0.0, strict_minimum=True)

    accelerations = []
    for target_index, target_position in enumerate(tree.positions):
        component_terms = [[], [], []]
        if tree.root is not None:
            stack = [tree.root]
            while stack:
                node = stack.pop()
                if node.mass == 0.0:
                    continue

                contains_target = tree.contains(node, target_index)
                if node.is_leaf:
                    for source_index in _leaf_particle_indices(tree, node, target_index):
                        source_components = _source_components(
                            target_position,
                            tree.positions[source_index],
                            tree.masses[source_index],
                            G,
                            epsilon,
                        )
                        for axis, component in enumerate(source_components):
                            component_terms[axis].append(component)
                elif not contains_target and _node_is_accepted(node, target_position, theta):
                    source_components = _source_components(
                        target_position,
                        node.center_of_mass,
                        node.mass,
                        G,
                        epsilon,
                    )
                    for axis, component in enumerate(source_components):
                        component_terms[axis].append(component)
                else:
                    stack.extend(
                        child for child in reversed(node.children) if child is not None
                    )

        try:
            acceleration = [math.fsum(terms) for terms in component_terms]
        except OverflowError as error:
            raise ValueError("La aceleración resultante no cabe en un float finito.") from error
        if any(not math.isfinite(component) for component in acceleration):
            raise ValueError("La aceleración resultante no es finita.")
        accelerations.append(acceleration)
    return accelerations
