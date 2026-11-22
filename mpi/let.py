"""Tipado de fuentes remotas que pueden formar parte de un LET.

Los registros son valores independientes: no contienen ni serializan nodos del
octree. Coordenadas y tamaños usan las unidades de longitud de la simulación;
masas usan las unidades de masa del modelo. ``owner_rank`` es el rango MPI que
posee la fuente, y ``global_id`` es el identificador global original de una
partícula, nunca un offset local ni una posición de la permutación del árbol.

``to_buffer_fields`` produce campos planos con etiquetas y enteros separados de
los flotantes. El emisor de buffers podrá agrupar esos campos por tipo y rango
destino para ``alltoallv`` sin transportar objetos OctreeNode.
"""

from dataclasses import dataclass
from enum import IntEnum
import math
from numbers import Real
from typing import TypeAlias

from mpi.octree import LocalOctree


class LETRecordKind(IntEnum):
    """Etiquetas de tipo estables para las representaciones planas de los registros."""

    AGGREGATE_NODE = 1
    PARTICLE = 2


def _finite_float(value, field_name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{field_name} debe ser un número real.")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{field_name} debe poder representarse como float finito.") from error
    if not math.isfinite(result):
        raise ValueError(f"{field_name} debe ser finito.")
    return result


def _vector3(values, field_name):
    try:
        if isinstance(values, (str, bytes)) or len(values) != 3:
            raise ValueError(f"{field_name} debe tener exactamente tres componentes.")
    except TypeError as error:
        raise TypeError(f"{field_name} debe ser una secuencia de tres componentes.") from error
    return tuple(_finite_float(value, f"{field_name}[{axis}]") for axis, value in enumerate(values))


def _nonnegative_integer(value, field_name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} debe ser un entero.")
    if value < 0:
        raise ValueError(f"{field_name} debe ser no negativo.")
    return value


def _positive_finite(value, field_name):
    result = _finite_float(value, field_name)
    if result <= 0.0:
        raise ValueError(f"{field_name} debe ser mayor que cero.")
    return result


def _nonnegative_finite(value, field_name):
    result = _finite_float(value, field_name)
    if result < 0.0:
        raise ValueError(f"{field_name} debe ser no negativo.")
    return result


@dataclass(frozen=True)
class AggregateNodeRecord:
    """Fuente aproximada: multipolo monopolar de una celda cúbica remota.

    ``center`` es el centro geométrico de la celda, ``size`` su longitud de
    lado, ``mass`` la masa agregada y ``center_of_mass`` su centro de masa.
    ``owner_rank`` identifica el proceso que construyó el agregado.
    """

    center: tuple
    size: float
    mass: float
    center_of_mass: tuple
    owner_rank: int

    def __post_init__(self):
        object.__setattr__(self, "center", _vector3(self.center, "center"))
        object.__setattr__(self, "size", _positive_finite(self.size, "size"))
        object.__setattr__(self, "mass", _positive_finite(self.mass, "mass"))
        object.__setattr__(
            self, "center_of_mass", _vector3(self.center_of_mass, "center_of_mass")
        )
        object.__setattr__(self, "owner_rank", _nonnegative_integer(self.owner_rank, "owner_rank"))

    def to_buffer_fields(self):
        """Devuelve (tag, owner_rank, center[3], size, mass, center_of_mass[3])."""
        return (
            int(LETRecordKind.AGGREGATE_NODE),
            self.owner_rank,
            *self.center,
            self.size,
            self.mass,
            *self.center_of_mass,
        )


@dataclass(frozen=True)
class ParticleRecord:
    """Fuente exacta individual, identificada por su ID global original.

    ``position`` son coordenadas físicas, ``mass`` es la masa de la partícula;
    ``global_id`` no es un índice local ni un offset de la permutación.
    """

    global_id: int
    position: tuple
    mass: float
    owner_rank: int

    def __post_init__(self):
        object.__setattr__(self, "global_id", _nonnegative_integer(self.global_id, "global_id"))
        object.__setattr__(self, "position", _vector3(self.position, "position"))
        object.__setattr__(self, "mass", _nonnegative_finite(self.mass, "mass"))
        object.__setattr__(self, "owner_rank", _nonnegative_integer(self.owner_rank, "owner_rank"))

    def to_buffer_fields(self):
        """Devuelve (tag, owner_rank, global_id, position[3], mass)."""
        return (
            int(LETRecordKind.PARTICLE),
            self.owner_rank,
            self.global_id,
            *self.position,
            self.mass,
        )


LETRecord: TypeAlias = AggregateNodeRecord | ParticleRecord


def _validate_receiver_domain(receiver_domain):
    """Valida AABB como (límite inferior, límite superior); None indica dominio vacío."""
    if receiver_domain is None:
        return None
    try:
        if (
            isinstance(receiver_domain, (str, bytes))
            or len(receiver_domain) != 2
            or any(isinstance(side, (str, bytes)) or len(side) != 3 for side in receiver_domain)
        ):
            raise ValueError("receiver_domain debe contener dos vectores tridimensionales.")
    except TypeError as error:
        raise TypeError("receiver_domain debe ser una AABB de dos vectores tridimensionales.") from error

    lower = _vector3(receiver_domain[0], "receiver_domain.lower")
    upper = _vector3(receiver_domain[1], "receiver_domain.upper")
    if any(lower[axis] > upper[axis] for axis in range(3)):
        raise ValueError("Los límites inferiores de receiver_domain no pueden superar los superiores.")
    return lower, upper


def _node_intersects_aabb(node, receiver_domain):
    lower, upper = receiver_domain
    half_size = node.size / 2.0
    node_lower = tuple(node.center[axis] - half_size for axis in range(3))
    node_upper = tuple(node.center[axis] + half_size for axis in range(3))
    if any(not math.isfinite(value) for value in node_lower + node_upper):
        raise ValueError("Los límites geométricos del nodo deben ser finitos.")
    return all(
        node_lower[axis] <= upper[axis] and node_upper[axis] >= lower[axis]
        for axis in range(3)
    )


def _minimum_distance_to_aabb(point, receiver_domain):
    lower, upper = receiver_domain
    deltas = []
    for axis in range(3):
        if point[axis] < lower[axis]:
            deltas.append(lower[axis] - point[axis])
        elif point[axis] > upper[axis]:
            deltas.append(point[axis] - upper[axis])
        else:
            deltas.append(0.0)
    return math.hypot(*deltas)


def build_let_for_receiver(
    sender_tree: LocalOctree,
    receiver_domain,
    theta,
    owner_rank,
) -> tuple[LETRecord, ...]:
    """Genera las fuentes LET del árbol emisor necesarias para una AABB receptora.

    Los registros salen en orden determinista de recorrido por octante. Una
    AABB ``None`` representa un receptor vacío y produce una tupla vacía. Una
    hoja abierta produce partículas individuales usando la permutación local y
    traduce cada offset al ID global original. Las partículas de masa cero se
    conservan como ParticleRecord; solo los agregados requieren masa positiva.

    Las cajas de nodos que intersectan el dominio se abren siempre. Para nodos
    no intersectantes, se emite un agregado si ``size / d_min < theta`` con
    ``d_min`` medido desde el centro de masa hasta la AABB. Este criterio es
    conservador sobre todo el dominio receptor. Los nodos de masa cero siempre
    se abren para conservar sus partículas como fuentes individuales.
    """
    if not isinstance(sender_tree, LocalOctree):
        raise TypeError("sender_tree debe ser una instancia de LocalOctree.")
    theta = _finite_float(theta, "theta")
    if theta < 0.0:
        raise ValueError("theta debe ser no negativo.")
    owner_rank = _nonnegative_integer(owner_rank, "owner_rank")
    receiver_domain = _validate_receiver_domain(receiver_domain)
    if receiver_domain is None or sender_tree.root is None:
        return ()

    records: list[LETRecord] = []

    def visit(node):
        if _node_intersects_aabb(node, receiver_domain):
            accepted = False
        else:
            distance = _minimum_distance_to_aabb(node.center_of_mass, receiver_domain)
            accepted = (
                node.mass > 0.0
                and distance > 0.0
                and node.size / distance < theta
            )

        if accepted:
            records.append(AggregateNodeRecord(
                center=node.center,
                size=node.size,
                mass=node.mass,
                center_of_mass=node.center_of_mass,
                owner_rank=owner_rank,
            ))
            return

        if node.is_leaf:
            for permuted_position in range(node.start, node.end):
                local_index = sender_tree.permutation[permuted_position]
                mass = sender_tree.masses[local_index]
                records.append(ParticleRecord(
                    global_id=sender_tree.global_indices[local_index],
                    position=sender_tree.positions[local_index],
                    mass=mass,
                    owner_rank=owner_rank,
                ))
            return

        for child in node.children:
            if child is not None:
                visit(child)

    visit(sender_tree.root)
    return tuple(records)
