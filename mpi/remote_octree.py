"""Jerarquía local de fuentes recibidas mediante LET.

Cada registro LET aparece exactamente una vez en una hoja. Los agregados
recibidos se tratan como monopolos con soporte en su caja geométrica original;
los nodos construidos aquí combinan masa y centro de masa y envuelven todos los
soportes descendientes con una caja cúbica conservadora.
"""

from dataclasses import dataclass, field
from itertools import repeat
import math
from numbers import Real
import sys

from mpi.let import AggregateNodeRecord, ParticleRecord
from python.sequential.barnes_hut import (
    _log_softened_distance,
    _node_is_accepted,
    _source_components,
    _validate_parameter,
)


REMOTE_KERNELS = ("baseline", "precomputed")
_LOG_FLOAT_MAX = math.log(sys.float_info.max)


def resolve_remote_kernel(remote_kernel, remote_method="tree"):
    """Resuelve el kernel efectivo y valida su compatibilidad con el método."""
    if remote_kernel is None:
        return "precomputed" if remote_method == "tree" else "baseline"
    if remote_kernel not in REMOTE_KERNELS:
        raise ValueError("remote_kernel debe ser 'baseline' o 'precomputed'.")
    if remote_kernel == "precomputed" and remote_method != "tree":
        raise ValueError("remote_kernel='precomputed' requiere remote_method='tree'.")
    return remote_kernel


def _source_components_precomputed(target_position, source_position, source_mass,
                                   log_prefactor, epsilon):
    displacement = tuple(
        source_position[axis] - target_position[axis] for axis in range(3)
    )
    if any(not math.isfinite(value) for value in displacement):
        raise ValueError("La separación entre partículas no es representable como float finito.")
    triple_log_distance = 3.0 * _log_softened_distance(*displacement, epsilon)
    values = []
    for component in displacement:
        if component == 0.0 or source_mass == 0.0:
            values.append(0.0)
            continue
        log_magnitude = log_prefactor + math.log(abs(component)) - triple_log_distance
        if log_magnitude > _LOG_FLOAT_MAX:
            raise ValueError("La aceleración calculada no cabe en un float finito.")
        try:
            magnitude = math.exp(log_magnitude)
        except OverflowError as error:
            raise ValueError("La aceleración calculada no cabe en un float finito.") from error
        if not math.isfinite(magnitude):
            raise ValueError("La aceleración calculada no es finita.")
        values.append(math.copysign(magnitude, component))
    return tuple(values)


def prepare_log_prefactors(plan, G):
    """Calcula términos para este plan y G sin modificar las interacciones."""
    log_g = math.log(G)
    return tuple(
        log_g + math.log(source.mass) if source.mass != 0.0 else None
        for source in plan.interactions
    )


def _record_geometry(record):
    if isinstance(record, ParticleRecord):
        return record.position, 0.0
    if isinstance(record, AggregateNodeRecord):
        return record.center, record.size
    raise TypeError("Las fuentes remotas deben ser registros LET conocidos.")


def _record_mass_and_center(record):
    if isinstance(record, ParticleRecord):
        return record.mass, record.position
    return record.mass, record.center_of_mass


def _record_bounds(record):
    center, size = _record_geometry(record)
    half_size = size / 2.0
    lower = tuple(value - half_size for value in center)
    upper = tuple(value + half_size for value in center)
    if isinstance(record, AggregateNodeRecord):
        lower = tuple(min(lower[axis], record.center_of_mass[axis]) for axis in range(3))
        upper = tuple(max(upper[axis], record.center_of_mass[axis]) for axis in range(3))
    return lower, upper


@dataclass
class RemoteOctreeNode:
    """Nodo del árbol remoto; ``records`` está poblado sólo en hojas."""

    center: tuple[float, float, float]
    size: float
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]
    mass: float
    center_of_mass: tuple[float, float, float]
    record_count: int
    children: tuple["RemoteOctreeNode | None", ...] = field(
        default_factory=lambda: (None,) * 8
    )
    records: tuple[ParticleRecord | AggregateNodeRecord, ...] = ()
    owner_ranks: tuple[int, ...] = ()

    @property
    def is_leaf(self):
        return not any(child is not None for child in self.children)

    def contains(self, point):
        return all(
            self.lower[axis] <= point[axis] <= self.upper[axis]
            for axis in range(3)
        )


@dataclass
class RemoteTraversalStats:
    """Contadores de trabajo remoto y créditos de atribución por propietario.

    ``force_evaluations`` cuenta operaciones reales. Los mapas por propietario
    distribuyen crédito total 1 por operación entre los propietarios fuente;
    una interacción agregada compartida recibe créditos fraccionarios para no
    contabilizar varias veces la misma evaluación. Los valores compartidos son
    por tanto estimaciones de carga atribuida, no conteos de operaciones por
    partícula ejecutadas por cada propietario.
    """

    nodes_visited: int = 0
    aggregates_accepted: int = 0
    individual_records_evaluated: int = 0
    force_evaluations: int = 0
    owner_force_evaluations: dict = field(default_factory=dict)
    owner_shared_aggregate_evaluations: dict = field(default_factory=dict)

    def record_owner_evaluation(self, owners, shared=False):
        owners = tuple(sorted(set(owners)))
        if not owners:
            raise ValueError("Toda interacción remota debe tener al menos un propietario.")
        credit = 1.0 / len(owners)
        for owner in owners:
            self.owner_force_evaluations[owner] = (
                self.owner_force_evaluations.get(owner, 0.0) + credit
            )
            if shared:
                self.owner_shared_aggregate_evaluations[owner] = (
                    self.owner_shared_aggregate_evaluations.get(owner, 0.0) + credit
                )


@dataclass(frozen=True)
class RemoteInteractionPlan:
    """Fuentes remotas seleccionadas una vez para todo un dominio receptor.

    ``interactions`` conserva el orden DFS determinista del recorrido previo.
    Una interacción puede ser un nodo RemoteOctree aceptado o un registro LET
    terminal. Cada entrada representa fuentes disjuntas.
    """

    interactions: tuple
    receiver_domain: tuple | None
    theta: float
    nodes_visited: int = 0
    aggregates_accepted: int = 0
    individual_records: int = 0


class RemoteOctree:
    """Árbol espacial de los registros LET remotos de un receptor.

    La construcción cuesta O(R log R) en promedio, con profundidad máxima
    acotada. El recorrido por objetivo es O(V + F), donde V son nodos visitados
    y F fuentes aceptadas/evaluadas. En el peor caso theta=0 o distribución
    espacial adversa, el recorrido puede visitar/evaluar O(R) fuentes.
    """

    def __init__(self, records, max_depth=32):
        if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
            raise ValueError("max_depth debe ser un entero no negativo.")
        if isinstance(records, (str, bytes)):
            raise TypeError("records debe ser una secuencia de registros LET.")
        self.records = tuple(records)
        for record in self.records:
            _record_geometry(record)
        self.max_depth = max_depth
        self.nodes_built = 0
        self.root = None if not self.records else self._build(self.records, 0)

    @staticmethod
    def _geometry(records):
        bounds = tuple(_record_bounds(record) for record in records)
        lower = tuple(min(pair[0][axis] for pair in bounds) for axis in range(3))
        upper = tuple(max(pair[1][axis] for pair in bounds) for axis in range(3))
        center = tuple(lower[axis] / 2.0 + upper[axis] / 2.0 for axis in range(3))
        size = max(upper[axis] - lower[axis] for axis in range(3))
        if any(not math.isfinite(value) for value in (*lower, *upper, *center, size)):
            raise ValueError("La caja envolvente remota debe ser finita.")
        # lower/upper preservan el AABB exacto envolvente. ``size`` es el lado
        # de su cubo circunscrito y por ello una cota conservadora de apertura.
        return center, size, lower, upper

    @staticmethod
    def _aggregate(records, geometric_center):
        masses = tuple(_record_mass_and_center(record)[0] for record in records)
        mass = math.fsum(masses)
        if mass == 0.0:
            center_of_mass = geometric_center
        else:
            centers = tuple(_record_mass_and_center(record)[1] for record in records)
            center_of_mass = tuple(
                math.fsum(source_mass * source_center[axis]
                          for source_mass, source_center in zip(masses, centers)) / mass
                for axis in range(3)
            )
        if not math.isfinite(mass) or any(not math.isfinite(value) for value in center_of_mass):
            raise ValueError("La agregación remota produjo valores no finitos.")
        return mass, center_of_mass

    def _build(self, records, depth):
        center, size, lower, upper = self._geometry(records)
        mass, center_of_mass = self._aggregate(records, center)
        self.nodes_built += 1
        # La masa cero se conserva para cobertura, pero no contribuye a la
        # interacción gravitacional ni debe recibir crédito por evaluaciones.
        owners = tuple(sorted({
            record.owner_rank for record in records
            if _record_mass_and_center(record)[0] > 0.0
        }))

        if len(records) <= 1 or depth >= self.max_depth:
            return RemoteOctreeNode(
                center, size, lower, upper, mass, center_of_mass, len(records),
                records=tuple(records), owner_ranks=owners,
            )

        buckets = [[] for _ in range(8)]
        for record in records:
            record_center, _ = _record_geometry(record)
            octant = sum(
                (1 << axis)
                for axis in range(3)
                if record_center[axis] >= center[axis]
            )
            buckets[octant].append(record)

        nonempty = [bucket for bucket in buckets if bucket]
        if len(nonempty) == 1 and len(nonempty[0]) == len(records):
            # Coincidentes o indistinguibles en la geometría disponible: una
            # hoja exacta evita recursión inútil y conserva cada registro.
            return RemoteOctreeNode(
                center, size, lower, upper, mass, center_of_mass, len(records),
                records=tuple(records), owner_ranks=owners,
            )

        children = tuple(
            self._build(bucket, depth + 1) if bucket else None
            for bucket in buckets
        )
        return RemoteOctreeNode(
            center, size, lower, upper, mass, center_of_mass, len(records),
            children=children, owner_ranks=owners,
        )

    def leaf_records(self):
        """Devuelve una vez cada registro LET terminal, en orden determinista."""
        if self.root is None:
            return ()
        result = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            if node.is_leaf:
                result.extend(node.records)
            else:
                stack.extend(child for child in reversed(node.children) if child is not None)
        return tuple(result)

    @staticmethod
    def _intersects_domain(node, domain):
        lower, upper = domain
        return all(
            node.lower[axis] <= upper[axis] and node.upper[axis] >= lower[axis]
            for axis in range(3)
        )

    @staticmethod
    def _minimum_distance_to_domain(point, domain):
        lower, upper = domain
        deltas = []
        for axis in range(3):
            if point[axis] < lower[axis]:
                deltas.append(lower[axis] - point[axis])
            elif point[axis] > upper[axis]:
                deltas.append(point[axis] - upper[axis])
            else:
                deltas.append(0.0)
        return math.hypot(*deltas)

    @staticmethod
    def _validate_domain(receiver_domain):
        if receiver_domain is None:
            return None
        try:
            if (isinstance(receiver_domain, (str, bytes))
                    or len(receiver_domain) != 2
                    or any(isinstance(side, (str, bytes)) or len(side) != 3
                           for side in receiver_domain)):
                raise ValueError
            if any(isinstance(value, bool) or not isinstance(value, Real)
                   for side in receiver_domain for value in side):
                raise ValueError
            domain = tuple(tuple(float(value) for value in side)
                           for side in receiver_domain)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("receiver_domain debe ser una AABB tridimensional o None.") from error
        if any(not math.isfinite(value) for side in domain for value in side):
            raise ValueError("Los límites de receiver_domain deben ser finitos.")
        if any(domain[0][axis] > domain[1][axis] for axis in range(3)):
            raise ValueError("Los límites inferiores de receiver_domain superan los superiores.")
        return domain

    def prepare_interactions(self, receiver_domain, theta, collect_stats=False):
        """Selecciona una vez las fuentes válidas para todos los objetivos del AABB.

        Se asume que cada objetivo evaluado está contenido en ``receiver_domain``.
        En ese caso, un nodo que contiene al objetivo necesariamente intersecta
        el dominio y ya se abre por la regla existente.
        """
        domain = self._validate_domain(receiver_domain)
        theta = _validate_parameter(theta, "theta", 0.0)
        if domain is None or self.root is None:
            return RemoteInteractionPlan((), domain, theta)

        interactions = []
        nodes_visited = 0
        aggregates_accepted = 0
        individual_records = 0
        stack = [self.root]
        while stack:
            node = stack.pop()
            if collect_stats:
                nodes_visited += 1
            intersects = self._intersects_domain(node, domain)
            # Un objetivo del receptor está dentro de domain. Por tanto, si un
            # nodo lo contiene también intersecta domain, y se abre arriba.
            if node.mass > 0.0 and not intersects:
                distance = self._minimum_distance_to_domain(node.center_of_mass, domain)
                accepted = (
                    distance > 0.0
                    and node.size / distance < theta
                    and not (node.is_leaf and node.record_count == 1
                             and isinstance(node.records[0], ParticleRecord))
                )
            else:
                accepted = False

            if accepted:
                interactions.append(node)
                if collect_stats:
                    aggregates_accepted += 1
                continue

            if not node.is_leaf:
                stack.extend(child for child in reversed(node.children) if child is not None)
                continue

            for record in node.records:
                interactions.append(record)
                if collect_stats and isinstance(record, ParticleRecord):
                    individual_records += 1

        return RemoteInteractionPlan(
            tuple(interactions), domain, theta, nodes_visited,
            aggregates_accepted, individual_records,
        )

    @staticmethod
    def _evaluate_particle(record, target_id, target_position, G, epsilon, stats,
                           source_components=_source_components):
        if stats is not None:
            stats.individual_records_evaluated += 1
        if record.global_id == target_id or record.mass == 0.0:
            return (0.0, 0.0, 0.0)
        if stats is not None:
            stats.force_evaluations += 1
            stats.record_owner_evaluation((record.owner_rank,))
        return source_components(target_position, record.position, record.mass, G, epsilon)

    @staticmethod
    def _evaluate_aggregate(record, target_position, theta, G, epsilon, stats,
                            source_components=_source_components):
        if not _node_is_accepted(record, target_position, theta):
            raise ValueError(
                "Un agregado LET recibido no satisface el criterio para el objetivo."
            )
        if stats is not None:
            stats.aggregates_accepted += 1
            stats.force_evaluations += 1
            stats.record_owner_evaluation((record.owner_rank,))
        return source_components(
            target_position, record.center_of_mass, record.mass, G, epsilon
        )

    def evaluate_target(self, target_id, target_position, receiver_domain, theta,
                        G=1.0, epsilon=0.01, stats=None):
        """Evalúa fuentes remotas con apertura conservadora sobre el AABB receptor."""
        if isinstance(target_id, bool) or not isinstance(target_id, int) or target_id < 0:
            raise ValueError("target_id debe ser un entero global no negativo.")
        try:
            if (isinstance(target_position, (str, bytes)) or len(target_position) != 3
                    or any(isinstance(value, bool) or not isinstance(value, Real)
                           or not math.isfinite(float(value)) for value in target_position)):
                raise ValueError
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("target_position debe tener tres coordenadas finitas.") from error
        target_position = tuple(float(value) for value in target_position)
        theta = _validate_parameter(theta, "theta", 0.0)
        G = _validate_parameter(G, "G", 0.0, strict_minimum=True)
        epsilon = _validate_parameter(epsilon, "epsilon", 0.0, strict_minimum=True)
        if receiver_domain is not None:
            try:
                if (isinstance(receiver_domain, (str, bytes))
                        or len(receiver_domain) != 2
                        or any(isinstance(side, (str, bytes)) or len(side) != 3
                               for side in receiver_domain)):
                    raise ValueError
                if any(isinstance(value, bool) or not isinstance(value, Real)
                       for side in receiver_domain for value in side):
                    raise ValueError
                receiver_domain = tuple(tuple(float(value) for value in side)
                                       for side in receiver_domain)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError("receiver_domain debe ser una AABB tridimensional o None.") from error
            if any(not math.isfinite(value) for side in receiver_domain for value in side):
                raise ValueError("Los límites de receiver_domain deben ser finitos.")
            if any(receiver_domain[0][axis] > receiver_domain[1][axis] for axis in range(3)):
                raise ValueError("Los límites inferiores de receiver_domain superan los superiores.")
        if receiver_domain is None or self.root is None:
            return (0.0, 0.0, 0.0)
        if stats is None:
            stats = None
        component_terms = [[], [], []]
        stack = [self.root]
        while stack:
            node = stack.pop()
            if stats is not None:
                stats.nodes_visited += 1
            intersects = self._intersects_domain(node, receiver_domain)
            contains_target = node.contains(target_position)
            distance = self._minimum_distance_to_domain(node.center_of_mass, receiver_domain)
            accepted = (
                not intersects
                and not contains_target
                and node.mass > 0.0
                and distance > 0.0
                and node.size / distance < theta
                and not (node.is_leaf and node.record_count == 1
                         and isinstance(node.records[0], ParticleRecord))
            )
            if accepted:
                if stats is not None:
                    stats.aggregates_accepted += 1
                    stats.force_evaluations += 1
                    stats.record_owner_evaluation(
                        node.owner_ranks,
                        shared=len(node.owner_ranks) > 1,
                    )
                values = _source_components(
                    target_position, node.center_of_mass, node.mass, G, epsilon
                )
                for axis, value in enumerate(values):
                    component_terms[axis].append(value)
                continue

            if not node.is_leaf:
                stack.extend(child for child in reversed(node.children) if child is not None)
                continue

            for record in node.records:
                if isinstance(record, ParticleRecord):
                    values = self._evaluate_particle(
                        record, target_id, target_position, G, epsilon, stats
                    )
                else:
                    values = self._evaluate_aggregate(
                        record, target_position, theta, G, epsilon, stats
                    )
                for axis, value in enumerate(values):
                    component_terms[axis].append(value)

        acceleration = tuple(math.fsum(terms) for terms in component_terms)
        if any(not math.isfinite(value) for value in acceleration):
            raise ValueError("La aceleración remota resultante no es finita.")
        return acceleration

    def evaluate_interactions(self, plan, target_id, target_position, G=1.0,
                              epsilon=0.01, stats=None, *, log_prefactors=None):
        """Evalúa el plan reutilizable para un objetivo dentro de su AABB."""
        if not isinstance(plan, RemoteInteractionPlan):
            raise TypeError("plan debe ser RemoteInteractionPlan.")
        if isinstance(target_id, bool) or not isinstance(target_id, int) or target_id < 0:
            raise ValueError("target_id debe ser un entero global no negativo.")
        try:
            if (isinstance(target_position, (str, bytes)) or len(target_position) != 3
                    or any(isinstance(value, bool) or not isinstance(value, Real)
                           or not math.isfinite(float(value)) for value in target_position)):
                raise ValueError
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("target_position debe tener tres coordenadas finitas.") from error
        target_position = tuple(float(value) for value in target_position)
        G = _validate_parameter(G, "G", 0.0, strict_minimum=True)
        epsilon = _validate_parameter(epsilon, "epsilon", 0.0, strict_minimum=True)
        if plan.receiver_domain is not None and any(
            target_position[axis] < plan.receiver_domain[0][axis]
            or target_position[axis] > plan.receiver_domain[1][axis]
            for axis in range(3)
        ):
            raise ValueError("El objetivo debe pertenecer al AABB usado para preparar el plan.")

        component_terms = [[], [], []]
        # El cuarto argumento del kernel es G en baseline y log(G) + log(masa)
        # en la ruta experimental. Ambos recorren el mismo plan en el mismo orden.
        source_components = _source_components
        source_parameters = repeat(G, len(plan.interactions))
        if log_prefactors is not None:
            source_components = _source_components_precomputed
            source_parameters = log_prefactors
        for interaction, source_parameter in zip(plan.interactions, source_parameters, strict=True):
            if isinstance(interaction, RemoteOctreeNode):
                values = source_components(
                    target_position, interaction.center_of_mass,
                    interaction.mass, source_parameter, epsilon,
                )
                if stats is not None:
                    stats.aggregates_accepted += 1
                    stats.force_evaluations += 1
                    stats.record_owner_evaluation(
                        interaction.owner_ranks,
                        shared=len(interaction.owner_ranks) > 1,
                    )
            elif isinstance(interaction, ParticleRecord):
                values = self._evaluate_particle(
                    interaction, target_id, target_position, source_parameter, epsilon, stats,
                    source_components,
                )
            elif isinstance(interaction, AggregateNodeRecord):
                values = self._evaluate_aggregate(
                    interaction, target_position, plan.theta, source_parameter, epsilon, stats,
                    source_components,
                )
            else:
                raise TypeError("El plan contiene una interacción remota desconocida.")
            for axis, value in enumerate(values):
                component_terms[axis].append(value)

        acceleration = tuple(math.fsum(terms) for terms in component_terms)
        if any(not math.isfinite(value) for value in acceleration):
            raise ValueError("La aceleración remota resultante no es finita.")
        return acceleration
