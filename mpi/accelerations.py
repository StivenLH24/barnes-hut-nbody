"""Cálculo de aceleraciones locales con octree local y LET remoto.

Cada rango conserva solamente sus partículas y su árbol local. Intercambia
límites receptores (tres mínimos y tres máximos por rango), construye fuentes
LET para los otros rangos y evalúa únicamente objetivos locales. La API devuelve
IDs globales junto con aceleraciones en el orden local original del ParticleBlock.
"""

from dataclasses import dataclass
import math

from mpi.let import AggregateNodeRecord, ParticleRecord, build_let_for_receiver
from mpi.let_exchange import exchange_let_records
from mpi.octree import LocalOctree
from python.sequential.barnes_hut import (
    _leaf_particle_indices,
    _node_is_accepted,
    _source_components,
    _validate_parameter,
    _validate_tree,
)


@dataclass(frozen=True)
class LocalAccelerationBlock:
    """Aceleraciones locales y sus identificadores globales correspondientes."""

    indices: tuple[int, ...]
    accelerations: tuple[tuple[float, float, float], ...]


def _synchronize_error(comm, error, phase):
    local_error = None if error is None else (type(error).__name__, str(error))
    errors = comm.allgather(local_error)
    first = next(
        ((source, item) for source, item in enumerate(errors) if item is not None),
        None,
    )
    if first is None:
        return
    source, (error_name, message) = first
    error_type = {
        "TypeError": TypeError,
        "ValueError": ValueError,
        "OverflowError": OverflowError,
    }.get(error_name, RuntimeError)
    raise error_type(f"Error MPI en {phase}, rango {source} ({error_name}): {message}")


def _validate_local_tree(tree, theta, gravitational_constant, epsilon):
    if not isinstance(tree, LocalOctree):
        raise TypeError("tree debe ser una instancia de LocalOctree.")
    _validate_tree(tree)
    theta = _validate_parameter(theta, "theta", 0.0)
    gravitational_constant = _validate_parameter(
        gravitational_constant, "G", 0.0, strict_minimum=True
    )
    epsilon = _validate_parameter(epsilon, "epsilon", 0.0, strict_minimum=True)

    indices = tuple(tree.global_indices)
    if len(indices) != tree.num_particles:
        raise ValueError("global_indices no coincide con el número de partículas locales.")
    if any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in indices):
        raise ValueError("Los índices globales locales deben ser enteros no negativos.")
    if len(set(indices)) != len(indices):
        raise ValueError("Los índices globales locales deben ser únicos.")
    return theta, gravitational_constant, epsilon


def _local_domain(tree):
    if not tree.positions:
        return None
    return (
        tuple(min(position[axis] for position in tree.positions) for axis in range(3)),
        tuple(max(position[axis] for position in tree.positions) for axis in range(3)),
    )


def _evaluate_target(tree, local_index, target_global_id, target_position, remote_records,
                     theta, gravitational_constant, epsilon):
    component_terms = [[], [], []]
    if tree.root is not None:
        stack = [tree.root]
        while stack:
            node = stack.pop()
            if node.mass == 0.0:
                continue

            contains_target = tree.contains(node, local_index)
            if node.is_leaf:
                for source_index in _leaf_particle_indices(tree, node, local_index):
                    source_components = _source_components(
                        target_position,
                        tree.positions[source_index],
                        tree.masses[source_index],
                        gravitational_constant,
                        epsilon,
                    )
                    for axis, component in enumerate(source_components):
                        component_terms[axis].append(component)
            elif not contains_target and _node_is_accepted(node, target_position, theta):
                source_components = _source_components(
                    target_position,
                    node.center_of_mass,
                    node.mass,
                    gravitational_constant,
                    epsilon,
                )
                for axis, component in enumerate(source_components):
                    component_terms[axis].append(component)
            else:
                stack.extend(child for child in reversed(node.children) if child is not None)

    for record in remote_records:
        if isinstance(record, ParticleRecord):
            # La partición global debe ser disjunta; este guard también impide
            # auto-interacción si llega un registro individual mal atribuido.
            if record.global_id == target_global_id or record.mass == 0.0:
                continue
            source_components = _source_components(
                target_position,
                record.position,
                record.mass,
                gravitational_constant,
                epsilon,
            )
        elif isinstance(record, AggregateNodeRecord):
            # El constructor LET certificó s/d_min < theta para toda la AABB
            # receptora. Como el objetivo pertenece a ella, el criterio puntual
            # también debe cumplirse; si no, el registro viola el protocolo.
            if not _node_is_accepted(record, target_position, theta):
                raise ValueError("Un agregado LET no satisface el criterio Barnes-Hut para el objetivo.")
            source_components = _source_components(
                target_position,
                record.center_of_mass,
                record.mass,
                gravitational_constant,
                epsilon,
            )
        else:  # exchange_let_records reconstruye exclusivamente estos tipos.
            raise TypeError("El LET contiene un tipo de registro no reconocido.")

        for axis, component in enumerate(source_components):
            component_terms[axis].append(component)

    try:
        acceleration = tuple(math.fsum(terms) for terms in component_terms)
    except OverflowError as error:
        raise ValueError("La aceleración resultante no cabe en un float finito.") from error
    if any(not math.isfinite(component) for component in acceleration):
        raise ValueError("La aceleración resultante no es finita.")
    return acceleration


def compute_local_accelerations(comm, tree, theta, G=1.0, epsilon=0.01):
    """Calcula fuerzas Barnes-Hut de los objetivos locales y devuelve sus IDs.

    Los árboles de los demás rangos no se recopilan. Cada rango construye para
    cada receptor una vista LET de su propio árbol, omite el receptor local
    (sus fuentes ya se recorren mediante el octree local) e intercambia los
    registros restantes con ``exchange_let_records``.
    """
    rank = comm.Get_rank()
    process_count = comm.Get_size()
    local_error = None
    try:
        theta, gravitational_constant, epsilon = _validate_local_tree(
            tree, theta, G, epsilon
        )
        local_domain = _local_domain(tree)
        geometry = (tree.global_bounds, tree.cube_center, tree.cube_size)
    except Exception as error:
        local_error = error
        local_domain = None
        geometry = None
    _synchronize_error(comm, local_error, "validación local")

    metadata = comm.allgather((geometry, local_domain, theta, gravitational_constant, epsilon))
    reference_geometry, _, reference_theta, reference_G, reference_epsilon = metadata[0]
    if any(
        item[0] != reference_geometry
        or item[2:] != (reference_theta, reference_G, reference_epsilon)
        for item in metadata
    ):
        raise ValueError(
            "Todos los rangos deben usar la misma geometría global, theta, G y epsilon."
        )
    receiver_domains = tuple(item[1] for item in metadata)

    records_by_receiver = None
    local_error = None
    try:
        records_by_receiver = tuple(
            () if receiver == rank else build_let_for_receiver(
                tree,
                receiver_domains[receiver],
                theta=theta,
                owner_rank=rank,
            )
            for receiver in range(process_count)
        )
    except Exception as error:
        local_error = error
    _synchronize_error(comm, local_error, "construcción LET")

    remote_records = exchange_let_records(comm, records_by_receiver)

    local_error = None
    if any(record.owner_rank == rank for record in remote_records):
        local_error = ValueError(
            "El LET recibido contiene una fuente propiedad del rango local."
        )
    _synchronize_error(comm, local_error, "validación de propietarios LET")

    accelerations = []
    local_error = None
    try:
        for local_index, (global_id, position) in enumerate(
            zip(tree.global_indices, tree.positions)
        ):
            accelerations.append(_evaluate_target(
                tree,
                local_index,
                global_id,
                position,
                remote_records,
                theta,
                gravitational_constant,
                epsilon,
            ))
    except Exception as error:
        local_error = error
    _synchronize_error(comm, local_error, "cálculo de aceleraciones")

    return LocalAccelerationBlock(
        indices=tuple(tree.global_indices),
        accelerations=tuple(accelerations),
    )
