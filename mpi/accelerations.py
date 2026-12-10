"""Cálculo de aceleraciones locales con octree local y LET remoto.

Cada rango conserva solamente sus partículas y su árbol local. Intercambia
límites receptores (tres mínimos y tres máximos por rango), construye fuentes
LET para los otros rangos y evalúa únicamente objetivos locales. La API devuelve
IDs globales junto con aceleraciones en el orden local original del ParticleBlock.
"""

from dataclasses import dataclass
import math

from mpi4py import MPI

from mpi.let import AggregateNodeRecord, ParticleRecord, build_let_for_receiver
from mpi.let_exchange import LET_RECORD_SIZE, exchange_let_records
from mpi.morton_cost import (
    MortonCostConfig,
    estimate_interval_costs,
    interval_index,
    select_deterministic_samples,
)
from mpi.octree import LocalOctree
from mpi.partition import morton_key
from mpi.remote_octree import (
    RemoteOctree,
    RemoteOctreeNode,
    RemoteTraversalStats,
    prepare_log_prefactors,
    resolve_remote_kernel,
)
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
    morton_interval_costs: tuple = ()
    communication_metrics: tuple = ()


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


def _domain_diagnostic(domain):
    """Resumen geométrico compacto de una AABB receptora local."""
    if domain is None:
        return None
    lower, upper = domain
    dimensions = tuple(upper[axis] - lower[axis] for axis in range(3))
    positive = tuple(value for value in dimensions if value > 0.0)
    aspect_ratio = (
        max(dimensions) / min(positive)
        if len(positive) == 3 else None
    )
    return {
        "lower": lower,
        "upper": upper,
        "dimensions": dimensions,
        "aspect_ratio": aspect_ratio,
    }


def _evaluate_target(tree, local_index, target_global_id, target_position, remote_records,
                     theta, gravitational_constant, epsilon, diagnostics=None,
                     remote_method="tree", remote_octree=None, receiver_domain=None,
                     remote_stats=None, remote_plan=None, log_prefactors=None):
    component_terms = [[], [], []]
    local_started = MPI.Wtime() if diagnostics is not None else None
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
    if diagnostics is not None:
        diagnostics.phase_seconds["local_tree_traversal"] += MPI.Wtime() - local_started

    if remote_method == "tree":
        remote_phase = "remote_interaction_evaluation"
    elif remote_method == "tree_reference":
        remote_phase = "remote_tree_traversal"
    else:
        remote_phase = "remote_record_evaluation"
    remote_started = MPI.Wtime() if diagnostics is not None else None
    if remote_method in ("tree", "tree_reference"):
        if remote_octree is None:
            raise ValueError("remote_octree es obligatorio para el método tree.")
        if remote_method == "tree":
            if remote_plan is None:
                raise ValueError("remote_plan es obligatorio para remote_method='tree'.")
            remote_acceleration = remote_octree.evaluate_interactions(
                remote_plan,
                target_global_id,
                target_position,
                G=gravitational_constant,
                epsilon=epsilon,
                stats=remote_stats,
                log_prefactors=log_prefactors,
            )
        else:
            # Ruta anterior conservada para comparación numérica y diagnóstica.
            remote_acceleration = remote_octree.evaluate_target(
                target_global_id,
                target_position,
                receiver_domain,
                theta,
                G=gravitational_constant,
                epsilon=epsilon,
                stats=remote_stats,
            )
        for axis, component in enumerate(remote_acceleration):
            component_terms[axis].append(component)
    else:
        # Implementación plana original mantenida como referencia comparativa.
        for record in remote_records:
            if isinstance(record, ParticleRecord):
                if remote_stats is not None:
                    remote_stats.individual_records_evaluated += 1
                if record.global_id == target_global_id or record.mass == 0.0:
                    continue
                if remote_stats is not None:
                    remote_stats.force_evaluations += 1
                    remote_stats.record_owner_evaluation((record.owner_rank,))
                source_components = _source_components(
                    target_position,
                    record.position,
                    record.mass,
                    gravitational_constant,
                    epsilon,
                )
            elif isinstance(record, AggregateNodeRecord):
                if not _node_is_accepted(record, target_position, theta):
                    raise ValueError("Un agregado LET no satisface el criterio Barnes-Hut para el objetivo.")
                if remote_stats is not None:
                    remote_stats.aggregates_accepted += 1
                    remote_stats.force_evaluations += 1
                    remote_stats.record_owner_evaluation((record.owner_rank,))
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
    if diagnostics is not None:
        diagnostics.phase_seconds[remote_phase] += MPI.Wtime() - remote_started

    try:
        acceleration = tuple(math.fsum(terms) for terms in component_terms)
    except OverflowError as error:
        raise ValueError("La aceleración resultante no cabe en un float finito.") from error
    if any(not math.isfinite(component) for component in acceleration):
        raise ValueError("La aceleración resultante no es finita.")
    return acceleration


def compute_local_accelerations(comm, tree, theta, G=1.0, epsilon=0.01,
                                diagnostics=None, remote_method="tree",
                                morton_cost_config=None, *, remote_kernel=None):
    """Calcula fuerzas Barnes-Hut de los objetivos locales y devuelve sus IDs.

    Los árboles de los demás rangos no se recopilan. Cada rango construye para
    cada receptor una vista LET de su propio árbol, omite el receptor local
    (sus fuentes ya se recorren mediante el octree local) e intercambia los
    registros restantes con ``exchange_let_records``.
    """
    rank = comm.Get_rank()
    process_count = comm.Get_size()
    remote_phase_names = ("remote_interaction_evaluation", "remote_record_evaluation",
                          "remote_tree_traversal")
    remote_phase_baseline = (
        sum(diagnostics.phase_seconds.get(name, 0.0) for name in remote_phase_names)
        if diagnostics is not None else 0.0
    )
    coordination_baseline = (
        diagnostics.phase_seconds.get("mpi_error_coordination", 0.0)
        if diagnostics is not None else 0.0
    )
    local_error = None
    preparation_started = MPI.Wtime() if diagnostics is not None else None
    try:
        theta, gravitational_constant, epsilon = _validate_local_tree(
            tree, theta, G, epsilon
        )
        if remote_method not in ("tree", "tree_reference", "flat"):
            raise ValueError("remote_method debe ser 'tree', 'tree_reference' o 'flat'.")
        remote_kernel = resolve_remote_kernel(remote_kernel, remote_method)
        diagnostic_cost_config = getattr(diagnostics, "morton_cost_config", None)
        if morton_cost_config is None:
            morton_cost_config = diagnostic_cost_config
        elif (diagnostic_cost_config is not None
              and diagnostic_cost_config != morton_cost_config):
            raise ValueError("La configuración Morton explícita difiere de la de diagnostics.")
        if morton_cost_config is not None and not isinstance(morton_cost_config, MortonCostConfig):
            raise TypeError("morton_cost_config debe ser MortonCostConfig o None.")
        local_domain = _local_domain(tree)
        geometry = (tree.global_bounds, tree.cube_center, tree.cube_size)
    except Exception as error:
        local_error = error
        local_domain = None
        geometry = None
    _synchronize_error(comm, local_error, "validación local")

    cost_config = morton_cost_config
    cost_signature = None if cost_config is None else (
        cost_config.interval_bits, cost_config.samples_per_interval
    )
    metadata = comm.allgather((geometry, local_domain, theta, gravitational_constant,
                               epsilon, remote_method, remote_kernel, cost_signature))
    (reference_geometry, _, reference_theta, reference_G, reference_epsilon,
     reference_method, reference_kernel, reference_cost_signature) = metadata[0]
    if any(
        item[0] != reference_geometry
        or item[2:] != (reference_theta, reference_G, reference_epsilon,
                        reference_method, reference_kernel, reference_cost_signature)
        for item in metadata
    ):
        raise ValueError(
            "Todos los rangos deben usar la misma geometría global y configuración de fuerzas."
        )
    receiver_domains = tuple(item[1] for item in metadata)
    if diagnostics is not None:
        diagnostics.phase_seconds["metadata_domains"] += MPI.Wtime() - preparation_started
        diagnostics.set("receiver_aabb", _domain_diagnostic(local_domain))

    records_by_receiver = [()] * process_count
    local_error = None
    try:
        for receiver in range(process_count):
            if receiver == rank:
                continue
            receiver_started = MPI.Wtime() if diagnostics is not None else None
            records_by_receiver[receiver] = build_let_for_receiver(
                tree,
                receiver_domains[receiver],
                theta=theta,
                owner_rank=rank,
            )
            if diagnostics is not None:
                records = records_by_receiver[receiver]
                diagnostics.add_records("let_pair_metrics", ({
                    "role": "send",
                    "emitter_rank": rank,
                    "receiver_rank": receiver,
                    "receiver_aabb": _domain_diagnostic(receiver_domains[receiver]),
                    "aggregate_records": sum(
                        isinstance(item, AggregateNodeRecord) for item in records
                    ),
                    "particle_records": sum(
                        isinstance(item, ParticleRecord) for item in records
                    ),
                    "bytes_sent": len(records) * LET_RECORD_SIZE,
                    "let_construction_seconds": MPI.Wtime() - receiver_started,
                },))
                diagnostics.phase_seconds[
                    f"let_construction_receiver_{receiver}"
                ] += MPI.Wtime() - receiver_started
    except Exception as error:
        local_error = error
    coordination_started = MPI.Wtime() if diagnostics is not None else None
    try:
        _synchronize_error(comm, local_error, "construcción LET")
    finally:
        if diagnostics is not None:
            diagnostics.phase_seconds["mpi_error_coordination"] += MPI.Wtime() - coordination_started
    records_by_receiver = tuple(records_by_receiver)

    remote_records = exchange_let_records(comm, records_by_receiver, diagnostics=diagnostics)
    received_counts_by_owner = {}
    for record in remote_records:
        pair = received_counts_by_owner.setdefault(
            record.owner_rank, {"aggregate_records": 0, "particle_records": 0}
        )
        if isinstance(record, AggregateNodeRecord):
            pair["aggregate_records"] += 1
        else:
            pair["particle_records"] += 1
    if diagnostics is not None:
        diagnostics.set("remote_record_target_product", tree.num_particles * len(remote_records))

    target_interval_ids = None
    sampled_target_ids = frozenset()
    local_interval_counts = None
    local_interval_sample_counts = None
    local_interval_evaluations = None
    if cost_config is not None:
        local_error = None
        try:
            target_interval_ids = tuple(
                interval_index(morton_key(position, tree.global_bounds),
                              cost_config.interval_bits)
                for position in tree.positions
            )
            local_interval_counts = [0] * cost_config.interval_count
            for bin_index in target_interval_ids:
                local_interval_counts[bin_index] += 1
        except Exception as error:
            local_error = error
        _synchronize_error(comm, local_error, "asignación de intervalos Morton")
        sampled_target_ids = select_deterministic_samples(
            comm, tree.global_indices, target_interval_ids, cost_config
        )
        local_interval_sample_counts = [0] * cost_config.interval_count
        local_interval_evaluations = [0] * cost_config.interval_count
        for global_id, bin_index in zip(tree.global_indices, target_interval_ids):
            if global_id in sampled_target_ids:
                local_interval_sample_counts[bin_index] += 1

    remote_octree = None
    remote_stats = RemoteTraversalStats() if diagnostics is not None or cost_config is not None else None
    remote_plan = None
    log_prefactors = None
    local_error = None
    remote_tree_seconds = 0.0
    if remote_method in ("tree", "tree_reference"):
        remote_tree_started = MPI.Wtime() if diagnostics is not None else None
        try:
            remote_octree = RemoteOctree(remote_records)
        except Exception as error:
            local_error = error
        finally:
            if diagnostics is not None:
                remote_tree_seconds = MPI.Wtime() - remote_tree_started
    coordination_started = MPI.Wtime() if diagnostics is not None else None
    try:
        _synchronize_error(comm, local_error, "construcción RemoteOctree")
    finally:
        if diagnostics is not None:
            diagnostics.phase_seconds["mpi_error_coordination"] += MPI.Wtime() - coordination_started
    if diagnostics is not None:
        diagnostics.phase_seconds["remote_octree_build"] += remote_tree_seconds
        diagnostics.set("remote_octree_nodes_built",
                        0 if remote_octree is None else remote_octree.nodes_built)

    local_error = None
    if remote_method == "tree":
        plan_started = MPI.Wtime() if diagnostics is not None else None
        if diagnostics is not None:
            # Campo heredado del diagnóstico; el recorrido estructural ahora
            # se mide separadamente al preparar el plan.
            diagnostics.phase_seconds["remote_tree_traversal"] += 0.0
        try:
            remote_plan = remote_octree.prepare_interactions(
                local_domain, theta, collect_stats=diagnostics is not None
            )
            if remote_kernel == "precomputed":
                log_prefactors = prepare_log_prefactors(remote_plan, gravitational_constant)
        except Exception as error:
            local_error = error
        finally:
            if diagnostics is not None:
                diagnostics.phase_seconds["remote_interaction_plan_build"] += (
                    MPI.Wtime() - plan_started
                )
        coordination_started = MPI.Wtime() if diagnostics is not None else None
        try:
            _synchronize_error(comm, local_error, "preparación de interacciones remotas")
        finally:
            if diagnostics is not None:
                diagnostics.phase_seconds["mpi_error_coordination"] += MPI.Wtime() - coordination_started
        if diagnostics is not None:
            diagnostics.set("remote_structural_traversals",
                            int(bool(remote_plan.interactions)))
            diagnostics.set("remote_nodes_visited", remote_plan.nodes_visited)
            diagnostics.set("remote_reusable_interactions", len(remote_plan.interactions))
            diagnostics.set("remote_plan_aggregates_accepted", sum(
                isinstance(item, (RemoteOctreeNode, AggregateNodeRecord))
                for item in remote_plan.interactions
            ))
            diagnostics.set("remote_plan_individual_records", sum(
                isinstance(item, ParticleRecord) for item in remote_plan.interactions
            ))

    local_error = None
    if any(record.owner_rank == rank for record in remote_records):
        local_error = ValueError(
            "El LET recibido contiene una fuente propiedad del rango local."
        )
    coordination_started = MPI.Wtime() if diagnostics is not None else None
    try:
        _synchronize_error(comm, local_error, "validación de propietarios LET")
    finally:
        if diagnostics is not None:
            diagnostics.phase_seconds["mpi_error_coordination"] += MPI.Wtime() - coordination_started

    accelerations = []
    local_error = None
    try:
        for local_index, (global_id, position) in enumerate(
            zip(tree.global_indices, tree.positions)
        ):
            target_stats = (
                RemoteTraversalStats()
                if cost_config is not None and global_id in sampled_target_ids
                else remote_stats
            )
            accelerations.append(_evaluate_target(
                tree,
                local_index,
                global_id,
                position,
                remote_records,
                theta,
                gravitational_constant,
                epsilon,
                diagnostics,
                remote_method,
                remote_octree,
                local_domain,
                target_stats,
                remote_plan,
                log_prefactors,
            ))
            if target_stats is not remote_stats and target_interval_ids is not None:
                bin_index = target_interval_ids[local_index]
                local_interval_evaluations[bin_index] += target_stats.force_evaluations
                remote_stats.nodes_visited += target_stats.nodes_visited
                remote_stats.aggregates_accepted += target_stats.aggregates_accepted
                remote_stats.individual_records_evaluated += target_stats.individual_records_evaluated
                remote_stats.force_evaluations += target_stats.force_evaluations
                for owner, value in target_stats.owner_force_evaluations.items():
                    remote_stats.owner_force_evaluations[owner] = (
                        remote_stats.owner_force_evaluations.get(owner, 0) + value
                    )
                for owner, value in target_stats.owner_shared_aggregate_evaluations.items():
                    remote_stats.owner_shared_aggregate_evaluations[owner] = (
                        remote_stats.owner_shared_aggregate_evaluations.get(owner, 0) + value
                    )
    except Exception as error:
        local_error = error
    coordination_started = MPI.Wtime() if diagnostics is not None else None
    try:
        _synchronize_error(comm, local_error, "cálculo de aceleraciones")
    finally:
        if diagnostics is not None:
            diagnostics.phase_seconds["mpi_error_coordination"] += MPI.Wtime() - coordination_started

    interval_costs = ()
    if cost_config is not None:
        interval_costs = estimate_interval_costs(
            comm, local_interval_counts, local_interval_sample_counts,
            local_interval_evaluations, geometry_bounds=tree.global_bounds,
            config=cost_config,
        )
        if diagnostics is not None:
            diagnostics.set("morton_interval_costs", interval_costs)

    if diagnostics is not None:
        if remote_method == "tree_reference":
            diagnostics.set("remote_nodes_visited", remote_stats.nodes_visited)
        diagnostics.set("remote_aggregates_accepted", remote_stats.aggregates_accepted)
        diagnostics.set("remote_individual_records_evaluated",
                        remote_stats.individual_records_evaluated)
        diagnostics.set("remote_force_evaluations", remote_stats.force_evaluations)
        diagnostics.set(
            "remote_force_evaluations_by_owner",
            dict(sorted(remote_stats.owner_force_evaluations.items())),
        )
        diagnostics.set(
            "remote_shared_aggregate_evaluations_by_owner",
            dict(sorted(remote_stats.owner_shared_aggregate_evaluations.items())),
        )
        diagnostics.set("particles_local", tree.num_particles)
        diagnostics.set("remote_evaluation_seconds", sum(
            diagnostics.phase_seconds.get(name, 0.0) for name in remote_phase_names
        ) - remote_phase_baseline)
        diagnostics.set("coordination_seconds", diagnostics.phase_seconds.get(
            "mpi_error_coordination", 0.0
        ) - coordination_baseline)
        if cost_config is not None:
            diagnostics.set("remote_cost_estimated_local_targets", math.fsum(
                item["local_estimated_remote_evaluations"] for item in interval_costs
            ))
            diagnostics.set("remote_cost_observed_local_targets", math.fsum(
                item["local_remote_evaluations_observed"] for item in interval_costs
            ))
        for owner, counts in sorted(received_counts_by_owner.items()):
            diagnostics.add_records("let_pair_metrics", ({
                "role": "receive",
                "emitter_rank": owner,
                "receiver_rank": rank,
                "aggregate_records": counts["aggregate_records"],
                "particle_records": counts["particle_records"],
                "bytes_received": (counts["aggregate_records"]
                                   + counts["particle_records"]) * LET_RECORD_SIZE,
                "remote_force_evaluations": remote_stats.owner_force_evaluations.get(owner, 0),
                "shared_aggregate_evaluations":
                    remote_stats.owner_shared_aggregate_evaluations.get(owner, 0),
            },))

    let_records_sent = sum(len(destination) for destination in records_by_receiver)
    communication_metrics = (
        ("let_records_sent", let_records_sent),
        ("let_records_received", len(remote_records)),
        ("let_bytes_sent", let_records_sent * LET_RECORD_SIZE),
        ("let_bytes_received", len(remote_records) * LET_RECORD_SIZE),
        ("remote_force_evaluations_observed",
         0 if remote_stats is None else remote_stats.force_evaluations),
    )
    return LocalAccelerationBlock(
        indices=tuple(tree.global_indices),
        accelerations=tuple(accelerations),
        morton_interval_costs=interval_costs,
        communication_metrics=communication_metrics,
    )
