"""Integración distribuida Leapfrog KDK para Barnes-Hut mediante MPI.

Los estados completos solo existen en el rango raíz al inicio. Después de cada
drift, los rangos ordenan y migran registros compactos por clave Morton con
Alltoallv; se intercambian muestras y límites geométricos, nunca el conjunto
global de partículas. La función devuelve el ParticleBlock final de cada rango.
"""

from bisect import bisect_left, bisect_right
import math
import struct
from numbers import Real

from mpi4py import MPI

from mpi.accelerations import compute_local_accelerations
from mpi.remote_octree import resolve_remote_kernel
from mpi.morton_cost import (
    MortonCostConfig,
    choose_weighted_morton_cuts,
    interval_index,
)
from mpi.octree import LocalOctree
from mpi.partition import ParticleBlock, distribute_particles, global_bounds, morton_key, partition_counts


_STATE_RECORD = struct.Struct("!q7d")  # ID int64; posición, velocidad y masa float64.
_MAX_MPI_COUNT = (1 << 31) - 1
_MORTON_COORDINATE_LIMIT = (1 << 21) - 1
# Guardas iniciales conservadoras; no se ajustaron a una semilla o campaña.
_DEFAULT_MAX_AABB_VOLUME_RATIO = 1.25
_DEFAULT_MAX_AABB_ASPECT_RATIO = 1.25
# Vecindad acotada: base, tres interpolaciones hacia count, dos traslaciones y
# hasta tres alternativas por corte. Para P<=9 se examinan todas; con P mayor
# se muestrea determinísticamente la lista para no superar 32 AABB candidatas.
_MAX_REGULARIZED_CANDIDATES = 32


def _aabb_diagnostic(positions):
    """Resume la AABB local sin intercambiar posiciones entre rangos."""
    if not positions:
        return None
    lower = tuple(min(position[axis] for position in positions) for axis in range(3))
    upper = tuple(max(position[axis] for position in positions) for axis in range(3))
    dimensions = tuple(upper[axis] - lower[axis] for axis in range(3))
    aspect_ratio = max(dimensions) / min(dimensions) if min(dimensions) > 0.0 else None
    return {
        "lower": lower,
        "upper": upper,
        "dimensions": dimensions,
        "aspect_ratio": aspect_ratio,
    }


def _candidate_aabb_summaries(comm, records, prefix, candidate_ends, global_count,
                              local_costs=None):
    """Obtiene AABB exactas de particiones candidatas usando solo extremos locales.

    Cada rango aporta conteo y seis límites por destino candidato. Se agregan
    únicamente esos metadatos; las posiciones permanecen en sus rangos actuales.
    """
    process_count = comm.Get_size()
    schemes = tuple(candidate_ends)
    local_summaries = []
    local_error = None
    try:
        if local_costs is not None and len(local_costs) != len(records):
            raise ValueError("local_costs debe corresponder a los registros locales.")
        for ends in schemes:
            if len(ends) != process_count:
                raise ValueError("Debe haber un extremo global por rango candidato.")
            start = 0
            scheme = []
            for end in ends:
                if end < start or end > global_count:
                    raise ValueError("Los extremos candidatos deben ser crecientes y válidos.")
                overlap_start = max(start, prefix)
                overlap_end = min(end, prefix + len(records))
                if overlap_start < overlap_end:
                    begin = overlap_start - prefix
                    finish = overlap_end - prefix
                    positions = [record[1:4] for record in records[begin:finish]]
                    lower = tuple(min(point[axis] for point in positions) for axis in range(3))
                    upper = tuple(max(point[axis] for point in positions) for axis in range(3))
                    cost = (math.fsum(local_costs[begin:finish])
                            if local_costs is not None else 0.0)
                    scheme.append((len(positions), lower, upper, cost))
                else:
                    scheme.append((0, None, None, 0.0))
                start = end
            if start != global_count:
                raise ValueError("Los extremos candidatos no cubren todas las partículas.")
            local_summaries.append(tuple(scheme))
    except Exception as error:
        local_error = error
    _sync_error(comm, local_error, "preparación de AABB candidatas")

    gathered = comm.allgather(tuple(local_summaries))
    result = []
    candidate_costs = []
    for scheme_index, ends in enumerate(schemes):
        boxes = []
        costs = []
        start = 0
        for rank_index, end in enumerate(ends):
            count = sum(item[scheme_index][rank_index][0] for item in gathered)
            costs.append(math.fsum(
                item[scheme_index][rank_index][3] for item in gathered
            ))
            expected = end - start
            if count != expected:
                raise ValueError("Los resúmenes de AABB no cubren el rango candidato.")
            if not count:
                boxes.append(None)
            else:
                present = [item[scheme_index][rank_index] for item in gathered
                           if item[scheme_index][rank_index][0]]
                lower = tuple(min(item[1][axis] for item in present) for axis in range(3))
                upper = tuple(max(item[2][axis] for item in present) for axis in range(3))
                boxes.append((lower, upper))
            start = end
        result.append(tuple(boxes))
        candidate_costs.append(tuple(costs))
    if local_costs is not None:
        return tuple(result), tuple(candidate_costs)
    return tuple(result)


def _regularized_aabb_dimensions(box, global_bounds):
    if box is None:
        return None
    lower, upper = box
    global_lower, global_upper = global_bounds
    global_spans = tuple(max(0.0, global_upper[a] - global_lower[a]) for a in range(3))
    scale = max(global_spans, default=0.0)
    coordinate_scale = max(1.0, *(abs(value) for side in global_bounds for value in side))
    default_floor = max(scale / _MORTON_COORDINATE_LIMIT, math.ulp(coordinate_scale))
    floors = tuple(
        max(span / _MORTON_COORDINATE_LIMIT, default_floor if span == 0.0 else 0.0)
        for span in global_spans
    )
    return tuple(max(upper[a] - lower[a], floors[a]) for a in range(3))


def _regularized_aabb_shape(box, global_bounds):
    if box is None:
        return None
    lengths = _regularized_aabb_dimensions(box, global_bounds)
    # Logaritmos evitan overflow en productos de extensiones extremas.
    log_volume = math.fsum(math.log(length) for length in lengths)
    log_aspect = math.log(max(lengths)) - math.log(min(lengths))
    return log_volume, log_aspect


def _exp_or_none(value):
    try:
        result = math.exp(value)
    except OverflowError:
        return None
    return result if math.isfinite(result) else None


def _weighted_geometry_diagnostics(candidate_boxes, reference_boxes, global_bounds,
                                   max_volume_ratio, max_aspect_ratio,
                                   candidate_counts=None, reference_counts=None):
    """Describe each rank's candidate geometry against count for the same state."""
    rank_reports = []
    fallback_reason = None
    log_volume_limit = math.log(max_volume_ratio)
    log_aspect_limit = math.log(max_aspect_ratio)
    for rank, (candidate_box, reference_box) in enumerate(
        zip(candidate_boxes, reference_boxes)
    ):
        candidate_count = None if candidate_counts is None else candidate_counts[rank]
        reference_count = None if reference_counts is None else reference_counts[rank]
        detail = {
            "rank": rank,
            "candidate_particles": candidate_count,
            "reference_particles": reference_count,
            "candidate_aabb": candidate_box,
            "reference_aabb": reference_box,
            "candidate_dimensions": None,
            "reference_dimensions": None,
            "candidate_effective_dimensions": None,
            "reference_effective_dimensions": None,
            "candidate_volume": None,
            "reference_volume": None,
            "volume_ratio": None,
            "volume_log_ratio": None,
            "candidate_aspect_ratio": None,
            "reference_aspect_ratio": None,
            "aspect_ratio_ratio": None,
            "aspect_log_ratio": None,
            "rejection_reasons": (),
        }
        reasons = []
        if (candidate_box is None) != (reference_box is None):
            reasons.append("occupancy_changed")
            reason_code = f"weighted_aabb_occupancy_changed_rank_{rank}"
        elif candidate_box is None:
            detail.update({
                "candidate_volume": 0.0,
                "reference_volume": 0.0,
                "volume_ratio": 1.0,
                "volume_log_ratio": 0.0,
                "candidate_aspect_ratio": 1.0,
                "reference_aspect_ratio": 1.0,
                "aspect_ratio_ratio": 1.0,
                "aspect_log_ratio": 0.0,
            })
            reason_code = None
        else:
            candidate_dimensions = tuple(
                candidate_box[1][axis] - candidate_box[0][axis]
                for axis in range(3)
            )
            reference_dimensions = tuple(
                reference_box[1][axis] - reference_box[0][axis]
                for axis in range(3)
            )
            candidate_shape = _regularized_aabb_shape(candidate_box, global_bounds)
            reference_shape = _regularized_aabb_shape(reference_box, global_bounds)
            candidate_effective_dimensions = _regularized_aabb_dimensions(
                candidate_box, global_bounds
            )
            reference_effective_dimensions = _regularized_aabb_dimensions(
                reference_box, global_bounds
            )
            volume_log_ratio = candidate_shape[0] - reference_shape[0]
            aspect_log_ratio = candidate_shape[1] - reference_shape[1]
            volume_ratio = _exp_or_none(volume_log_ratio)
            aspect_ratio_ratio = _exp_or_none(aspect_log_ratio)
            candidate_volume = _exp_or_none(candidate_shape[0])
            reference_volume = _exp_or_none(reference_shape[0])
            candidate_aspect_ratio = _exp_or_none(candidate_shape[1])
            reference_aspect_ratio = _exp_or_none(reference_shape[1])
            numeric_values = (
                volume_log_ratio, aspect_log_ratio, volume_ratio,
                aspect_ratio_ratio, candidate_volume, reference_volume,
                candidate_aspect_ratio, reference_aspect_ratio,
            )
            if any(value is None or not math.isfinite(value) for value in numeric_values):
                reasons.append("invalid_geometry")
                reason_code = f"invalid_weighted_aabb_geometry_rank_{rank}"
            else:
                if volume_log_ratio > log_volume_limit:
                    reasons.append("volume_ratio_exceeds_limit")
                if aspect_log_ratio > log_aspect_limit:
                    reasons.append("aspect_ratio_exceeds_limit")
                if "volume_ratio_exceeds_limit" in reasons:
                    reason_code = f"weighted_aabb_volume_limit_rank_{rank}"
                elif "aspect_ratio_exceeds_limit" in reasons:
                    reason_code = f"weighted_aabb_aspect_limit_rank_{rank}"
                else:
                    reason_code = None
            detail.update({
                "candidate_dimensions": candidate_dimensions,
                "reference_dimensions": reference_dimensions,
                "candidate_effective_dimensions": candidate_effective_dimensions,
                "reference_effective_dimensions": reference_effective_dimensions,
                "candidate_volume": candidate_volume,
                "reference_volume": reference_volume,
                "volume_ratio": volume_ratio,
                "volume_log_ratio": volume_log_ratio,
                "candidate_aspect_ratio": candidate_aspect_ratio,
                "reference_aspect_ratio": reference_aspect_ratio,
                "aspect_ratio_ratio": aspect_ratio_ratio,
                "aspect_log_ratio": aspect_log_ratio,
            })
        detail["rejection_reasons"] = tuple(reasons)
        rank_reports.append(detail)
        if fallback_reason is None and reason_code is not None:
            fallback_reason = reason_code
    return tuple(rank_reports), fallback_reason


def _check_weighted_geometry(weighted_boxes, count_boxes, global_bounds,
                             max_volume_ratio, max_aspect_ratio):
    """Compatibilidad con validadores anteriores; devuelve razones relativas a count."""
    reports, reason = _weighted_geometry_diagnostics(
        weighted_boxes, count_boxes, global_bounds,
        max_volume_ratio, max_aspect_ratio,
    )
    volume_log_ratios = []
    aspect_ratios = []
    for report in reports:
        volume_log_ratios.append(report["volume_log_ratio"])
        aspect_ratios.append(report["aspect_ratio_ratio"])
    return volume_log_ratios, aspect_ratios, reason


def _regularized_cut_neighborhood(weighted_cuts, count_ends, global_count,
                                  interval_count, min_particles, max_particles):
    """Genera hasta 32 vectores contiguos cerca de cuantiles ponderados.

    El radio es aproximadamente la población media de un intervalo Morton.
    Incluye siempre los cortes count como candidato explícito, además de
    interpolaciones y desplazamientos cercanos a los cuantiles ponderados.
    Para más de nueve rangos se conserva una muestra determinista y
    aproximadamente uniforme de las alternativas por corte.
    """
    process_count = len(weighted_cuts) + 1
    count_cuts = tuple(count_ends[:-1])
    weighted_cuts = tuple(weighted_cuts)
    candidates = []
    seen = set()

    def add(candidate, enforce_particle_limits=True, allow_empty_ranks=False):
        candidate = tuple(candidate)
        if candidate in seen:
            return
        if len(candidate) != process_count - 1:
            return
        if any(candidate[index] > candidate[index + 1]
               for index in range(len(candidate) - 1)):
            return
        if (not allow_empty_ranks
                and any(candidate[index] == candidate[index + 1]
                        for index in range(len(candidate) - 1))):
            return
        if candidate and (candidate[0] < 0 or candidate[-1] > global_count):
            return
        sizes = ((candidate[0],) + tuple(
            candidate[index] - candidate[index - 1]
            for index in range(1, len(candidate))
        ) + (global_count - candidate[-1],)) if candidate else (global_count,)
        if (enforce_particle_limits
                and any(size < min_particles or size > max_particles for size in sizes)):
            return
        seen.add(candidate)
        candidates.append(candidate)

    add(weighted_cuts)
    add(count_cuts, enforce_particle_limits=False, allow_empty_ranks=True)
    if weighted_cuts == count_cuts:
        return tuple(candidates), 0

    for numerator in (1, 2, 3):
        add(tuple(
            int(math.floor(weighted + (count - weighted) * numerator / 4.0 + 0.5))
            for weighted, count in zip(weighted_cuts, count_cuts)
        ))

    radius = max(1, math.ceil(global_count / max(1, interval_count)))
    for shift in (-radius, radius):
        add(tuple(cut + shift for cut in weighted_cuts))

    alternatives = []
    for boundary in range(process_count - 1):
        for replacement in (
            weighted_cuts[boundary] - radius,
            weighted_cuts[boundary] + radius,
            count_cuts[boundary],
        ):
            variant = list(weighted_cuts)
            variant[boundary] = replacement
            alternatives.append(tuple(variant))

    remaining = max(0, _MAX_REGULARIZED_CANDIDATES - len(candidates))
    if len(alternatives) <= remaining:
        selected_alternatives = alternatives
    elif remaining:
        # Muestreo uniforme y estable que cubre todos los cortes cuando P es
        # grande, en lugar de favorecer siempre los primeros límites.
        indices = sorted({(index * len(alternatives)) // remaining
                          for index in range(remaining)})
        selected_alternatives = [alternatives[index] for index in indices]
    else:
        selected_alternatives = []
    for candidate in selected_alternatives:
        add(candidate)

    count_rejected = len(alternatives) - len(selected_alternatives)
    return tuple(candidates[:_MAX_REGULARIZED_CANDIDATES]), count_rejected


def _validate_geometry_ratio(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} debe ser un número real finito mayor o igual a 1.")
    value = float(value)
    if not math.isfinite(value) or value < 1.0:
        raise ValueError(f"{name} debe ser un número real finito mayor o igual a 1.")
    return value


def _finite_real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} debe ser un número real.")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} debe ser finito.")
    return value


def _sync_error(comm, error, phase, diagnostics=None):
    report = None if error is None else (type(error).__name__, str(error))
    started = MPI.Wtime() if diagnostics is not None else None
    reports = comm.allgather(report)
    if diagnostics is not None:
        diagnostics.add_time("mpi_error_coordination", MPI.Wtime() - started)
    for source, item in enumerate(reports):
        if item is not None:
            error_name, message = item
            error_type = {"TypeError": TypeError, "ValueError": ValueError,
                          "OverflowError": OverflowError}.get(error_name, RuntimeError)
            raise error_type(f"Error MPI en {phase}, rango {source} ({error_name}): {message}")


def _state_record(global_id, position, velocity, mass):
    if isinstance(global_id, bool) or not isinstance(global_id, int) or not 0 <= global_id < (1 << 63):
        raise ValueError("El ID global debe caber en un int64 no negativo.")
    if len(position) != 3 or len(velocity) != 3:
        raise ValueError("Posiciones y velocidades deben tener tres componentes.")
    values = tuple(_finite_real(value, "Componente del estado") for value in (*position, *velocity))
    mass = _finite_real(mass, "masa")
    if mass < 0:
        raise ValueError("Las masas no pueden ser negativas.")
    return (global_id, *values, mass)


def _exchange_records(comm, buckets, diagnostics=None, phase_prefix="migration_exchange"):
    """Migra registros estado por destino usando MPI.BYTE y conteos en bytes."""
    process_count = comm.Get_size()
    send_buffer = bytearray()
    send_counts = []
    local_error = None
    started = MPI.Wtime() if diagnostics is not None else None
    try:
        if len(buckets) != process_count:
            raise ValueError("Debe existir un bucket por rango MPI.")
        for bucket in buckets:
            for record in bucket:
                send_buffer.extend(_STATE_RECORD.pack(*record))
            byte_count = len(bucket) * _STATE_RECORD.size
            if byte_count > _MAX_MPI_COUNT:
                raise OverflowError("El conteo de bytes supera el límite MPI de 32 bits.")
            send_counts.append(byte_count)
        if len(send_buffer) > _MAX_MPI_COUNT:
            raise OverflowError("El buffer de envío supera el límite MPI de 32 bits.")
    except Exception as error:
        local_error = error
    if diagnostics is not None:
        diagnostics.add_time(f"{phase_prefix}_packing", MPI.Wtime() - started)
    _sync_error(comm, local_error, "preparación de buffers Alltoallv", diagnostics)

    started = MPI.Wtime() if diagnostics is not None else None
    recv_counts = comm.alltoall(send_counts)
    if diagnostics is not None:
        diagnostics.add_time(f"{phase_prefix}_count_exchange", MPI.Wtime() - started)
        for destination, count in enumerate(send_counts):
            diagnostics.add(f"{phase_prefix}_particles_sent_to_{destination}",
                            count // _STATE_RECORD.size)
            diagnostics.add(f"{phase_prefix}_bytes_sent_to_{destination}", count)
        for source, count in enumerate(recv_counts):
            diagnostics.add(f"{phase_prefix}_particles_received_from_{source}",
                            count // _STATE_RECORD.size)
            diagnostics.add(f"{phase_prefix}_bytes_received_from_{source}", count)
            diagnostics.add(f"{phase_prefix}_particles_received", count // _STATE_RECORD.size)
            diagnostics.add(f"{phase_prefix}_bytes_received", count)
        diagnostics.add(f"{phase_prefix}_particles_sent",
                        sum(count // _STATE_RECORD.size for count in send_counts))
        diagnostics.add(f"{phase_prefix}_bytes_sent", sum(send_counts))

    local_error = None
    started = MPI.Wtime() if diagnostics is not None else None
    try:
        if any(count < 0 or count > _MAX_MPI_COUNT or count % _STATE_RECORD.size
               for count in recv_counts):
            raise ValueError("Conteos recibidos inválidos para registros de estado.")
        send_displacements = []
        receive_displacements = []
        offset = 0
        for count in send_counts:
            send_displacements.append(offset)
            offset += count
            if offset > _MAX_MPI_COUNT:
                raise OverflowError("Desplazamiento de envío supera el límite MPI.")
        offset = 0
        for count in recv_counts:
            receive_displacements.append(offset)
            offset += count
            if offset > _MAX_MPI_COUNT:
                raise OverflowError("Desplazamiento de recepción supera el límite MPI.")
        receive_buffer = bytearray(offset)
    except Exception as error:
        local_error = error
        send_displacements = []
        receive_displacements = []
        receive_buffer = bytearray()
    if diagnostics is not None:
        diagnostics.add_time(f"{phase_prefix}_buffer_preparation", MPI.Wtime() - started)
    _sync_error(comm, local_error, "validación de conteos Alltoallv", diagnostics)

    started = MPI.Wtime() if diagnostics is not None else None
    comm.Alltoallv(
        [send_buffer, send_counts, send_displacements, MPI.BYTE],
        [receive_buffer, recv_counts, receive_displacements, MPI.BYTE],
    )
    if diagnostics is not None:
        diagnostics.add_time(f"{phase_prefix}_alltoallv", MPI.Wtime() - started)
    received = []
    local_error = None
    started = MPI.Wtime() if diagnostics is not None else None
    try:
        for offset in range(0, len(receive_buffer), _STATE_RECORD.size):
            received.append(_STATE_RECORD.unpack_from(receive_buffer, offset))
    except Exception as error:
        local_error = error
    if diagnostics is not None:
        diagnostics.add_time(f"{phase_prefix}_reconstruction", MPI.Wtime() - started)
    _sync_error(comm, local_error, "desempaquetado de estados", diagnostics)
    return received


def _global_geometry(comm, local_positions):
    local_bounds = global_bounds(local_positions) if local_positions else None
    all_bounds = comm.allgather(local_bounds)
    present = [bounds for bounds in all_bounds if bounds is not None]
    if not present:
        return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    return (
        tuple(min(bounds[0][axis] for bounds in present) for axis in range(3)),
        tuple(max(bounds[1][axis] for bounds in present) for axis in range(3)),
    )


def _morton_repartition(comm, local_records, global_count, diagnostics=None, *,
                        partition_mode="count", morton_cost_config=None,
                        interval_costs=(), previous_acceleration_metrics=(),
                        min_particles_per_rank=0, max_particles_per_rank=None,
                        max_aabb_volume_ratio=_DEFAULT_MAX_AABB_VOLUME_RATIO,
                        max_aabb_aspect_ratio=_DEFAULT_MAX_AABB_ASPECT_RATIO):
    """Ordena por (Morton, ID) y distribuye por conteo o coste ponderado."""
    rank = comm.Get_rank()
    process_count = comm.Get_size()
    local_positions = tuple(record[1:4] for record in local_records)
    started = MPI.Wtime() if diagnostics is not None else None
    bounds = _global_geometry(comm, local_positions)
    if diagnostics is not None:
        diagnostics.add_time("migration_global_bounds", MPI.Wtime() - started)
    local_error = None
    keyed = []
    started = MPI.Wtime() if diagnostics is not None else None
    try:
        if diagnostics is None:
            keyed = sorted(
                (morton_key(record[1:4], bounds), record[0], record)
                for record in local_records
            )
        else:
            keyed = [
                (morton_key(record[1:4], bounds), record[0], record)
                for record in local_records
            ]
    except Exception as error:
        local_error = error
    if diagnostics is not None:
        diagnostics.add_time("migration_morton_key_generation", MPI.Wtime() - started)
        started = MPI.Wtime()
        keyed.sort()
        diagnostics.add_time("migration_local_sort", MPI.Wtime() - started)
    _sync_error(comm, local_error, "ordenamiento Morton local", diagnostics)

    # Muestras compactas (clave, ID), nunca datos de posición, velocidad o masa.
    sample_limit = min(len(keyed), max(0, 4 * (process_count - 1)))
    samples = []
    started = MPI.Wtime() if diagnostics is not None else None
    if sample_limit:
        sample_indices = sorted({((index + 1) * len(keyed)) // (sample_limit + 1)
                                 for index in range(sample_limit)})
        samples = [(keyed[index][0], keyed[index][1]) for index in sample_indices]
    if diagnostics is not None:
        diagnostics.add_time("migration_sample_generation", MPI.Wtime() - started)
        started = MPI.Wtime()
    all_samples = sorted(sample for rank_samples in comm.allgather(samples)
                         for sample in rank_samples)
    splitters = []
    if process_count > 1 and all_samples:
        splitters = [all_samples[min(len(all_samples) - 1,
                                     (rank_index * len(all_samples)) // process_count)]
                     for rank_index in range(1, process_count)]
    if diagnostics is not None:
        diagnostics.add_time("migration_sample_exchange_splitters", MPI.Wtime() - started)
        diagnostics.set("migration_local_samples", len(samples))
        diagnostics.set("migration_global_samples", len(all_samples))

    sample_buckets = [[] for _ in range(process_count)]
    started = MPI.Wtime() if diagnostics is not None else None
    for key, global_id, record in keyed:
        sample_buckets[bisect_left(splitters, (key, global_id))].append(record)
    if diagnostics is not None:
        diagnostics.add_time("migration_first_exchange_bucket_prep", MPI.Wtime() - started)
    started = MPI.Wtime() if diagnostics is not None else None
    received = _exchange_records(
        comm, sample_buckets, diagnostics, "migration_first_exchange"
    )
    if diagnostics is not None:
        diagnostics.add_time("migration_first_particle_exchange", MPI.Wtime() - started)

    local_error = None
    started = MPI.Wtime() if diagnostics is not None else None
    try:
        received.sort(key=lambda record: (morton_key(record[1:4], bounds), record[0]))
        if len(received) > global_count:
            raise ValueError("La redistribución recibió más partículas que global_count.")
    except Exception as error:
        local_error = error
    if diagnostics is not None:
        diagnostics.add_time("migration_first_receive_sort", MPI.Wtime() - started)
    _sync_error(comm, local_error, "ordenamiento de recepción Morton", diagnostics)

    # El modo count conserva exactamente el balance anterior. El modo weighted
    # sustituye solo los cortes de esta segunda redistribución.
    started = MPI.Wtime() if diagnostics is not None else None
    rank_counts = comm.allgather(len(received))
    if diagnostics is not None:
        diagnostics.add_time("migration_received_count_collection", MPI.Wtime() - started)
        diagnostics.set("migration_received_counts_by_rank", tuple(rank_counts))
    if sum(rank_counts) != global_count:
        _sync_error(comm, ValueError("La migración Morton perdió o duplicó partículas."),
                    "verificación de cardinalidad", diagnostics)
    started = MPI.Wtime() if diagnostics is not None else None
    prefix = sum(rank_counts[:rank])
    count_targets = partition_counts(global_count, process_count)
    if max_particles_per_rank is None:
        max_particles_per_rank = global_count
    cuts = None
    fallback_reason = None
    local_estimated_cost = 0.0
    local_observed_cost = 0.0
    count_boxes = weighted_boxes = None
    selected_regularized_boxes = None
    geometry_checked = False
    geometry_log_ratios = ()
    geometry_aspect_ratios = ()
    selected_geometry_log_ratios = ()
    selected_geometry_aspect_ratios = ()
    regularized_candidates_examined = 0
    regularized_candidates_valid = 0
    regularized_candidates_rejected = 0
    regularized_candidates_rejected_geometry = 0
    regularized_candidates_rejected_particle_limits = 0
    regularized_proposed_cuts = ()
    regularized_selected_cuts = ()
    regularized_candidate_diagnostics = ()
    regularized_count_candidate_included = False
    regularized_count_candidate_index = -1
    regularized_count_candidate_selected = False
    regularized_count_candidate_won_over_weighted = False
    regularized_count_candidate_decision = ""
    if partition_mode in ("weighted", "weighted_regularized"):
        local_keys = tuple(morton_key(record[1:4], bounds) for record in received)
        cuts, fallback_reason, local_estimated_cost, local_observed_cost = (
            choose_weighted_morton_cuts(
                comm, local_keys, bounds, interval_costs, global_count,
                morton_cost_config, min_particles_per_rank,
                max_particles_per_rank,
            )
        )
        if partition_mode == "weighted_regularized" and cuts is not None:
            max_aabb_volume_ratio = _validate_geometry_ratio(
                max_aabb_volume_ratio, "max_aabb_volume_ratio"
            )
            max_aabb_aspect_ratio = _validate_geometry_ratio(
                max_aabb_aspect_ratio, "max_aabb_aspect_ratio"
            )
            count_ends = []
            offset = 0
            for target_count in count_targets:
                offset += target_count
                count_ends.append(offset)
            regularized_proposed_cuts = tuple(cuts)
            candidates, _ = _regularized_cut_neighborhood(
                cuts, tuple(count_ends), global_count,
                morton_cost_config.interval_count,
                min_particles_per_rank, max_particles_per_rank,
            )
            count_cuts = tuple(count_ends[:-1])
            count_candidate_indices = tuple(
                index for index, candidate in enumerate(candidates)
                if tuple(candidate) == count_cuts
            )
            regularized_count_candidate_included = bool(count_candidate_indices)
            if count_candidate_indices:
                regularized_count_candidate_index = count_candidate_indices[0]
            regularized_candidates_examined = len(candidates)
            try:
                if candidates:
                    estimate_rates = tuple(
                        item["global_estimated_remote_evaluations"] / item["global_particles"]
                        if item["global_particles"] else 0.0
                        for item in interval_costs
                    )
                    local_candidate_costs = tuple(
                        estimate_rates[interval_index(key, morton_cost_config.interval_bits)]
                        for key in local_keys
                    )
                    candidate_schemes = (
                        tuple(count_ends),
                        *(tuple(candidate) + (global_count,) for candidate in candidates),
                    )
                    summaries, candidate_costs = _candidate_aabb_summaries(
                        comm, received, prefix, candidate_schemes, global_count,
                        local_costs=local_candidate_costs,
                    )
                    count_boxes = summaries[0]
                    weighted_boxes = summaries[1]
                    geometry_checked = True
                    geometry_log_ratios, geometry_aspect_ratios, _ = (
                        _check_weighted_geometry(
                            weighted_boxes, count_boxes, bounds,
                            max_aabb_volume_ratio, max_aabb_aspect_ratio,
                        )
                    )
                    selected_score = None
                    selected_index = None
                    candidate_reports = []
                    valid_candidate_scores = {}
                    for candidate_index, candidate in enumerate(candidates, start=1):
                        candidate_boxes = summaries[candidate_index]
                        candidate_sizes = (
                            candidate[0], *(candidate[index] - candidate[index - 1]
                                             for index in range(1, len(candidate))),
                            global_count - candidate[-1],
                        ) if candidate else (global_count,)
                        rank_reports, geometry_reason = _weighted_geometry_diagnostics(
                            candidate_boxes, count_boxes, bounds,
                            max_aabb_volume_ratio, max_aabb_aspect_ratio,
                            candidate_sizes, count_targets,
                        )
                        particle_limit_reasons = tuple(
                            f"rank_{rank}:particle_count_limit_exceeded"
                            for rank, size in enumerate(candidate_sizes)
                            if size < min_particles_per_rank
                            or size > max_particles_per_rank
                        )
                        rejection_reasons = tuple(
                            f"rank_{detail['rank']}:{reason}"
                            for detail in rank_reports
                            for reason in detail["rejection_reasons"]
                        ) + particle_limit_reasons
                        candidate_valid = geometry_reason is None and not particle_limit_reasons
                        report = {
                            "candidate_index": candidate_index - 1,
                            "cuts": tuple(candidate),
                            "particles_per_rank": tuple(candidate_sizes),
                            "reference_particles_per_rank": tuple(count_targets),
                            "is_count_candidate": tuple(candidate) == count_cuts,
                            "is_weighted_proposal": (
                                tuple(candidate) == regularized_proposed_cuts
                            ),
                            "valid": candidate_valid,
                            "rejection_reasons": rejection_reasons,
                            "ranks": rank_reports,
                        }
                        candidate_reports.append(report)
                        if geometry_reason is not None:
                            regularized_candidates_rejected_geometry += 1
                        if particle_limit_reasons:
                            regularized_candidates_rejected_particle_limits += 1
                        if not candidate_valid:
                            regularized_candidates_rejected += 1
                            continue
                        regularized_candidates_valid += 1
                        score = (
                            max(candidate_costs[candidate_index], default=0.0),
                            max(candidate_sizes, default=0) - min(candidate_sizes, default=0),
                            sum(abs(value - original) for value, original
                                in zip(candidate, regularized_proposed_cuts)),
                            candidate,
                        )
                        valid_candidate_scores[candidate_index - 1] = score
                        if selected_score is None or score < selected_score:
                            selected_score = score
                            selected_index = candidate_index
                            selected_regularized_boxes = candidate_boxes
                            selected_geometry_log_ratios = tuple(
                                detail["volume_log_ratio"] for detail in rank_reports
                            )
                            selected_geometry_aspect_ratios = tuple(
                                detail["aspect_ratio_ratio"] for detail in rank_reports
                            )
                    for candidate_index, report in enumerate(candidate_reports):
                        if not report["valid"]:
                            report["selection_status"] = "rejected"
                            report["selection_reason"] = ";".join(
                                report["rejection_reasons"]
                            )
                        elif candidate_index == selected_index - 1:
                            report["selection_status"] = "selected"
                            report["selection_reason"] = "minimum_selection_score"
                        else:
                            report["selection_status"] = "valid_not_selected"
                            report["selection_reason"] = (
                                "higher_selection_score_than_selected_candidate"
                            )
                    regularized_candidate_diagnostics = tuple(candidate_reports)
                    if regularized_count_candidate_included:
                        count_report = candidate_reports[
                            regularized_count_candidate_index
                        ]
                        if not count_report["valid"]:
                            regularized_count_candidate_decision = (
                                "rejected:" + ";".join(count_report["rejection_reasons"])
                            )
                        elif selected_index - 1 == regularized_count_candidate_index:
                            competing_weighted = any(
                                report["valid"] and not report["is_count_candidate"]
                                for report in candidate_reports
                            )
                            regularized_count_candidate_selected = True
                            regularized_count_candidate_won_over_weighted = competing_weighted
                            regularized_count_candidate_decision = (
                                "selected_over_valid_weighted_candidates"
                                if competing_weighted else "selected_as_only_valid_candidate"
                            )
                        else:
                            regularized_count_candidate_decision = (
                                "valid_but_outscored_by_weighted_candidate"
                            )
                    else:
                        regularized_count_candidate_decision = (
                            "count_candidate_not_generated"
                        )
                    if selected_index is None:
                        cuts = None
                        fallback_reason = "no_geometry_valid_regularized_candidate"
                    else:
                        cuts = candidates[selected_index - 1]
                        regularized_selected_cuts = tuple(cuts)
                else:
                    cuts = None
                    fallback_reason = "no_regularized_candidate_respects_particle_limits"
            except (TypeError, ValueError, OverflowError):
                cuts = None
                fallback_reason = "invalid_regularized_candidate_summaries"
                if not regularized_count_candidate_decision:
                    regularized_count_candidate_decision = (
                        "candidate_evaluation_failed:" + fallback_reason
                    )
            if cuts is None:
                regularized_selected_cuts = tuple(count_ends[:-1])

    if cuts is None:
        if (partition_mode == "weighted_regularized"
                and not regularized_count_candidate_decision):
            regularized_count_candidate_decision = (
                "count_candidate_not_evaluated:"
                + (fallback_reason or "no_weighted_candidate")
            )
        target_counts = count_targets
        if any(size < min_particles_per_rank or size > max_particles_per_rank
               for size in target_counts):
            raise ValueError(
                "El balance por conteo de respaldo viola los límites de partículas por rango."
            )
        target_ends = []
        total = 0
        for count in target_counts:
            total += count
            target_ends.append(total)
        if partition_mode == "weighted_regularized" and not regularized_selected_cuts:
            regularized_selected_cuts = tuple(target_ends[:-1])
    else:
        target_counts = (
            cuts[0], *(cuts[index] - cuts[index - 1]
                       for index in range(1, len(cuts))),
            global_count - cuts[-1],
        ) if cuts else (global_count,)
        target_ends = list(cuts)
    balance_buckets = [[] for _ in range(process_count)]
    for local_offset, record in enumerate(received):
        global_offset = prefix + local_offset
        destination = bisect_right(target_ends, global_offset)
        destination = min(destination, process_count - 1)
        balance_buckets[destination].append(record)
    if diagnostics is not None:
        diagnostics.add_time("migration_exact_balance", MPI.Wtime() - started)
    started = MPI.Wtime() if diagnostics is not None else None
    balanced = _exchange_records(
        comm, balance_buckets, diagnostics, "migration_second_exchange"
    )
    if diagnostics is not None:
        diagnostics.add_time("migration_second_particle_exchange", MPI.Wtime() - started)

    local_error = None
    started = MPI.Wtime() if diagnostics is not None else None
    try:
        balanced.sort(key=lambda record: (morton_key(record[1:4], bounds), record[0]))
        if len(balanced) != target_counts[rank]:
            raise ValueError("La redistribución final no produjo el conteo esperado.")
    except Exception as error:
        local_error = error
    if diagnostics is not None:
        diagnostics.add_time("migration_final_sort", MPI.Wtime() - started)
    _sync_error(comm, local_error, "validación del balance Morton", diagnostics)

    final_counts = target_counts
    if cuts is not None:
        estimate_rates = tuple(
            item["global_estimated_remote_evaluations"] / item["global_particles"]
            if item["global_particles"] else 0.0
            for item in interval_costs
        )
        observed_rates = tuple(
            item["global_remote_evaluations_observed"] / item["global_sampled_targets"]
            if item["global_sampled_targets"] else 0.0
            for item in interval_costs
        )
        local_estimated_cost = math.fsum(
            estimate_rates[interval_index(morton_key(record[1:4], bounds),
                                          morton_cost_config.interval_bits)]
            for record in balanced
        )
        local_observed_cost = math.fsum(
            observed_rates[interval_index(morton_key(record[1:4], bounds),
                                          morton_cost_config.interval_bits)]
            for record in balanced
        )
    local_error = None
    block = None
    started = MPI.Wtime() if diagnostics is not None else None
    try:
        indices = tuple(record[0] for record in balanced)
        positions = tuple(tuple(record[1:4]) for record in balanced)
        velocities = tuple(tuple(record[4:7]) for record in balanced)
        masses = tuple(record[7] for record in balanced)
        keys = tuple(morton_key(position, bounds) for position in positions)
        partition_metrics = ()
        if partition_mode in ("weighted", "weighted_regularized") or diagnostics is not None:
            let_metrics = dict(previous_acceleration_metrics)
            migration_sent_records = len(local_records) + len(received)
            migration_received_records = len(received) + len(balanced)
            partition_metrics = (
                ("mode_requested", partition_mode),
                ("mode_used", partition_mode if cuts is not None else "count"),
                ("fallback_reason", fallback_reason or ""),
                ("particles_local", len(balanced)),
                ("estimated_cost_assigned", local_estimated_cost if cuts is not None else None),
                ("sample_observed_cost_assigned", local_observed_cost if cuts is not None else None),
                ("observed_cost_before_migration", let_metrics.get(
                    "remote_force_evaluations_observed", 0
                )),
                ("let_records_sent", let_metrics.get("let_records_sent", 0)),
                ("let_records_received", let_metrics.get("let_records_received", 0)),
                ("let_bytes_sent", let_metrics.get("let_bytes_sent", 0)),
                ("let_bytes_received", let_metrics.get("let_bytes_received", 0)),
                ("migration_records_sent", migration_sent_records),
                ("migration_records_received", migration_received_records),
                ("migration_bytes_sent", migration_sent_records * _STATE_RECORD.size),
                ("migration_bytes_received", migration_received_records * _STATE_RECORD.size),
                ("aabb_volume_log_ratio", geometry_log_ratios[rank]
                 if len(geometry_log_ratios) > rank else None),
                ("aabb_aspect_ratio", geometry_aspect_ratios[rank]
                 if len(geometry_aspect_ratios) > rank else None),
                ("aabb_candidate_weighted", weighted_boxes[rank]
                 if geometry_checked else None),
                ("aabb_reference_count", count_boxes[rank]
                 if geometry_checked else None),
                ("regularized_candidates_examined", regularized_candidates_examined),
                ("regularized_candidates_valid", regularized_candidates_valid),
                ("regularized_candidates_rejected", regularized_candidates_rejected),
                ("regularized_candidates_rejected_geometry",
                 regularized_candidates_rejected_geometry),
                ("regularized_candidates_rejected_particle_limits",
                 regularized_candidates_rejected_particle_limits),
                ("regularized_proposed_cuts", regularized_proposed_cuts),
                ("regularized_selected_cuts", regularized_selected_cuts),
                ("regularized_candidate_diagnostics",
                 regularized_candidate_diagnostics),
                ("regularized_count_candidate_included",
                 regularized_count_candidate_included),
                ("regularized_count_candidate_index",
                 regularized_count_candidate_index),
                ("regularized_count_candidate_selected",
                 regularized_count_candidate_selected),
                ("regularized_count_candidate_won_over_weighted",
                 regularized_count_candidate_won_over_weighted),
                ("regularized_count_candidate_decision",
                 regularized_count_candidate_decision),
                ("aabb_selected_regularized", selected_regularized_boxes[rank]
                 if selected_regularized_boxes is not None else None),
                ("aabb_selected_volume_log_ratio",
                 selected_geometry_log_ratios[rank]
                 if len(selected_geometry_log_ratios) > rank else None),
                ("aabb_selected_aspect_ratio",
                 selected_geometry_aspect_ratios[rank]
                 if len(selected_geometry_aspect_ratios) > rank else None),
            )
        block = ParticleBlock(indices, positions, velocities, masses, keys,
                              global_count, bounds, final_counts, partition_metrics)
    except Exception as error:
        local_error = error
    if diagnostics is not None:
        diagnostics.add_time("migration_particleblock_reconstruction", MPI.Wtime() - started)
    _sync_error(comm, local_error, "construcción del ParticleBlock redistribuido", diagnostics)
    if diagnostics is not None:
        diagnostics.set("particles_after_migration", len(block.indices))
        diagnostics.set("partition_mode_requested", partition_mode)
        diagnostics.set("partition_mode_used", partition_mode if cuts is not None else "count")
        diagnostics.set("partition_fallback_reason", fallback_reason or "")
        diagnostics.set("weighted_cost_estimated", local_estimated_cost if cuts is not None else 0.0)
        diagnostics.set("weighted_cost_observed_before_migration", dict(previous_acceleration_metrics).get(
            "remote_force_evaluations_observed", 0
        ))
        diagnostics.set("weighted_partition_particles", len(block.indices))
        diagnostics.set("migration_state_records_sent", migration_sent_records)
        diagnostics.set("migration_state_records_received", migration_received_records)
        diagnostics.set("migration_state_bytes_sent", migration_sent_records * _STATE_RECORD.size)
        diagnostics.set("migration_state_bytes_received", migration_received_records * _STATE_RECORD.size)
        diagnostics.set("weighted_sample_observed_cost_assigned", local_observed_cost if cuts is not None else 0.0)
        diagnostics.set("aabb_volume_log_ratio", geometry_log_ratios[rank]
                        if len(geometry_log_ratios) > rank
                        and geometry_log_ratios[rank] is not None else 0.0)
        diagnostics.set("aabb_aspect_ratio", geometry_aspect_ratios[rank]
                        if len(geometry_aspect_ratios) > rank
                        and geometry_aspect_ratios[rank] is not None else 1.0)
        diagnostics.set("aabb_candidate_weighted",
                        weighted_boxes[rank] if geometry_checked else None)
        diagnostics.set("aabb_reference_count",
                        count_boxes[rank] if geometry_checked else None)
        diagnostics.set("regularized_candidates_examined",
                        regularized_candidates_examined)
        diagnostics.set("regularized_candidates_valid", regularized_candidates_valid)
        diagnostics.set("regularized_candidates_rejected", regularized_candidates_rejected)
        diagnostics.set("regularized_candidates_rejected_geometry",
                        regularized_candidates_rejected_geometry)
        diagnostics.set("regularized_candidates_rejected_particle_limits",
                        regularized_candidates_rejected_particle_limits)
        diagnostics.set("regularized_proposed_cuts", regularized_proposed_cuts)
        diagnostics.set("regularized_selected_cuts", regularized_selected_cuts)
        diagnostics.set("regularized_candidate_diagnostics",
                        regularized_candidate_diagnostics)
        diagnostics.set("regularized_count_candidate_included",
                        regularized_count_candidate_included)
        diagnostics.set("regularized_count_candidate_index",
                        regularized_count_candidate_index)
        diagnostics.set("regularized_count_candidate_selected",
                        regularized_count_candidate_selected)
        diagnostics.set("regularized_count_candidate_won_over_weighted",
                        regularized_count_candidate_won_over_weighted)
        diagnostics.set("regularized_count_candidate_decision",
                        regularized_count_candidate_decision)
        diagnostics.set("aabb_selected_regularized",
                        selected_regularized_boxes[rank]
                        if selected_regularized_boxes is not None else None)
        diagnostics.set("aabb_selected_volume_log_ratio",
                        selected_geometry_log_ratios[rank]
                        if len(selected_geometry_log_ratios) > rank else 0.0)
        diagnostics.set("aabb_selected_aspect_ratio",
                        selected_geometry_aspect_ratios[rank]
                        if len(selected_geometry_aspect_ratios) > rank else 0.0)
    return block


def _attach_acceleration_metrics(block, acceleration_block):
    """Guarda el diagnóstico local en el resultado aunque diagnostics sea None."""
    metrics = dict(block.partition_metrics)
    metrics.update(dict(acceleration_block.communication_metrics))
    if acceleration_block.morton_interval_costs:
        metrics["estimated_cost_local_targets"] = math.fsum(
            item["local_estimated_remote_evaluations"]
            for item in acceleration_block.morton_interval_costs
        )
        metrics["sample_observed_cost_local_targets"] = math.fsum(
            item["local_remote_evaluations_observed"]
            for item in acceleration_block.morton_interval_costs
        )
    return ParticleBlock(
        block.indices, block.positions, block.velocities, block.masses,
        block.keys, block.global_count, block.bounds, block.counts,
        tuple(sorted(metrics.items())),
    )


def integrate(comm, positions=None, velocities=None, masses=None, *, dt, steps,
              theta, G=1.0, epsilon=0.01, root=0, diagnostics=None,
              partition_mode="count", morton_cost_config=None,
              min_particles_per_rank=None, max_particles_per_rank=None,
              max_aabb_volume_ratio=_DEFAULT_MAX_AABB_VOLUME_RATIO,
              max_aabb_aspect_ratio=_DEFAULT_MAX_AABB_ASPECT_RATIO,
              observer=None, observe_every=1, remote_kernel=None):
    """Integra por KDK y devuelve el estado Morton local de cada rango.

    Las entradas globales se proporcionan únicamente en ``root``. Los
    identificadores globales iniciales son sus índices en esas secuencias.
    ``partition_mode`` usa por defecto el balance actual por conteo; ``weighted``
    usa los costes LET muestreados del cálculo anterior. ``weighted_regularized``
    además compara las AABB candidatas con las de count y cae a conteo si excede
    los límites geométricos configurados. Los límites predeterminados de 1.25
    permiten variaciones moderadas y bloquean expansiones marcadas; son guardas
    iniciales, deliberadamente no ajustadas a una semilla.
    Los diagnósticos son opcionales: el modo weighted conserva sus métricas
    locales en ``ParticleBlock.partition_metrics`` aunque no se pase diagnostics.
    observer(paso, bloque) se invoca en todos los rangos al completar un paso
    múltiplo de observe_every y al finalizar.
    """
    local_error = None
    try:
        dt = _finite_real(dt, "dt")
        theta = _finite_real(theta, "theta")
        G = _finite_real(G, "G")
        epsilon = _finite_real(epsilon, "epsilon")
        if dt <= 0 or G <= 0 or epsilon <= 0 or theta < 0:
            raise ValueError("Se requiere dt, G y epsilon positivos, y theta no negativo.")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError("steps debe ser un entero no negativo.")
        if observer is not None and not callable(observer):
            raise TypeError("observer debe ser invocable.")
        remote_kernel = resolve_remote_kernel(remote_kernel)
        if isinstance(observe_every, bool) or not isinstance(observe_every, int) or observe_every <= 0:
            raise ValueError("observe_every debe ser un entero positivo.")
        if isinstance(root, bool) or not isinstance(root, int) or not 0 <= root < comm.Get_size():
            raise ValueError("root debe ser un rango MPI válido.")
        if diagnostics is not None and not all(
            hasattr(diagnostics, name)
            for name in ("begin_step", "end_step", "measure", "add_time")
        ):
            raise TypeError("diagnostics debe ser un recolector compatible con MPIDiagnostics.")
        diagnostic_cost_config = getattr(diagnostics, "morton_cost_config", None)
        if morton_cost_config is None:
            morton_cost_config = diagnostic_cost_config
        elif (diagnostic_cost_config is not None
              and diagnostic_cost_config != morton_cost_config):
            raise ValueError("morton_cost_config difiere de la configuración en diagnostics.")
        if partition_mode not in ("count", "weighted", "weighted_regularized"):
            raise ValueError(
                "partition_mode debe ser 'count', 'weighted' o 'weighted_regularized'."
            )
        max_aabb_volume_ratio = _validate_geometry_ratio(
            max_aabb_volume_ratio, "max_aabb_volume_ratio"
        )
        max_aabb_aspect_ratio = _validate_geometry_ratio(
            max_aabb_aspect_ratio, "max_aabb_aspect_ratio"
        )
        if morton_cost_config is not None and not isinstance(morton_cost_config, MortonCostConfig):
            raise TypeError("morton_cost_config debe ser MortonCostConfig o None.")
        if partition_mode in ("weighted", "weighted_regularized") and morton_cost_config is None:
            morton_cost_config = MortonCostConfig()
        for name, value in (("min_particles_per_rank", min_particles_per_rank),
                            ("max_particles_per_rank", max_particles_per_rank)):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} debe ser un entero no negativo o None.")
        if (min_particles_per_rank is not None and max_particles_per_rank is not None
                and min_particles_per_rank > max_particles_per_rank):
            raise ValueError("min_particles_per_rank no puede superar max_particles_per_rank.")
        cost_signature = None if morton_cost_config is None else (
            morton_cost_config.interval_bits,
            morton_cost_config.samples_per_interval,
            morton_cost_config.max_relative_bounds_change,
            morton_cost_config.max_interval_distribution_drift,
        )
        parameters = (dt, steps, theta, G, epsilon, root, partition_mode,
                      cost_signature, min_particles_per_rank,
                      max_particles_per_rank, max_aabb_volume_ratio,
                      max_aabb_aspect_ratio, observer is not None, observe_every, remote_kernel)
    except Exception as error:
        local_error = error
        parameters = None
    _sync_error(comm, local_error, "validación de parámetros")
    if len(set(comm.allgather(parameters))) != 1:
        raise ValueError("Todos los rangos deben utilizar los mismos parámetros KDK.")

    if diagnostics is not None:
        diagnostics.begin_step(0, comm.Get_rank(), 0)
        with diagnostics.measure("initial_particle_distribution"):
            block = distribute_particles(comm, positions, velocities, masses, root=root)
        diagnostics.set("receiver_aabb", _aabb_diagnostic(block.positions))
        diagnostics.set("aabb_before_migration", _aabb_diagnostic(block.positions))
        diagnostics.set("aabb_after_migration", _aabb_diagnostic(block.positions))
    else:
        block = distribute_particles(comm, positions, velocities, masses, root=root)
    minimum = 0 if min_particles_per_rank is None else min_particles_per_rank
    maximum = block.global_count if max_particles_per_rank is None else max_particles_per_rank
    local_error = None
    try:
        if minimum * comm.Get_size() > block.global_count or maximum * comm.Get_size() < block.global_count:
            raise ValueError("Los límites de partículas por rango no son globalmente factibles.")
        if any(count < minimum or count > maximum for count in block.counts):
            raise ValueError("La distribución inicial por conteo viola los límites configurados.")
    except Exception as error:
        local_error = error
    _sync_error(comm, local_error, "validación de límites de partición", diagnostics)
    if steps == 0 or block.global_count == 0:
        if diagnostics is not None:
            diagnostics.end_step(len(block.indices))
        return block

    local_error = None
    tree = None
    try:
        if diagnostics is not None:
            with diagnostics.measure("initial_local_octree_construction"):
                tree = LocalOctree(block)
        else:
            tree = LocalOctree(block)
    except Exception as error:
        local_error = error
    _sync_error(comm, local_error, "construcción inicial del octree local", diagnostics)
    if diagnostics is not None:
        with diagnostics.measure("initial_acceleration_calculation"):
            acceleration_block = compute_local_accelerations(
                comm, tree, theta, G=G, epsilon=epsilon, diagnostics=diagnostics,
                morton_cost_config=morton_cost_config, remote_kernel=remote_kernel,
            )
        diagnostics.end_step(len(block.indices))
    else:
        acceleration_block = compute_local_accelerations(
            comm, tree, theta, G=G, epsilon=epsilon,
            morton_cost_config=morton_cost_config, remote_kernel=remote_kernel,
        )
    half_dt = 0.5 * dt
    current = (
        _attach_acceleration_metrics(block, acceleration_block)
        if partition_mode in ("weighted", "weighted_regularized") or diagnostics is not None else block
    )
    accelerations = acceleration_block.accelerations
    for step in range(1, steps + 1):
        if diagnostics is not None:
            diagnostics.begin_step(step, comm.Get_rank(), len(current.indices))
        local_error = None
        drifted = []
        try:
            for position, velocity, mass, global_id, acceleration in zip(
                current.positions, current.velocities, current.masses,
                current.indices, accelerations,
            ):
                started = MPI.Wtime() if diagnostics is not None else None
                half_velocity = tuple(velocity[axis] + half_dt * acceleration[axis]
                                      for axis in range(3))
                if diagnostics is not None:
                    diagnostics.add_time("kick_initial", MPI.Wtime() - started)
                    started = MPI.Wtime()
                next_position = tuple(position[axis] + dt * half_velocity[axis]
                                      for axis in range(3))
                if diagnostics is not None:
                    diagnostics.add_time("drift", MPI.Wtime() - started)
                if not all(math.isfinite(value) for value in (*half_velocity, *next_position)):
                    raise ValueError("El drift produjo posiciones o velocidades no finitas.")
                drifted.append(_state_record(global_id, next_position, half_velocity, mass))
        except Exception as error:
            local_error = error
        _sync_error(comm, local_error, "kick-drift", diagnostics)

        if diagnostics is not None:
            diagnostics.set("particles_before_migration", len(drifted))
            diagnostics.set("aabb_before_migration", _aabb_diagnostic(
                tuple(record[1:4] for record in drifted)
            ))
            with diagnostics.measure("morton_migration_total"):
                current = _morton_repartition(
                    comm, drifted, block.global_count, diagnostics=diagnostics,
                    partition_mode=partition_mode,
                    morton_cost_config=morton_cost_config,
                    interval_costs=acceleration_block.morton_interval_costs,
                    previous_acceleration_metrics=acceleration_block.communication_metrics,
                    min_particles_per_rank=minimum,
                    max_particles_per_rank=maximum,
                    max_aabb_volume_ratio=max_aabb_volume_ratio,
                    max_aabb_aspect_ratio=max_aabb_aspect_ratio,
                )
        else:
            current = _morton_repartition(
                comm, drifted, block.global_count,
                partition_mode=partition_mode,
                morton_cost_config=morton_cost_config,
                interval_costs=acceleration_block.morton_interval_costs,
                previous_acceleration_metrics=acceleration_block.communication_metrics,
                min_particles_per_rank=minimum,
                max_particles_per_rank=maximum,
                max_aabb_volume_ratio=max_aabb_volume_ratio,
                max_aabb_aspect_ratio=max_aabb_aspect_ratio,
            )
        if diagnostics is not None:
            diagnostics.set("aabb_after_migration", _aabb_diagnostic(current.positions))
        # El árbol y LET previos ya no describen la geometría posterior al drift.
        local_error = None
        tree = None
        try:
            if diagnostics is not None:
                with diagnostics.measure("local_octree_construction"):
                    tree = LocalOctree(current)
            else:
                tree = LocalOctree(current)
        except Exception as error:
            local_error = error
        _sync_error(comm, local_error, "reconstrucción del octree local", diagnostics)
        if diagnostics is not None:
            with diagnostics.measure("acceleration_calculation"):
                acceleration_block = compute_local_accelerations(
                    comm, tree, theta, G=G, epsilon=epsilon,
                    diagnostics=diagnostics, morton_cost_config=morton_cost_config,
                    remote_kernel=remote_kernel,
                )
        else:
            acceleration_block = compute_local_accelerations(
                comm, tree, theta, G=G, epsilon=epsilon,
                morton_cost_config=morton_cost_config, remote_kernel=remote_kernel,
            )
        if partition_mode in ("weighted", "weighted_regularized") or diagnostics is not None:
            current = _attach_acceleration_metrics(current, acceleration_block)
        local_error = None
        next_velocities = []
        kick_started = MPI.Wtime() if diagnostics is not None else None
        try:
            if acceleration_block.indices != current.indices:
                raise ValueError("Las aceleraciones no corresponden al orden local actual.")
            for velocity, acceleration in zip(current.velocities,
                                              acceleration_block.accelerations):
                next_velocity = tuple(velocity[axis] + half_dt * acceleration[axis]
                                       for axis in range(3))
                if not all(math.isfinite(value) for value in next_velocity):
                    raise ValueError("El kick produjo velocidades no finitas.")
                next_velocities.append(next_velocity)
        except Exception as error:
            local_error = error
        if diagnostics is not None:
            diagnostics.add_time("kick_final", MPI.Wtime() - kick_started)
        _sync_error(comm, local_error, "kick final", diagnostics)
        current = ParticleBlock(current.indices, current.positions,
                                tuple(next_velocities), current.masses, current.keys,
                                current.global_count, current.bounds, current.counts,
                                current.partition_metrics)
        accelerations = acceleration_block.accelerations
        if observer is not None and (step % observe_every == 0 or step == steps):
            local_error = None
            try:
                observer(step, current)
            except Exception as error:
                local_error = error
            _sync_error(comm, local_error, "observación del estado", diagnostics)
        if diagnostics is not None:
            diagnostics.end_step(len(current.indices))
    return current
