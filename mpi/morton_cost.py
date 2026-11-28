"""Estimación opcional de trabajo remoto por intervalos de clave Morton.

Solo intercambia identificadores y prioridades de muestreo, además de
contadores por intervalo. No transporta datos de partículas.
"""

from dataclasses import dataclass
import bisect
import heapq
import math


_MORTON_BITS_3D = 63
_MASK_64 = (1 << 64) - 1


@dataclass(frozen=True)
class MortonCostConfig:
    """Configuración de muestreo diagnóstico; ``interval_bits=0`` crea un bin."""

    interval_bits: int = 4
    samples_per_interval: int = 8
    max_relative_bounds_change: float = 0.25
    max_interval_distribution_drift: float = 0.5

    def __post_init__(self):
        if (isinstance(self.interval_bits, bool) or not isinstance(self.interval_bits, int)
                or not 0 <= self.interval_bits <= 12):
            raise ValueError("interval_bits debe estar entre 0 y 12.")
        if (isinstance(self.samples_per_interval, bool)
                or not isinstance(self.samples_per_interval, int)
                or self.samples_per_interval <= 0):
            raise ValueError("samples_per_interval debe ser un entero positivo.")
        for name in ("max_relative_bounds_change", "max_interval_distribution_drift"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} debe ser un número finito no negativo.")

    @property
    def interval_count(self):
        return 1 << self.interval_bits


def interval_index(morton_key, interval_bits):
    """Asigna una clave Morton de 63 bits al prefijo configurable."""
    if (isinstance(morton_key, bool) or not isinstance(morton_key, int)
            or not 0 <= morton_key < (1 << _MORTON_BITS_3D)):
        raise ValueError("morton_key debe ser un entero de 63 bits no negativo.")
    if (isinstance(interval_bits, bool) or not isinstance(interval_bits, int)
            or not 0 <= interval_bits <= 12):
        raise ValueError("interval_bits debe estar entre 0 y 12.")
    if interval_bits == 0:
        return 0
    return morton_key >> (_MORTON_BITS_3D - interval_bits)


def _priority(global_id, bin_index):
    """Mezcla estable de ID/bin para muestreo reproducible sin estado aleatorio."""
    value = (global_id + 0x9E3779B97F4A7C15 * (bin_index + 1)) & _MASK_64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK_64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK_64
    return value ^ (value >> 31)


def select_deterministic_samples(comm, global_ids, interval_ids, config):
    """Selecciona hasta K objetivos globales por intervalo mediante metadatos.

    Cada rango aporta como máximo K candidatos por bin. La unión contiene los
    K mejores candidatos globales porque cualquier candidato local fuera de los
    K mejores de su rango no puede pertenecer a los K mejores globales.
    Devuelve IDs seleccionados locales; el desempate es prioridad, ID y rango.
    """
    if not isinstance(config, MortonCostConfig):
        raise TypeError("config debe ser MortonCostConfig.")
    if len(global_ids) != len(interval_ids):
        raise ValueError("global_ids e interval_ids deben tener igual longitud.")
    rank = comm.Get_rank()
    heaps = [[] for _ in range(config.interval_count)]
    for global_id, bin_index in zip(global_ids, interval_ids):
        if isinstance(global_id, bool) or not isinstance(global_id, int) or global_id < 0:
            raise ValueError("Los IDs globales deben ser enteros no negativos.")
        if isinstance(bin_index, bool) or not isinstance(bin_index, int) or not 0 <= bin_index < config.interval_count:
            raise ValueError("Índice de intervalo fuera de rango.")
        priority = _priority(global_id, bin_index)
        # Heap de máximos implementado con claves negativas.
        candidate = (-priority, -global_id, -rank, global_id)
        heap = heaps[bin_index]
        if len(heap) < config.samples_per_interval:
            heapq.heappush(heap, candidate)
        elif candidate > heap[0]:
            heapq.heapreplace(heap, candidate)

    local_candidates = tuple(
        (bin_index, -item[0], item[3], rank)
        for bin_index, heap in enumerate(heaps)
        for item in heap
    )
    gathered = comm.allgather(local_candidates)
    selected = set()
    for bin_index in range(config.interval_count):
        candidates = sorted(
            candidate
            for rank_candidates in gathered
            for candidate in rank_candidates
            if candidate[0] == bin_index
        )
        selected.update(
            candidate[2] for candidate in candidates[:config.samples_per_interval]
            if candidate[3] == rank
        )
    return frozenset(selected)


def estimate_interval_costs(comm, local_counts, local_sample_counts,
                            local_remote_evaluations, geometry_bounds=None,
                            config=None):
    """Agrega arrays compactos y extrapola el promedio observado por objetivo.

    El retorno tiene una entrada por intervalo. Todos los rangos obtienen la
    misma estimación global; los campos ``local_*`` identifican el aporte local.
    """
    if not (len(local_counts) == len(local_sample_counts)
            == len(local_remote_evaluations)):
        raise ValueError("Los contadores locales por intervalo deben tener igual longitud.")
    packed = tuple(zip(local_counts, local_sample_counts, local_remote_evaluations))
    gathered = comm.allgather(packed)
    if any(len(item) != len(packed) for item in gathered):
        raise ValueError("Todos los rangos deben usar el mismo número de intervalos.")
    result = []
    for index in range(len(packed)):
        particle_count = sum(int(rank_values[index][0]) for rank_values in gathered)
        sample_count = sum(int(rank_values[index][1]) for rank_values in gathered)
        observed = sum(int(rank_values[index][2]) for rank_values in gathered)
        local_count, local_samples, local_observed = packed[index]
        mean_cost = observed / sample_count if sample_count else 0.0
        result.append({
            "interval": index,
            "local_particles": int(local_count),
            "local_sampled_targets": int(local_samples),
            "local_remote_evaluations_observed": int(local_observed),
            "local_estimated_remote_evaluations": mean_cost * int(local_count),
            "global_particles": particle_count,
            "global_sampled_targets": sample_count,
            "global_remote_evaluations_observed": observed,
            "global_estimated_remote_evaluations": mean_cost * particle_count,
            "geometry_bounds": geometry_bounds,
            "interval_bits": None if config is None else config.interval_bits,
            "samples_per_interval": None if config is None else config.samples_per_interval,
        })
    return tuple(result)


def validate_interval_costs(costs, global_count, config, current_bounds):
    """Devuelve tasas por intervalo o una razón de fallback por coste obsoleto."""
    if not isinstance(costs, (tuple, list)) or len(costs) != config.interval_count:
        return None, "incomplete_interval_metrics"
    try:
        if isinstance(global_count, bool) or not isinstance(global_count, int) or global_count < 0:
            return None, "invalid_global_particle_count"
        previous_counts = []
        estimates = []
        sample_counts = []
        observed_counts = []
        previous_bounds = None
        for index, item in enumerate(costs):
            if not isinstance(item, dict) or item.get("interval") != index:
                return None, "invalid_interval_order"
            if (item.get("interval_bits") != config.interval_bits
                    or item.get("samples_per_interval") != config.samples_per_interval):
                return None, "incompatible_interval_configuration"
            count = item["global_particles"]
            sample_count = item["global_sampled_targets"]
            observed = item["global_remote_evaluations_observed"]
            estimate = item["global_estimated_remote_evaluations"]
            if any(isinstance(value, bool) or not isinstance(value, int) or value < 0
                   for value in (count, sample_count, observed)):
                return None, "invalid_interval_counts"
            if isinstance(estimate, bool) or not isinstance(estimate, (int, float)) or not math.isfinite(estimate) or estimate < 0:
                return None, "invalid_interval_estimate"
            if count and sample_count < min(config.samples_per_interval, count):
                return None, "incomplete_interval_sample"
            if not count and (sample_count or observed or estimate):
                return None, "inconsistent_empty_interval"
            bounds = item["geometry_bounds"]
            if previous_bounds is None:
                previous_bounds = bounds
            elif bounds != previous_bounds:
                return None, "inconsistent_interval_geometry"
            previous_counts.append(count)
            sample_counts.append(sample_count)
            observed_counts.append(observed)
            estimates.append(float(estimate))
        if sum(previous_counts) != global_count:
            return None, "incomplete_global_interval_counts"
        if sum(estimates) <= 0:
            return None, "zero_estimated_remote_cost"
        if previous_bounds is None or current_bounds is None:
            return None, "missing_interval_geometry"
        if len(previous_bounds) != 2 or len(current_bounds) != 2:
            return None, "invalid_interval_geometry"
        old_lower, old_upper = previous_bounds
        new_lower, new_upper = current_bounds
        if any(len(side) != 3 for side in (old_lower, old_upper, new_lower, new_upper)):
            return None, "invalid_interval_geometry"
        coords = (*old_lower, *old_upper, *new_lower, *new_upper)
        if any(not math.isfinite(float(value)) for value in coords):
            return None, "invalid_interval_geometry"
        old_spans = [old_upper[axis] - old_lower[axis] for axis in range(3)]
        new_spans = [new_upper[axis] - new_lower[axis] for axis in range(3)]
        scale = max(*old_spans, *new_spans, 1e-15)
        bounds_change = max(
            abs(old_lower[axis] - new_lower[axis]) / scale
            for axis in range(3)
        )
        bounds_change = max(
            bounds_change,
            *(abs(old_upper[axis] - new_upper[axis]) / scale for axis in range(3)),
        )
        if bounds_change > config.max_relative_bounds_change:
            return None, "stale_global_bounds"
        previous_total = sum(previous_counts)
        current_bin_counts = [0] * config.interval_count
        rates = [estimate / count if count else 0.0 for estimate, count in zip(estimates, previous_counts)]
        return (tuple(rates), tuple(previous_counts)), None
    except (KeyError, TypeError, ValueError, OverflowError):
        return None, "malformed_interval_metrics"


def choose_weighted_morton_cuts(comm, local_keys, bounds, costs, global_count,
                                config, min_particles, max_particles):
    """Calcula cortes contiguos desde trabajo estimado, intercambiando metadatos.

    Retorna ``(cuts, reason, local_estimated_work, local_observed_work)``. ``cuts``
    es None cuando se recomienda conservar el balance por conteo. Solo se
    allgather conteos y acumulados por rango, no partículas ni pesos por ID.
    """
    rank, process_count = comm.Get_rank(), comm.Get_size()
    validated, reason = validate_interval_costs(costs, global_count, config, bounds)
    if validated is None:
        return None, reason, 0.0, 0.0
    rates, previous_counts = validated
    local_bins = [interval_index(key, config.interval_bits) for key in local_keys]
    local_bin_counts = [0] * config.interval_count
    local_weights = []
    for bin_index in local_bins:
        local_bin_counts[bin_index] += 1
        local_weights.append(rates[bin_index])

    gathered_costs = comm.allgather(tuple(local_bin_counts))
    current_counts = [sum(item[index] for item in gathered_costs)
                      for index in range(config.interval_count)]
    current_total = sum(current_counts)
    if current_total != global_count:
        return None, "incomplete_current_interval_counts", 0.0, 0.0
    previous_total = sum(previous_counts)
    if previous_total:
        distribution_drift = 0.5 * sum(
            abs(current_counts[index] / current_total - previous_counts[index] / previous_total)
            for index in range(config.interval_count)
        ) if current_total else 0.0
        if distribution_drift > config.max_interval_distribution_drift:
            return None, "stale_interval_distribution", 0.0, 0.0

    local_prefix = [0.0]
    for weight in local_weights:
        local_prefix.append(local_prefix[-1] + weight)
    summaries = comm.allgather((len(local_keys), local_prefix[-1]))
    if sum(item[0] for item in summaries) != global_count:
        return None, "incomplete_morton_ranges", 0.0, 0.0
    total_work = math.fsum(item[1] for item in summaries)
    if not math.isfinite(total_work) or total_work <= 0.0:
        return None, "zero_estimated_remote_cost", 0.0, 0.0
    count_prefix = sum(item[0] for item in summaries[:rank])
    work_prefix = math.fsum(item[1] for item in summaries[:rank])
    local_candidates = []
    for boundary in range(1, process_count):
        target = total_work * boundary / process_count
        local_target = target - work_prefix
        offset = bisect.bisect_left(local_prefix, local_target)
        offsets = {max(0, min(len(local_keys), offset)),
                   max(0, min(len(local_keys), offset - 1))}
        local_candidates.append(tuple(
            (boundary, count_prefix + item, work_prefix + local_prefix[item])
            for item in sorted(offsets)
        ))
    gathered_candidates = comm.allgather(tuple(local_candidates))
    cuts = []
    for boundary in range(1, process_count):
        candidates = [candidate
                      for rank_candidates in gathered_candidates
                      for local_options in rank_candidates[boundary - 1]
                      for candidate in (local_options,)]
        best = min(candidates, key=lambda item: (abs(item[2] - total_work * boundary / process_count), item[1]))
        cuts.append(best[1])
    sizes = [cuts[0], *(cuts[index] - cuts[index - 1]
                         for index in range(1, len(cuts))), global_count - cuts[-1]] if cuts else [global_count]
    limits_valid = all(min_particles <= size <= max_particles for size in sizes)
    equal_counts = tuple(global_count // process_count + (r < global_count % process_count)
                         for r in range(process_count))
    count_valid = all(min_particles <= size <= max_particles for size in equal_counts)
    if not limits_valid and count_valid:
        return None, "weighted_cuts_outside_particle_limits", math.fsum(local_weights), 0.0
    if not limits_valid:
        return None, "no_partition_satisfies_particle_limits", math.fsum(local_weights), 0.0
    previous_observed = [item["global_remote_evaluations_observed"] for item in costs]
    observed_rates = [value / count if count else 0.0
                      for value, count in zip(previous_observed, previous_counts)]
    local_observed_work = math.fsum(observed_rates[bin_index] for bin_index in local_bins)
    return tuple(cuts), None, math.fsum(local_weights), local_observed_work
