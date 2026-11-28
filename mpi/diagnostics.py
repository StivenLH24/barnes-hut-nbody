"""Recolector liviano de tiempos y contadores para diagnóstico MPI.

No participa en la simulación salvo que se pase explícitamente a las APIs MPI.
Los tiempos se toman con ``MPI.Wtime`` y se acumulan por fase y por rango.
"""

from collections import defaultdict
from contextlib import contextmanager

from mpi4py import MPI


class MPIDiagnostics:
    """Acumula tiempos locales y contadores de una ejecución diagnóstica."""

    def __init__(self, morton_cost_config=None):
        if morton_cost_config is not None:
            from mpi.morton_cost import MortonCostConfig
            if not isinstance(morton_cost_config, MortonCostConfig):
                raise TypeError("morton_cost_config debe ser MortonCostConfig o None.")
        self.phase_seconds = defaultdict(float)
        self.metrics = defaultdict(int)
        self.step_records = []
        # None mantiene la instrumentación Morton completamente desactivada.
        self.morton_cost_config = morton_cost_config
        self._active_step = None
        self._step_phase_baseline = None
        self._step_metrics = None

    @contextmanager
    def measure(self, phase):
        started = MPI.Wtime()
        try:
            yield
        finally:
            self.phase_seconds[phase] += MPI.Wtime() - started

    def add(self, name, value):
        self.metrics[name] += value
        if self._step_metrics is not None:
            self._step_metrics[name] += value

    def set(self, name, value):
        self.metrics[name] = value
        if self._step_metrics is not None:
            self._step_metrics[name] = value

    def add_records(self, name, records):
        """Acumula registros estructurados para exportación diagnóstica."""
        additions = tuple(records)
        self.metrics[name] = (*self.metrics.get(name, ()), *additions)
        if self._step_metrics is not None:
            current = self._step_metrics.get(name, ())
            self._step_metrics[name] = (*current, *additions)

    def add_time(self, phase, seconds):
        """Suma un intervalo medido por el llamador a la fase indicada."""
        self.phase_seconds[phase] += seconds

    def begin_step(self, step, rank, particles_before):
        if self._active_step is not None:
            raise RuntimeError("Ya existe un paso diagnóstico activo.")
        self._active_step = {
            "step": step,
            "rank": rank,
            "particles_before": particles_before,
            "started": MPI.Wtime(),
        }
        self._step_phase_baseline = dict(self.phase_seconds)
        self._step_metrics = defaultdict(int)

    def end_step(self, particles_after):
        if self._active_step is None:
            raise RuntimeError("No existe un paso diagnóstico activo.")
        phase_names = set(self._step_phase_baseline) | set(self.phase_seconds)
        phase_seconds = {
            phase: self.phase_seconds.get(phase, 0.0)
            - self._step_phase_baseline.get(phase, 0.0)
            for phase in phase_names
        }
        self.step_records.append({
            **{key: value for key, value in self._active_step.items()
               if key != "started"},
            "particles_after": particles_after,
            "step_total_seconds": MPI.Wtime() - self._active_step["started"],
            "phase_seconds": phase_seconds,
            "metrics": dict(self._step_metrics),
        })
        self._active_step = None
        self._step_phase_baseline = None
        self._step_metrics = None

    def snapshot(self):
        return {
            "phase_seconds": dict(self.phase_seconds),
            "metrics": dict(self.metrics),
            "step_records": tuple(self.step_records),
        }
