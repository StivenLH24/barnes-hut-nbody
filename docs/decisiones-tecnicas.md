# Decisiones técnicas y estado

Este documento describe decisiones que ya se reflejan en el código y separa las tareas aún pendientes. Los parámetros numéricos enumerados son configuraciones utilizadas en pruebas/campañas, no valores óptimos demostrados.

## Decisiones vigentes

| Tema | Decisión actual | Alcance / estado |
|---|---|---|
| Referencia física | Fuerza directa secuencial y Barnes–Hut secuencial | La fuerza directa sirve como referencia para conjuntos pequeños. |
| Integración | Leapfrog KDK | Disponible en secuencial, multiprocessing y MPI. |
| Modelo de fuerza | Gravedad 3D con softening Plummer | `G=1.0` y `epsilon=0.01` son defaults/configuraciones de proyecto; ambos se pueden pasar explícitamente. |
| Criterio Barnes–Hut | `s / d < theta` | `theta=0.5` se usa en muchos experimentos, sin declararse óptimo. |
| Python | Entorno virtual | Entorno validado: Python 3.13.18. No hay todavía manifiesto de dependencias o lockfile. |
| MPI | Python con mpi4py y Open MPI | Entorno validado: mpi4py 4.1.2, Open MPI 5.0.11, macOS Apple Silicon. Otros sistemas no se han verificado en este repositorio. |
| Distribución MPI predeterminada | Morton contiguo con modo `count` | Conserva IDs globales y reparte cantidades; es el modo predeterminado del Leapfrog MPI. |
| LET | LET por receptor y registros tipados de tamaño fijo | El intercambio usa `Alltoall` para conteos y `Alltoallv` de bytes; los registros ocupan 88 bytes y no serializan nodos del octree. |
| Aceleración remota | RemoteOctree sobre registros LET recibidos | La estructura es local a cada receptor y reutiliza su plan de interacciones. No reúne árboles globales. |
| Instrumentación | Diagnósticos optativos MPI | Los CSV instrumentados separan fases y deben analizarse aparte de timings end-to-end. |

## Organización funcional de MPI

Estos grupos expresan dependencias de código/pruebas; los módulos permanecen en `mpi/` para conservar imports existentes.

| Grupo | Módulos | Pruebas asociadas |
|---|---|---|
| Partición inicial y migración Morton, Leapfrog KDK | `mpi/partition.py`, `mpi/leapfrog.py` | `test_mpi_partition.py`, `test_mpi_leapfrog.py` |
| Octree local | `mpi/octree.py` | `test_mpi_octree.py` |
| LET y protocolo de comunicación | `mpi/let.py`, `mpi/let_exchange.py` | `test_mpi_let.py`, `test_mpi_let_exchange.py` |
| Fuentes remotas y aceleraciones | `mpi/remote_octree.py`, `mpi/accelerations.py` | `test_mpi_remote_octree.py`, `test_mpi_accelerations.py` |
| Diagnósticos y estimación Morton | `mpi/diagnostics.py`, `mpi/morton_cost.py` y hooks de `leapfrog.py`/`accelerations.py` | `test_mpi_diagnostics.py`, `test_mpi_leapfrog_diagnostics.py`, `test_morton_cost.py` |
| Benchmarks MPI | `benchmarks/mpi_runner.py`, `benchmarks/mpi_leapfrog_diagnostic.py`, `benchmarks/mpi_diagnostic.py` | `test_mpi_benchmarks.py` y pruebas de diagnóstico |

Al preparar commits, mantener juntos cada módulo nuevo y sus pruebas; los módulos de diagnósticos/estimación están conectados a los hooks de aceleraciones y migración.

## Estrategias de particionamiento

- `count` es la base predeterminada y de referencia.
- `weighted` usa estimaciones por intervalos Morton. Los resultados existentes muestran que puede aumentar LET y trabajo remoto; no hay evidencia de mejora consistente.
- `weighted_regularized` compara candidatos con límites geométricos y siempre puede seleccionar count. En los pilotos revisados, count fue el único candidato válido.

Los dos modos ponderados son experimentales. No cambian la física ni el criterio de apertura, pero su predictor de coste no representa todavía de forma fiable el LET y el trabajo remoto de una partición candidata. No se recomiendan como configuración de campaña principal sin evidencia adicional.

## Estado pendiente

- C con pthreads/OpenMP: no hay implementación funcional.
- CUDA: no hay implementación funcional en este repositorio; su desarrollo está fuera del código actual.
- Campaña MPI de rendimiento N=20.000–200.000 para P=1,2,4,8: pendiente de completar y analizar con un único protocolo reproducible.
- Probar cargas espaciales no uniformes, especialmente cúmulos densos, con cobertura de correctitud y medición de rendimiento.
- Documentar versiones/dependencias en un manifiesto reproducible, aún inexistente.
