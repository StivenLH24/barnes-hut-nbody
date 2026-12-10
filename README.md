# Barnes-Hut N-Body

Simulación gravitacional N-body tridimensional con Barnes–Hut, suavizado Plummer e integración Leapfrog KDK. El repositorio incluye una referencia secuencial y cuatro implementaciones paralelas con Python multiprocessing, MPI, C/OpenMP y CUDA.

## Arquitectura

- `python/sequential/`: fuerza directa de referencia, octree, aceleraciones Barnes–Hut e integrador Leapfrog.
- `python/multiprocessing/`: aceleraciones Barnes–Hut por procesos, con buffers en memoria compartida y pool persistente durante la integración.
- `mpi/`: distribución y migración espacial Morton, octrees locales, Local Essential Trees (LET), intercambio `Alltoallv`, RemoteOctree y Leapfrog MPI.
- `benchmarks/`: runners secuenciales, multiprocessing y MPI, además de herramientas de diagnóstico.
- `tests/`: pruebas unitarias, validación numérica y pruebas MPI pequeñas.
- `c/`: implementación nativa con construcción paralela del octree y recorrido OpenMP.
- `cuda/Barnes_Hut_CUDA_FINAL/`: implementación híbrida FP64 con Morton y recorrido CUDA, construcción del octree en CPU y Leapfrog KDK.

## Estado de las implementaciones

| Variante | Estado actual |
|---|---|
| Secuencial | Implementada y usada como referencia para pruebas de fuerza y trayectoria. |
| Python multiprocessing | Implementada con memoria compartida; probada contra la referencia en casos pequeños. |
| MPI | Partición Morton por conteo (`count`) predeterminada, octrees locales, LET, `Alltoallv`, aceleraciones y Leapfrog KDK disponibles. Las pruebas cubren 1, 2, 4 y 8 rangos en conjuntos pequeños. |
| MPI ponderado | `weighted` y `weighted_regularized` son modos experimentales; no se ha demostrado una mejora consistente. `count` permanece como modo predeterminado. |
| C/OpenMP | Implementada y medida con planificación `static` en la campaña definitiva. |
| CUDA | `simulation_production_v1`, FP64, Morton y bloque de 32 hilos, medido en NVIDIA L4 con CUDA 13.0. |

La campaña definitiva MPI usa `count`, `tree` y `precomputed`. Las campañas históricas y los diagnósticos se identifican por separado en [la guía de benchmarks](docs/benchmarks.md).

## Requisitos e instalación

El entorno usado para validar MPI fue Python 3.13.18, `mpi4py` 4.1.2 y Open MPI 5.0.11 en macOS Apple Silicon. Otras versiones y plataformas no se han validado aquí. La parte secuencial y multiprocessing usa la biblioteca estándar de Python; MPI requiere una implementación MPI local y `mpi4py`. No hay aún un archivo `requirements.txt`, `pyproject.toml` ni lockfile.

En macOS con Homebrew, una instalación local típica es:

```bash
brew install open-mpi
python3 -m venv .venv
source .venv/bin/activate
python -m pip install mpi4py
mpirun --version
```

En otras plataformas, instala primero una implementación MPI compatible, comprueba que `mpirun` esté en `PATH` y luego instala `mpi4py` en el entorno Python. La instalación no forma parte de las pruebas documentadas aquí.

## Ejecución rápida de los backends

Desde la raíz, con Python y Open MPI configurados para MPI, y GCC con
OpenMP para compilar el ejecutable nativo:

```bash
make -C c ../build/bh_benchmark
out="$(mktemp -d)"
common=(--input data/demo/initial_conditions.txt --g 1 --theta 0.5
        --epsilon 0.01 --dt 0.00125 --steps 1 --workers 2)
for backend in multiprocessing mpi openmp; do
  python3 -B -m benchmarks.run_cpu --backend "$backend" "${common[@]}" \
    --output "$out/$backend.csv"
done
```

CUDA se compila y ejecuta en Colab con una GPU compatible. Desde la raíz
del repositorio en Colab:

```bash
cd cuda/Barnes_Hut_CUDA_FINAL
mkdir -p bin
nvcc -O3 -std=c++17 -arch=sm_89 -lineinfo src/simulation_production_v1.cu -o bin/simulation_production_v1
out="$(mktemp -d)"
./bin/simulation_production_v1 data/particles_256.txt "$out/demo_final.txt" 1 0.0025 0.5 0.01 1 32
```

Consulta los [resultados CPU](docs/final_cpu_results.md), los
[resultados CUDA](docs/final_cuda_results.md) y la
[validación física CPU](docs/validacion.md) para identificar los protocolos
y el alcance de las mediciones.

## Uso de las APIs

Los módulos de simulación exponen APIs Python, no un CLI general que escriba una trayectoria. Por ejemplo, para calcular aceleraciones secuenciales:

```python
from benchmarks.runner import generate_particles
from python.sequential.octree import Octree
from python.sequential.barnes_hut import compute_accelerations

positions, velocities, masses = generate_particles(96, seed=1729)
tree = Octree(positions, masses)
accelerations = compute_accelerations(tree, theta=0.5, G=1.0, epsilon=0.01)
```

Para integrar esas partículas secuencialmente, se usa `python.sequential.leapfrog.integrate`; `method` puede ser `"barnes_hut"` o `"direct"`:

```python
from python.sequential.leapfrog import integrate

final_positions, final_velocities = integrate(
    positions, velocities, masses, dt=0.01, steps=1,
    method="barnes_hut", theta=0.5, G=1.0, epsilon=0.01,
)
```

La API multiprocessing está en `python.multiprocessing.barnes_hut.compute_accelerations` y `python.multiprocessing.leapfrog.integrate`. Ambas reciben explícitamente la cantidad de procesos y el tamaño de bloque. El runner de benchmarks es una forma comprobable de ejecutar ambas variantes:

```bash
python -m benchmarks.runner --quick --workload both \
  --processes 1 2 --theta 0.5 --epsilon 0.01 --G 1 \
  --dt 0.01 --steps 1 --repetitions 1 --block-size 128 \
  --output /tmp/barnes_hut_smoke.csv
```

El modo `--quick` usa N=96 y no es un benchmark representativo. `benchmarks.runner` abre su ruta CSV en modo escritura y puede reemplazar un archivo existente: usa siempre una ruta nueva.

## Ejecución MPI

La integración distribuida se llama desde `mpi.leapfrog.integrate(comm, ...)`; las posiciones, velocidades y masas globales se entregan solo en el rango raíz. Para medir aceleraciones o integración se puede usar el runner MPI:

```bash
mpirun -n 4 ./.venv/bin/python -m benchmarks.mpi_runner \
  --workload integration --sizes 20000 --repetitions 3 --warmups 1 \
  --seed 1729 --theta 0.5 --epsilon 0.01 --G 1 \
  --dt 0.01 --steps 100 \
  --raw-output benchmarks/results/mpi_integration_p4_raw.csv \
  --summary-output benchmarks/results/mpi_integration_p4_summary.csv
```

Ese ejemplo mide una carga prolongada. El runner mide aceleraciones con `--workload accelerations` o ambas cargas con `--workload both`. No ofrece actualmente un argumento `--partition-mode`; la API `integrate()` usa `count` por defecto. La herramienta de fases `benchmarks.mpi_leapfrog_diagnostic` sí expone `--partition-mode count|weighted|weighted_regularized` y genera CSV crudo por rango/paso y resumen por fase.

Los runners MPI rechazan rutas de salida que ya existan. Separa aceleraciones e integración si vas a usar `--sequential-csv`: el baseline secuencial disponible cubre aceleraciones, no integración con todos los parámetros actuales.

## Pruebas

Desde la raíz del repositorio:

```bash
./.venv/bin/python -B -m unittest discover -s tests -p 'test_*.py' -v
```

Pruebas MPI representativas con varios rangos:

```bash
for n in 1 2 4 8; do
  mpirun -n "$n" ./.venv/bin/python -B -m unittest \
    tests.test_morton_cost tests.test_mpi_accelerations \
    tests.test_mpi_benchmarks tests.test_mpi_diagnostics \
    tests.test_mpi_leapfrog tests.test_mpi_leapfrog_diagnostics \
    tests.test_mpi_let tests.test_mpi_let_exchange \
    tests.test_mpi_octree tests.test_mpi_partition \
    tests.test_mpi_remote_octree -q || exit $?
done
```

`-B` evita escribir bytecode. Las pruebas de multiprocessing necesitan permiso del sistema para crear memoria compartida POSIX; si el entorno bloquea esa operación, el fallo indica una restricción del entorno y debe repetirse donde la memoria compartida esté permitida. Los tests MPI son pequeños y no sustituyen la campaña de rendimiento.

## Benchmarks y resultados

La interfaz secuencial/multiprocessing es `python -m benchmarks.runner`; MPI usa `python -m benchmarks.mpi_runner` o `python -m benchmarks.mpi_leapfrog_diagnostic`. Las opciones y la clasificación de datos están en [docs/benchmarks.md](docs/benchmarks.md). Usa rutas de salida nuevas; no mezcles tiempos instrumentados con medidas end-to-end ni aceleraciones con integración completa.

Valores físicos usados en ejemplos (`G=1`, `epsilon=0.01`, `theta=0.5`, `dt=0.01`) son configuraciones reproducibles, no parámetros declarados óptimos. El generador común produce posiciones uniformes reproducibles, velocidades iniciales cero y masa `1/N`.
