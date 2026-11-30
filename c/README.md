# C/OpenMP: datos iniciales y runner

## Condiciones iniciales BHIC 1

El exportador `python.sequential.initial_conditions` usa en el cubo unitario
`benchmarks.runner.generate_particles`: `random.Random(seed)`, tres llamadas
`random()` por partícula en orden x/y/z, velocidades cero, masas `1/N` e IDs
consecutivos. Para otros límites transforma esos mismos draws por eje. Un
generador aleatorio implementado en C no garantiza reproducir la secuencia de
Python; por eso ambos solvers deben cargar el mismo archivo BHIC.

Formato ASCII versionado, independiente del layout de structs C:

```text
BHIC 1
N 2
SEED 1729
BOUNDS 0 0 0 1 1 1
DATA
0 0.1 0.2 0.3 0 0 0 0.5
1 0.4 0.5 0.6 0 0 0 0.5
END
```

`BOUNDS` usa `xmin ymin zmin xmax ymax zmax`. Cada fila contiene
`id x y z vx vy vz mass`; los doubles se exportan con 17 cifras significativas.
El lector valida versión, dimensión, N, IDs consecutivos, valores finitos,
posiciones dentro de límites, velocidades cero, masas exactamente `1/N`,
número de filas, terminador y ausencia de contenido posterior.

Exportar un conjunto:

```bash
./.venv/bin/python -m python.sequential.initial_conditions \
  --n 1000 --seed 1729 --output /tmp/bh_initial.bhic
```

Los límites son opcionales:

```bash
./.venv/bin/python -m python.sequential.initial_conditions \
  --n 1000 --seed 1729 --bounds -1 -1 -1 1 1 1 \
  --output /tmp/bh_initial_box.bhic
```

## Runner C/OpenMP

Compilar:

```bash
make -C c ../build/bh_benchmark
```

Ejecutar las dos variantes sobre copias del mismo estado:

```bash
OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE ./build/bh_benchmark \
  --input /tmp/bh_initial.bhic --n 1000 --csv /tmp/bh_measurements.csv \
  --dt 0.01 --steps 2 --theta 0.5 --epsilon 0.01 --G 1 \
  --threads 4 --schedule guided --repetitions 3 --variant both
```

`--variant` acepta `both`, `sequential` u `openmp`; `--schedule` acepta
`static`, `dynamic` o `guided`. El baseline secuencial utiliza el constructor
del octree que no crea tareas y reporta un hilo efectivo. La ruta OpenMP usa el
número de hilos solicitado; el runner desactiva el ajuste dinámico de OpenMP.

El CSV registra N, semilla, ruta y límites de entrada, parámetros físicos,
variante, hilos, schedule, repetición, fases, energía, estado, compilador y
flags. Morton total incluye límites, claves y ordenamiento porque la API no
expone subfases. Morton, construcción de octree y aceleraciones se miden como
fases separadas sobre el estado inicial. `integration_seconds` mide
directamente la llamada completa, incluyendo reconstrucciones y asignaciones;
no se obtiene sumando las fases. Energía inicial/final se calcula fuera de ese
intervalo y `energy_seconds` suma ambos cálculos.

El archivo CSV se crea en modo escritura y reemplaza el destino si ya existe;
use una ruta nueva para preservar mediciones anteriores. La energía potencial
usa el cálculo directo de la API actual, por lo que su coste puede ser alto
para N grande, aunque queda fuera del tiempo principal de integración. Esta
etapa solo valida funcionalidad con casos pequeños; no contiene campañas de
rendimiento.
