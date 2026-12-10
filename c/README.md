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

Ejecutar ambas variantes con el archivo de siete columnas del proyecto:

```bash
./build/bh_benchmark \
  --input data/demo/initial_conditions.txt --csv /tmp/bh-external.csv \
  --dt 0.01 --steps 2 --theta 0 --epsilon 0.1 \
  --threads 2 --schedule guided --repetitions 2 --variant both
```

El prefijo `BHIC` al comienzo del archivo selecciona el lector BHIC 1, que
valida la versión y el resto del contenido. Las demás entradas se pasan al
lector de siete columnas. La extensión del archivo es indiferente y un
error de BHIC 1 se informa directamente. Se infiere N de la entrada en ambos
formatos. Si se indica `--n`, debe coincidir con el N cargado.

El comando histórico con BHIC 1 sigue siendo válido. Para una comprobación
pequeña desde la raíz del repositorio:

```bash
python3 -B -m python.sequential.initial_conditions \
  --n 2 --seed 1729 --output /tmp/bh_initial_small.bhic
./build/bh_benchmark \
  --input /tmp/bh_initial_small.bhic --n 2 --csv /tmp/bh_measurements_small.csv \
  --dt 0.01 --steps 2 --theta 0.5 --epsilon 0.01 --G 1 \
  --threads 2 --schedule guided --repetitions 1 --variant both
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

Las columnas nuevas `input_source` e `input_path` se añaden al final. Para
siete columnas, el origen es `file`, la semilla queda vacía y los límites
registrados se calculan a partir de las posiciones cargadas. Para BHIC 1,
el origen es `bhic1` y se conservan la semilla y los límites del encabezado.
`input_path` registra la misma ruta que la columna histórica `input_file`.
La entrada de siete columnas exige un CSV nuevo. BHIC 1 conserva la apertura
histórica en modo escritura, por lo que conviene usar una ruta nueva.

El archivo se carga antes de medir y cada variante y repetición copia el
estado original antes de cronometrar Leapfrog. El ejecutable mide aceleraciones
como subfase y ejecuta Leapfrog. El CSV permite comparar energías, pero no
exporta el estado final por partícula. Las pruebas del runner usan dos
partículas, uno o dos hilos y dos pasos con `theta=0` para comparar las energías
con una integración de fuerza directa. La energía potencial usa el cálculo
directo y su coste queda fuera del tiempo principal de integración.

`--skip-energy` omite los cálculos directos de energía inicial y final.
Los campos de energía, deriva relativa y `energy_seconds` conservan sus
columnas y se escriben como `nan` para indicar un valor no disponible.
Las demás fases y el cronómetro de integración conservan su alcance.
Con `--skip-energy` y sin diagnóstico por hilo, el benchmark comprueba el
tamaño del equipo OpenMP mediante una región separada después de medir la
integración y lo registra en `threads_used`. El ajuste dinámico de hilos
está desactivado. Sin `--skip-energy`, se calculan ambas energías como antes.

### Diagnóstico de fuerzas por hilo

`--thread-output FILE` añade un CSV por hilo para las variantes `openmp`
y `both`. Las dos salidas deben ser rutas nuevas al activar el diagnóstico.
Para comparar las tres políticas sobre el mismo estado adversarial:

```bash
make -C c ../build/bh_benchmark
out="$(mktemp -d)"
python3 -B -m python.sequential.distributions --distribution asymmetric \
  --n 9 --seed 1729 --output "$out/asymmetric.txt"
for schedule in static dynamic guided; do
  ./build/bh_benchmark --input "$out/asymmetric.txt" --variant openmp \
    --threads 4 --schedule "$schedule" --theta 0.5 --epsilon 0.01 --G 1 \
    --dt 0.00125 --steps 2 --repetitions 1 --csv "$out/$schedule.csv" \
    --thread-output "$out/$schedule-threads.csv"
done
```

Cada fila registra N, repetición, fase, evaluación, ID de hilo, tamaños
solicitado y efectivo del equipo, objetivos, segundos de trabajo, política,
parámetros físicos y procedencia. OpenMP informa el equipo efectivo mediante
`omp_get_num_threads()` dentro de la región. Los hilos sin iteraciones
aparecen con cero objetivos. `benchmark_initial,0` mide la evaluación
independiente del benchmark. `integration,0` mide las aceleraciones
que inicializan Leapfrog y `integration,1..${"steps"}` identifica las siguientes
evaluaciones. Con cero pasos solo se registra `benchmark_initial,0`.
El CSV global instrumentado usa el tamaño efectivo de `benchmark_initial`
en `threads_used` y conserva su esquema.

`work_seconds` mide desde que el hilo está listo para entrar al bucle de
fuerzas hasta que termina sus iteraciones. Incluye planificación y cálculo,
por lo que puede ser positivo incluso con cero objetivos. La unión implícita
de la región conserva la sincronización. La espera en esa unión queda fuera
de `work_seconds` y carece de una medición independiente, ya que medirla
directamente dentro de la región exigiría una barrera adicional. Los tiempos
por hilo se solapan y su suma no representa el tiempo global.

El coste adicional es de dos lecturas de reloj por hilo y evaluación, un
contador privado por objetivo y un registro por hilo. Los buffers se
asignan antes de cronometrar y el CSV se escribe después. El tiempo global
de la corrida instrumentada incluye el coste del diagnóstico dentro de la
región. Para una medición base, omite `--thread-output`.
