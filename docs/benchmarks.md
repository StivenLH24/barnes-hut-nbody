# Benchmarks Barnes-Hut

## Herramientas y alcance

| Módulo | Alcance medido | Salida |
|---|---|---|
| `benchmarks.runner` | Aceleraciones secuenciales/multiprocessing o integración completa; los alcances internos difieren según la implementación (detallado abajo). | Un CSV indicado por `--output`; se abre en modo escritura, por lo que la ruta debe ser nueva. |
| `benchmarks.mpi_runner` | Flujo completo de aceleraciones MPI o llamada completa de integración MPI. El tiempo interno excluye iniciar y terminar `mpirun`; incluye distribución y comunicaciones de la carga. | CSV crudo por rango y CSV resumen; las rutas deben ser nuevas y no existentes. |
| `benchmarks.mpi_diagnostic` | Fases del cálculo MPI de aceleraciones, incluida distribución, LET y recorrido remoto. Instrumentado; no comparar directamente con el runner end-to-end. | CSV crudo y resumen; rechaza sobrescribir archivos. |
| `benchmarks.mpi_leapfrog_diagnostic` | Fases de cada paso Leapfrog MPI, migración Morton y aceleraciones. Admite `count`, `weighted` y `weighted_regularized`; no es el benchmark end-to-end sin instrumentación. | CSV crudo por rango/paso y resumen; rechaza sobrescribir archivos. |

## Interfaz común CPU

`benchmarks.run_cpu` ejecuta Leapfrog desde un archivo de siete columnas
mediante el ejecutor especializado de cada backend. Consulta los argumentos
con `python3 -B -m benchmarks.run_cpu --help`. Los parámetros físicos
`--theta`, `--epsilon`, `--g`, `--dt` y `--steps` son explícitos.
`--workers` y `--repetitions` tienen valor predeterminado 1.

Desde la raíz, con un intérprete que disponga de `mpi4py` para el ejemplo MPI:

```bash
make -C c ../build/bh_benchmark
cpu_args=(--input data/demo/initial_conditions.txt --theta 0 --epsilon 0.1
          --g 1 --dt 0.01 --steps 2 --repetitions 1)
python3 -B -m benchmarks.run_cpu "${cpu_args[@]}" --backend sequential --output /tmp/bh-sequential.csv
python3 -B -m benchmarks.run_cpu "${cpu_args[@]}" --backend multiprocessing --workers 2 --output /tmp/bh-mp.csv
python3 -B -m benchmarks.run_cpu "${cpu_args[@]}" --backend mpi --workers 2 --output /tmp/bh-mpi.csv
python3 -B -m benchmarks.run_cpu "${cpu_args[@]}" --backend openmp --workers 2 --output /tmp/bh-openmp.csv
python3 -B -m benchmarks.run_cpu "${cpu_args[@]}" --backend mpi --workers 2 --output "/tmp/bh preview.csv" --dry-run
```

La salida debe ser nueva. MPI usa `--output` para el resumen y crea un
segundo CSV junto a él, con sufijo `.raw.csv` (por ejemplo, `bh-mpi.raw.csv`).
El orquestador solicita cero warmups a MPI para hacer una ejecución por
repetición. Secuencial exige un trabajador y usa `--sequential-only` en
`benchmarks.runner`. Multiprocessing incluye la referencia secuencial en
una fila independiente. OpenMP ejecuta solo la variante OpenMP y requiere
que el directorio de salida exista.

`MPIEXEC` y `MPI_PYTHON` permiten elegir el lanzador y el intérprete de
MPI. Sus valores predeterminados son `mpirun` y el intérprete que ejecuta
el orquestador. Ejecuta el comando directamente para que pueda iniciar
su único lanzamiento MPI. `BH_BENCHMARK` permite seleccionar otro binario
C/OpenMP, cuyo valor predeterminado es `build/bh_benchmark`.
`--dry-run` muestra los argumentos con las rutas entrecomilladas cuando
corresponde y permite inspeccionar un comando antes de tener el binario.

Los ejecutores determinan N y conservan sus esquemas CSV y sus intervalos
de medición. El orquestador delega el cálculo de métricas y no mide el
tiempo del subprocess. Las modalidades de aceleraciones, generación
interna, BHIC 1 y los ajustes propios de cada implementación siguen
disponibles en los ejecutores especializados.

## Ejecución

Desde la raíz del repositorio:

```bash
python3 -m benchmarks.runner --quick --workload accelerations --theta <theta> --epsilon <epsilon> --output benchmarks/quick.csv
```

El modo rápido usa 96 partículas y una repetición para comprobar el flujo y generar un CSV. No es una medición de rendimiento representativa ni reemplaza los tamaños del proyecto.

La batería completa (aceleraciones e integración Leapfrog) puede ejecutarse así:

```bash
python3 -m benchmarks.runner --workload both --sizes 20000 50000 100000 200000 --processes 1 2 4 8 --repetitions 5 --block-size 128 --seed 1729 --theta <theta> --epsilon <epsilon> --G 1 --dt <dt> --steps <steps> --output benchmarks/results.csv
```

`theta`, `epsilon` y, para integración, `dt` y `steps` deben elegirse explícitamente según la configuración experimental. `G=1` sigue el enunciado y se puede sobrescribir. Los parámetros no se presentan como valores óptimos. `block-size` solo configura el particionado, no la física.

También se puede medir una sola carga con `--workload accelerations` o `--workload integration`. Para generación interna, los tamaños de una batería normal deben estar entre 20 000 y 200 000.

Con `--input`, el mismo comando ejecuta la referencia secuencial y las configuraciones multiprocessing sobre un archivo de siete columnas. El número de partículas se infiere del archivo. Si se indica `--sizes`, debe contener un único N igual al del archivo. `--quick` y `--seed` se reservan para generación interna. Usa una ruta de salida nueva para la entrada externa.

```bash
python3 -B -m benchmarks.runner --input data/demo/initial_conditions.txt --workload both --processes 2 --repetitions 2 --theta 0 --epsilon 0.1 --dt 0.01 --steps 2 --output /tmp/bh-external.csv
```

La lectura queda fuera del intervalo medido. Cada repetición recibe el estado inicial original y los integradores gestionan sus propias copias. El ejemplo usa dos partículas, dos procesos y dos pasos. Las comprobaciones focalizadas del runner se ejecutan con `python3 -B -m unittest discover -s tests -p 'test_benchmarks.py' -v`.

## Distribuciones iniciales reproducibles

`python.sequential.distributions` genera archivos ASCII
`x y z vx vy vz mass`, separados por espacios, con 17 cifras significativas
y masa individual `1/N`. Requiere una ruta nueva y muestra N, distribución,
semilla, masa total y SHA-256 de los bytes escritos. Conserva el archivo y
su checksum para repetir el mismo estado en los cuatro backends CPU.

| Distribución | N mínimo | Posiciones y velocidades |
|---|---:|---|
| `uniform` | 1 | Generador histórico en `[0,1)^3`, en su orden original, con velocidades nulas. |
| `colliding_clusters` | 2 | Centros A `(0.25, 0.5, 0.5)` y B `(0.75, 0.5, 0.5)`, radio 0.1 en ambos. Las velocidades son `(+0.5, 0, 0)` y `(-0.5, 0, 0)`. |
| `concentrated` | 1 | Una esfera centrada en `(0.25, 0.25, 0.25)`, radio 0.1 y velocidades nulas. |
| `asymmetric` | 2 | Centros A y B de `colliding_clusters`, radios 0.05 y 0.15, y velocidades nulas. |

Las esferas se muestrean uniformemente en volumen. Un `random.Random(seed)`
local propone puntos en el cubo `[-1,1]^3` y rechaza los que quedan fuera
de la bola unitaria. Los puntos aceptados se escalan al radio y se trasladan
al centro, sin recorte de coordenadas. En las distribuciones de dos cúmulos
se mezclan las parejas de posición y velocidad con ese mismo generador.

En `colliding_clusters` se asigna `ceil(N/2)` a A y el resto a B. Si N es
impar, la partícula adicional en A deja un momento lineal de
`(+rapidez/N, 0, 0)` con masa total unitaria. Para N par el momento neto
es cero. En `asymmetric` se asigna a A
`min(N-1, floor(0.85*N + 0.5))`. El redondeo es al entero más cercano con
empates hacia arriba, y el límite garantiza al menos una partícula en B.

`--radius` está disponible para `colliding_clusters` y `concentrated`, con
radio finito en `(0, 0.25]`. El límite mantiene las esferas dentro del cubo
unitario y evita el solapamiento de los cúmulos de igual radio. Los radios
asimétricos son fijos. `--approach-speed` permite configurar una rapidez
finita y positiva en `colliding_clusters`. Los parámetros describen solo
el estado inicial. Una ejecución de dos pasos sirve para verificar la carga
y la integración, y deja la dinámica de colisión a futuras simulaciones.

Ejemplo pequeño desde la raíz del repositorio, con un intérprete compatible
con MPI para el backend correspondiente:

```bash
make -C c ../build/bh_benchmark
out="$(mktemp -d)"
for distribution in uniform colliding_clusters concentrated asymmetric; do
  python3 -B -m python.sequential.distributions --distribution "$distribution" \
    --n 9 --seed 1729 --output "$out/$distribution.txt"
done

for backend in sequential multiprocessing mpi openmp; do
  workers=2
  if [[ "$backend" == sequential ]]; then workers=1; fi
  python3 -B -m benchmarks.run_cpu --backend "$backend" --workers "$workers" \
    --input "$out/colliding_clusters.txt" --theta 0.5 --epsilon 0.01 --g 1 \
    --dt 0.001 --steps 2 --repetitions 1 --output "$out/$backend.csv"
done
```

## Diagnóstico por trabajador de multiprocessing

`benchmarks.runner --worker-output RUTA` genera un CSV adicional para
`accelerations`, `integration` o `both`. Funciona con `--input`,
`--processes` y `--block-size`. Las dos salidas requieren rutas nuevas.
El diagnóstico se activa solo con ese argumento y requiere multiprocessing.

```bash
out="$(mktemp -d)"
python3 -B -m python.sequential.distributions --distribution asymmetric \
  --n 9 --seed 1729 --output "$out/asymmetric.txt"
python3 -B -m benchmarks.runner --input "$out/asymmetric.txt" \
  --workload accelerations --processes 4 --block-size 5 --repetitions 1 \
  --theta 0.5 --epsilon 0.01 --G 1 --output "$out/forces.csv" \
  --worker-output "$out/forces-workers.csv"
python3 -B -m benchmarks.runner --input "$out/asymmetric.txt" \
  --workload integration --processes 2 --block-size 3 --repetitions 1 \
  --theta 0.5 --epsilon 0.01 --G 1 --dt 0.00125 --steps 2 \
  --output "$out/integration.csv" --worker-output "$out/integration-workers.csv"
```

Cada fila corresponde a un PID, una repetición y una evaluación. El CSV
incluye N, procesos solicitados y efectivos, tamaño de bloque, `theta`,
`epsilon`, `G`, `dt`, pasos y procedencia. Para archivos externos,
`input_source=file`, `input_path` registra la ruta y `seed` queda vacío.
Para generación interna, `input_source=generated` y se conserva la semilla.

- `blocks` cuenta bloques terminados y `targets` cuenta sus partículas
  objetivo. Cada evaluación exitosa procesa N objetivos.
- `tree_rebuilds` vale uno por trabajador activo en cada evaluación.
  `tree_seconds` mide la construcción y validación de su árbol privado.
- `force_seconds` mide `_accelerations_for_block`, incluido el recorrido,
  la suma de contribuciones y la validación de las aceleraciones.
- `work_seconds` mide cada bloque completo, de inicio a fin en el worker.
  Incluye las dos fases anteriores, la preparación local y la escritura
  de resultados. No se suma a las subfases. Excluye espera de cola y la
  transferencia del resultado del worker al padre.

Los PID se obtienen del listado de procesos de `multiprocessing.Pool`
en CPython antes y después de cada evaluación, y se incorporan los PID
que devolvieron bloques. `processes_effective` cuenta esos PID distintos.
Un trabajador sin bloques aparece con ceros. Si el pool sustituye un PID
durante una evaluación, el conteo describe los procesos observados durante
ella y no la concurrencia instantánea.

Fuerzas usa la evaluación 0. Leapfrog usa 0 para las aceleraciones
iniciales y una evaluación por paso completado, en el mismo pool durante
toda la repetición. Se añaden cronómetros por bloque, metadatos a los
retornos existentes y agregación en el padre. Los CSV se escriben después
de medir. El CSV agregado de una ejecución instrumentada incluye su
sobrecoste. Para medir rendimiento base, ejecutar sin `--worker-output`.

## Piloto global CPU con distribuciones adversariales

Desde la raíz, selecciona un Python con `mpi4py` compatible con el lanzador:

```bash
export MPI_PYTHON=python3
export MPIEXEC=mpirun
bash benchmarks/run_adversarial_performance.sh --smoke
bash benchmarks/run_adversarial_performance.sh
```

`--smoke` usa N=16 y una repetición para verificar interfaces y archivos.
El piloto usa N=1024 y tres repeticiones. Ambos ejecutan Leapfrog con
`G=1`, `theta=0.5`, `epsilon=0.01`, `dt=0.00125` y dos pasos. El script
recompila `bh_benchmark` con GCC 16 antes de medir. `BH_CC` permite elegir
otro ejecutable GCC cuando sea necesario. Las mediciones globales tienen
los diagnósticos por trabajador desactivados.

El script genera un archivo por distribución con semilla 1729 y lo
reutiliza en todos los backends. Cada distribución corresponde a una
ejecución de `benchmarks.runner` con `--processes 1 2 --block-size 128`,
dos lanzamientos MPI con uno y dos ranks, y dos ejecuciones OpenMP con
uno y dos hilos solicitados. La fila secuencial del runner Python cubre
la configuración secuencial y sirve de referencia a ambos tamaños del
pool. MPI usa la partición `count` del runner principal y cero warmups.
OpenMP usa `static` y un límite de dos hilos. En total son 20 invocaciones
de runners para 28 configuraciones. Con tres repeticiones se miden 84
integraciones. Dentro del smoke, el bloque de 128 supera a N y puede dejar
procesos multiprocessing sin objetivos durante una evaluación.

Cada corrida crea un directorio único `smoke.*` o `pilot.*` bajo
`benchmarks/results/adversarial_performance/`. Contiene `inputs/`,
`inputs.sha256`, `csv/` con los 28 CSV nativos, `commands.sh` con las
invocaciones registradas, `campaign.log` con su salida, `campaign.sh` con
el script utilizado, `environment.json` y `verification.json`. Los
metadatos incluyen intérprete, lanzador MPI, compilador, sistema,
arquitectura, núcleos y commit de Git, más el estado de los archivos
versionados. Ante un error se conserva el directorio parcial. Al terminar
con éxito, se verifica la cobertura y se crea un ZIP junto al directorio.

| Backend | Tiempo de integración en segundos | Alcance y comprobación |
|---|---|---|
| Secuencial y multiprocessing | `integration_total_median_seconds` en `*-python.csv` | Mediana de la llamada al integrador. Multiprocessing incluye el ciclo de vida del pool. `repetitions` identifica cuántas muestras se agregaron. |
| MPI | `median_max_seconds` en `*-mpi-p*-summary.csv` | Mediana del máximo por repetición, reconstruible con el CSV raw por rank. Incluye distribución, migración y comunicaciones dentro de la llamada. |
| OpenMP | Mediana de `integration_seconds` en `*-openmp-p*.csv` | Una fila por repetición. Se compara la integración completa. `energy_seconds` registra cálculos fuera de ese intervalo. |

Las mediciones excluyen la generación y la carga del archivo. La
verificación comprueba las filas agregadas de Python, las repeticiones y
ranks de MPI, y las repeticiones y códigos de estado de OpenMP. En el
modo global, `threads_used` de OpenMP refleja el valor solicitado por el
runner y carece de una medición independiente del equipo efectivo.
Interpreta las diferencias de tiempo teniendo en cuenta los alcances de
cada implementación y el coste fijo de ejecución, especialmente en smoke.

## Balance y planificación OpenMP

Desde la raíz del repositorio, con Bash 3.2 o posterior:

```bash
bash benchmarks/run_openmp_balance.sh --smoke
bash benchmarks/run_openmp_balance.sh
```

El smoke genera cuatro archivos independientes con N=16 y una repetición.
La campaña completa copia los cuatro archivos de
`benchmarks/results/adversarial_performance/pilot.worPy6SC/inputs/` y
comprueba sus SHA-256 contra el manifiesto del piloto. Usa N=1024 y tres
repeticiones. En ambos modos se compila `bh_benchmark` antes de medir.
`PYTHON` permite seleccionar el intérprete y `BH_CC` el compilador,
con valores predeterminados `python3` y `gcc-16`.

Cada distribución se ejecuta con `static`, `dynamic` y `guided` y dos
hilos solicitados. Se usa `G=1`, `theta=0.5`, `epsilon=0.01`,
`dt=0.00125` y dos pasos. El ejecutor anuncia cada configuración y se
detiene ante el primer error. Cada corrida conserva entradas, hashes,
comandos, entorno, estado de Git, registro de ejecución y los CSV nativos
en una ruta nueva `benchmarks/results/adversarial_performance/openmp_balance.*`.
Al completar la verificación se crea un ZIP junto al directorio.

La campaña completa contiene 12 configuraciones, 36 integraciones,
24 CSV y 144 evaluaciones de fuerzas. Por repetición se comprueban
`benchmark_initial,0` y `integration,0`, `integration,1`,
`integration,2`. Cada evaluación cubre N objetivos y tiene una fila por
hilo efectivo. Con equipos de dos hilos se esperan 288 filas. Si OpenMP
forma un equipo más pequeño, `verification.json` identifica la evaluación
afectada y registra su tamaño para interpretar el resultado. El smoke
espera 12 integraciones, 48 evaluaciones y 96 filas con equipos de dos hilos.

Para estudiar el balance, compara `targets` y `work_seconds` dentro de
la misma evaluación. `work_seconds` incluye planificación y trabajo del
hilo hasta que acaba su bucle. Excluye la espera en la unión de la región.
Los intervalos por hilo se solapan y su suma no representa el tiempo
global. `integration_seconds` incluye el coste de la instrumentación,
y `energy_seconds` se mide aparte.

## Campaña definitiva CPU

Desde la raíz, con un intérprete que tenga `mpi4py` para Open MPI:

```bash
export MPI_PYTHON=python3
export MPIEXEC=mpirun
bash benchmarks/run_final_cpu.sh --smoke
bash benchmarks/run_final_cpu.sh
bash benchmarks/run_final_cpu.sh --large
```

El ejecutor compila `bh_benchmark` con `BH_CC` (por defecto, `gcc-16`) y
genera un único archivo uniforme externo con N=20.000 y semilla 1729.
Mide una integración de un paso con `G=1`, `theta=0.5`, `epsilon=0.01`
y `dt=0.00125`. Una sola invocación Python comparte la referencia
secuencial entre las cinco configuraciones multiprocessing (bloque 128).
Cada backend paralelo usa P=1,2,4,8,16 y tres repeticiones. En total son
16 configuraciones, 48 integraciones y 16 CSV nativos. El smoke usa N=16,
P=1,2 y una repetición.

MPI usa `count`, `tree` y `--remote-kernel precomputed`. El ejecutor
pasa `--bind-to none --report-bindings` a todos los lanzamientos Open MPI
y añade `--oversubscribe` para P=16. El smoke comprueba esta opción con
P=2. El exceso de trabajadores respecto a los núcleos se comprueba con
los datos de `environment.json`. OpenMP usa `static`, `OMP_PROC_BIND=false`,
un límite de 16 hilos y `--skip-energy`. Los diagnósticos por trabajador
quedan desactivados.

La campaña comprueba parámetros, repeticiones, ranks e IDs MPI,
partículas locales totales, tamaño efectivo de los equipos OpenMP
y procedencia de la entrada. Conserva los CSV nativos y un resumen de
medianas y speedup interno respecto a P1 de cada backend. Los
comandos, el log de afinidad, el entorno, el commit, el diff y el
SHA-256 quedan en un directorio único bajo `benchmarks/results/final_cpu/`.
Si un comando falla, el ejecutor conserva los resultados parciales.
El ZIP se genera después de verificar la campaña.

`--large` ejecuta únicamente MPI P=8 y OpenMP P=1 y P=8, con una
repetición y un paso Leapfrog. Usa los mismos parámetros físicos y una
entrada uniforme compartida con N=200.000 y semilla 1729. OpenMP conserva
`static` y `--skip-energy`. Los cuatro CSV nativos y los demás artefactos
quedan en un directorio `large.*` y su ZIP. El resumen calcula el speedup
OpenMP respecto a P=1. Las columnas de speedup y eficiencia MPI quedan
vacías porque este modo solo mide P=8.

## Qué se mide

Para aceleraciones, la fila secuencial mide construcción del Octree más recorrido Barnes-Hut; el CSV también separa ambas fases. En multiprocessing, la medición end-to-end suma creación del pool y segmentos compartidos, cálculo (`compute`, que incluye la copia de posiciones/masas, construcción local del árbol por worker y recorrido) y cierre del pool. El CSV informa las medianas de esas fases por separado además del total. Las fases se toman en la misma ejecución de cada repetición. El tiempo de cálculo secuencial es solo recorrido; el paralelo incluye la construcción local de árboles, de modo que el total end-to-end es la comparación principal.

Para integración, se mide la llamada completa del integrador KDK. Incluye creación y cierre del pool en multiprocessing; la interfaz actual no expone tiempos separados para cada aceleración o paso del integrador, así que no se atribuyen esas fases internamente.

Cada fila CSV resume una configuración y contiene número de partículas, carga, implementación, procesos, bloque, parámetros, repeticiones, mediana, desviación estándar muestral, speedup y eficiencia. Con una sola repetición la desviación estándar queda vacía porque no es estimable. El resumen de consola muestra las métricas principales.

Los CSV nuevos conservan las columnas históricas en el mismo orden y añaden `input_source` (`generated` o `file`) e `input_path` al final. Para un archivo externo, `particle_count` registra el N real, `input_path` registra la ruta suministrada y `seed` queda vacío. Para generación interna se guarda la semilla y `input_path` queda vacío.

## Interpretación y reproducción

El speedup se calcula como mediana secuencial dividida por la mediana de la configuración medida. La eficiencia paralela es `speedup / procesos`. La fila secuencial tiene speedup 1 y eficiencia vacía. Un valor alto de speedup no se presupone; el CSV contiene el resultado observado.

La generación usa `random.Random(seed)`, coordenadas uniformes en `[0, 1)`, velocidad inicial cero y masa `1/N`. Cada implementación recibe los mismos datos para un tamaño. La semilla, parámetros y número de pasos se guardan en el CSV. Para reproducir una corrida se deben conservar los mismos argumentos, versión de Python, hardware, estado de carga del sistema y ruta de salida.

El tiempo de cálculo paralelo incluye el árbol local reconstruido por cada worker en cada evaluación de aceleración. El tiempo de inicialización mide la llamada que crea el pool y los segmentos; el pool puede terminar de iniciar algunos workers al comenzar el primer cálculo, por lo que ese tiempo residual queda en la fase de cálculo. El cierre se informa aparte. El benchmark usa el ejecutor interno estable durante esta etapa para aislar dichas fases y excluye la validación de argumentos de la API pública. Los tiempos de integración sí usan las APIs públicas completas.

No se incluyen warmups independientes ni control de frecuencia/temperatura del equipo. Ejecutar procesos de benchmark puede competir por CPU con otras tareas. No se debe concluir que multiprocessing acelera el caso general a partir de una corrida rápida o de una sola máquina.

## Clasificación de los resultados versionados/locales

Los CSV se conservan en sus ubicaciones actuales: no se trasladan ni se regeneran para documentarlos. La clasificación evita mezclar alcance, instrumentación o parámetros distintos.

| Grupo | Archivos/prefijos reconocibles | Uso e interpretación |
|---|---|---|
| Secuencial/multiprocessing representativo | `benchmarks/resultados_{20000,50000,100000,200000}.csv` | Resultados de aceleraciones descritos en `docs/informe_benchmarks_barnes_hut.md`; no son MPI ni integración completa. |
| Validación numérica | `validation_*.csv` | Casos pequeños (por ejemplo N=256) de fuerza/energía; son evidencia de validación, no rendimiento. |
| Pilotos MPI end-to-end históricos | `mpi_leapfrog_n20000_p*_raw.csv` y `_summary.csv` | Integraciones MPI con condiciones históricas concretas; no representan la campaña principal completada ni deben mezclarse con diagnósticos instrumentados. |
| Diagnóstico de aceleraciones MPI | `mpi_diag_p4_flat_*`, `mpi_diag_p4_tree_*`, `let_diag_*` | Mediciones instrumentadas de fases/rutas remotas; sirven para diagnosticar, no para comparar directamente con tiempos end-to-end. |
| Búsqueda de particionamiento | `search_*`, `final_search_*`, `close_weighted_regularized_*` | Pilotos de N pequeño para comparar modos y candidatos. `weighted_regularized` seleccionó count en los casos registrados cuando fue el candidato geométricamente válido; no atribuirle una mejora ponderada. |
| Diagnósticos ponderados | `weighted_count_*`, `weighted_weighted_*` | Ejecuciones instrumentadas de distribución/coste con modos count/weighted; experimentales y no equivalentes a benchmarks limpios. |

La disponibilidad de cada archivo es local al checkout. Antes de preparar un commit, inspeccionar `git status` y seleccionar explícitamente los CSV que sean necesarios para reproducibilidad o evidencia. Mantener los pilotos y diagnósticos identificados como tales; no duplicar resultados en otra carpeta ni tratar resultados de distintas semillas, N, P, pasos o instrumentación como una misma serie.

## Comandos MPI

Ejemplo end-to-end para aceleraciones o integración (P lo determina `mpirun`):

```bash
mpirun -n 4 ./.venv/bin/python -m benchmarks.mpi_runner \
  --workload integration --sizes 20000 --repetitions 3 --warmups 1 \
  --seed 1729 --theta 0.5 --epsilon 0.01 --G 1 \
  --dt 0.01 --steps 100 \
  --raw-output benchmarks/results/mpi_integration_p4_raw.csv \
  --summary-output benchmarks/results/mpi_integration_p4_summary.csv
```

Cambiar `--workload integration` por `accelerations` o `both` según el objetivo. En `both`, los CSV contienen ambos workloads. La generación de condiciones iniciales se realiza en el rango raíz antes del intervalo medido; las validaciones finales quedan fuera del cronómetro. `mpi_runner` usa el modo `count` predeterminado de `integrate()` y no expone actualmente una opción de particionamiento.

El runner principal admite `--input` para ambas cargas. El rango raíz (rank 0 por defecto) lee el archivo una vez antes de medir. Mantiene el estado original para que cada warmup y repetición redistribuya las mismas partículas por Morton. Los demás rangos reciben sus bloques por `scatter`. La distribución conserva su lugar dentro del intervalo medido. Para aceleraciones con archivo se coordina también cualquier error de construcción local antes de entrar al intercambio LET.

```bash
mpirun -n 2 python3 -B -m benchmarks.mpi_runner \
  --input data/demo/initial_conditions.txt --workload both \
  --theta 0 --epsilon 0.1 --dt 0.01 --steps 2 --warmups 1 --repetitions 2 \
  --raw-output /tmp/bh-mpi-external-raw.csv --summary-output /tmp/bh-mpi-external-summary.csv
```

`--sizes` es opcional con un archivo y admite un único N coincidente. `--seed` se reserva para generación interna. Ambos CSV registran el N real, `input_source` e `input_path`. El campo `seed` queda vacío para `file`. Con `--sequential-csv`, una referencia externa debe corresponder a la misma ruta y a los mismos parámetros. Conserva el archivo original para reproducir la comparación.

Las pruebas focalizadas del runner pueden ejecutarse con `mpirun -n 1 python3 -B -m unittest tests.test_mpi_benchmarks -v` y con `-n 2`. Con `-n 3`, el caso externo de dos partículas comprueba además la ejecución con un rank vacío.

Para diagnóstico instrumentado de la distribución y migración, `benchmarks.mpi_leapfrog_diagnostic` acepta `--particles`, `--partition-mode count|weighted|weighted_regularized`, `--repetitions`, `--warmups`, `--seed`, `--theta`, `--epsilon`, `--G`, `--dt`, `--steps`, `--root`, `--raw-output` y `--summary-output`. Los valores geométricos y parámetros Morton opcionales se muestran con `--help`. Estas mediciones incluyen instrumentación y deben analizarse aparte del runner end-to-end.

La herramienta `benchmarks.mpi_diagnostic` mide aceleraciones con `--particles`, `--repetitions`, `--warmups`, `--seed`, `--theta`, `--epsilon`, `--G`, `--root`, `--remote-method flat|tree`, `--raw-output` y `--summary-output`. Todas las herramientas MPI rechazan archivos de salida existentes, así que usar una ruta única para cada ejecución.

Ambos diagnósticos aceptan `--input` y leen el archivo de siete columnas
una vez en el rank 0, antes de medir. Con archivo, `--particles` es opcional
y debe coincidir con el N real si se indica. `--seed` se reserva para
generación interna y `--root` debe ser 0 con `--input`. Sin archivo se
mantienen la generación uniforme, N=20 000 y semilla 1729 por defecto,
así como la posibilidad de elegir el rank raíz.

```bash
PY=${MPI_PYTHON:-python3}
MPIEXEC=${MPIEXEC:-mpirun}
out="$(mktemp -d)"
"$PY" -B -m python.sequential.distributions --distribution asymmetric \
  --n 9 --seed 1729 --output "$out/asymmetric.txt"

"$MPIEXEC" -n 2 "$PY" -B -m benchmarks.mpi_diagnostic \
  --input "$out/asymmetric.txt" --theta 0.5 --epsilon 0.01 --G 1 \
  --warmups 0 --repetitions 1 \
  --raw-output "$out/forces-raw.csv" --summary-output "$out/forces-summary.csv"

"$MPIEXEC" -n 2 "$PY" -B -m benchmarks.mpi_leapfrog_diagnostic \
  --input "$out/asymmetric.txt" --particles 9 --theta 0.5 --epsilon 0.01 --G 1 \
  --dt 0.00125 --steps 2 --partition-mode count --warmups 0 --repetitions 1 \
  --raw-output "$out/leapfrog-raw.csv" --summary-output "$out/leapfrog-summary.csv"
```

Los CSV raw y summary añaden `input_source` (`file` o `generated`),
`input_path` y `state_sha256`. El SHA-256 se calcula sobre el estado
en su orden de entrada, serializado en siete columnas con 17 cifras significativas y
saltos LF, igual que en la validación física. Los archivos externos dejan
`seed` vacío. Las entradas generadas registran su semilla y dejan
`input_path` vacío.

### Comparación A/B del kernel remoto MPI

El ejecutor `benchmarks/run_mpi_kernel_ab.sh` prepara ambas campañas desde la
raíz del repositorio. Usa Bash 3.2 o posterior, Python con `mpi4py` y un
lanzador compatible con esa instalación. `MPI_PYTHON` y `MPIEXEC` aceptan
rutas a ejecutables y usan `python3` y `mpirun` por defecto.

```bash
export MPI_PYTHON=./.venv/bin/python   # Ajustar a un Python con mpi4py
export MPIEXEC=mpirun
bash benchmarks/run_mpi_kernel_ab.sh --smoke  # N=16 y un par por configuración
bash benchmarks/run_mpi_kernel_ab.sh          # Campaña completa, N=1024
```

La campaña completa copia las cuatro entradas de `pilot.worPy6SC/inputs/`
y comprueba sus SHA-256 contra el manifiesto del piloto antes de medir. El
smoke genera entradas independientes con semilla 1729. Cada lanzamiento
usa una repetición, cero warmups, dos pasos, `G=1`, `theta=0.5`,
`epsilon=0.01`, `dt=0.00125`, partición `count` y método remoto `tree`.

| Campaña | Ranks | Pares por distribución y cantidad de ranks | Integraciones completas | Integraciones smoke |
|---|---|---|---:|---:|
| A · rendimiento global | 1 y 2 | AB, BA, AB, BA, AB | 80 | 16 |
| B · diagnóstico Leapfrog | 2 | AB, BA, AB | 24 | 8 |

A representa `baseline` y B representa `precomputed` en la columna de orden
de cada par. Cada diagnóstico registra tres evaluaciones de fuerzas, incluida
la fuerza inicial, para un total de 72 en la campaña completa y 24 en el smoke.
Cada evaluación contiene una fila raw por rank.

Cada lanzamiento conserva los CSV nativos bajo `A-global/` o
`B-instrumented/`. `measurements.csv` enlaza ambos CSV con su par, posición
real de ejecución y SHA-256 de entrada. El directorio
`benchmarks/results/adversarial_performance/mpi_kernel_ab.XXXXXXXX/`
incluye también los comandos, log, entradas, hashes, entorno, estado de Git
y el diff del código MPI y sus dependencias relevantes respecto a HEAD.
El ejecutor verifica cobertura, parámetros, tiempos y concordancia de los
contadores remotos y por propietario por rank y paso. Si falla, conserva
los archivos parciales y el log. Si completa las comprobaciones, publica
`verification.json` y un ZIP con comprobación de integridad.

Para A, compara `median_max_seconds` dentro de cada par de igual
distribución y cantidad de ranks. Ese campo es el máximo entre ranks de
la única repetición. P=1 mide el comportamiento sin fuentes de otros ranks.
Para B, analiza los tiempos de preparación y evaluación remota por paso
con sus contadores. Los tiempos instrumentados de B corresponden a un
experimento separado del tiempo global de A.

Los tres ejecutores MPI aceptan `--remote-kernel baseline|precomputed`.
Con `tree`, omitir la opción selecciona `precomputed`. El método `flat`
del diagnóstico de aceleraciones y `tree_reference` de la API MPI usan
`baseline` por defecto y rechazan la selección explícita de `precomputed`.
`--remote-kernel baseline` mantiene disponible la ruta original con
`tree`. La última columna de los CSV raw y summary, `remote_kernel`,
registra el kernel efectivo. La [campaña A/B](adversarial_performance.md#kernel-remoto-mpi-comparación-ab-y-adopción)
validó la mejora en N=1024 y P=2. La escalabilidad con tamaños mayores
queda pendiente.

La ruta `precomputed` calcula `log(G)` una vez por evaluación de fuerzas y
`log(G) + log(masa)` una vez por entrada positiva del plan remoto. Conserva
un término por entrada hasta terminar la evaluación. `log(float_max)` se
calcula al cargar el módulo y `3 * log(distancia suavizada)` una vez por
interacción. Los prefactores se miden dentro de
`remote_interaction_plan_build_seconds` y su uso dentro de
`remote_interaction_evaluation_seconds`. Compara ambas fases juntas cuando
quieras incluir el coste de preparación. Los CSV del runner principal
permiten comparar el tiempo global con las mismas condiciones de ejecución.
Con un rank no hay fuentes remotas de otros ranks.

Ejemplo reproducible con la misma entrada y dos ranks para cada par:

```bash
(
  set -e
  PY=${MPI_PYTHON:-python3}
  MPIEXEC=${MPIEXEC:-mpirun}
  out="$(mktemp -d)"
  "$PY" -B -m python.sequential.distributions --distribution asymmetric \
    --n 12 --seed 1729 --output "$out/input.txt"
  for kernel in baseline precomputed; do
    for runner in mpi_runner mpi_diagnostic mpi_leapfrog_diagnostic; do
      case "$runner" in
        mpi_runner) extra=(--workload integration --dt 0.00125 --steps 2) ;;
        mpi_diagnostic) extra=(--remote-method tree) ;;
        mpi_leapfrog_diagnostic) extra=(--partition-mode count --dt 0.00125 --steps 2) ;;
      esac
      "$MPIEXEC" -n 2 "$PY" -B -m "benchmarks.$runner" "${extra[@]}" \
        --input "$out/input.txt" --remote-kernel "$kernel" \
        --theta 0.5 --epsilon 0.01 --G 1 --warmups 0 --repetitions 1 \
        --raw-output "$out/$runner-$kernel-raw.csv" \
        --summary-output "$out/$runner-$kernel-summary.csv"
    done
  done
  printf '%s\n' "$out"
)
```

El diagnóstico Leapfrog ahora exporta `let_pack`, `mpi_buffer_preparation`,
`mpi_exchange` y `let_reconstruction_validation` con sufijo `_seconds`
en raw y `_max_seconds` y `_mean_seconds` en summary. Estas subfases están
incluidas en `initial_acceleration_calculation` en el paso 0 y en
`acceleration_calculation` en los pasos KDK. Para un desglose, usa la fase
contenedora o sus subfases, evitando sumar ambas. Lo mismo aplica a
`morton_migration_total` y sus fases de migración, incluidos los
intercambios, que a su vez contienen preparación, colectivas y
reconstrucción. El tiempo de una colectiva bloqueante incluye la posible
espera de otros ranks.

En los diagnósticos RemoteOctree, `remote_force_evaluations` cuenta evaluaciones gravitacionales reales de interacciones aceptadas. `remote_force_evaluations_by_owner` distribuye un crédito total de 1 por evaluación entre los `owner_ranks` con masa positiva representados por la interacción; la atribución es igualitaria, no ponderada por masa. Para un agregado compartido el crédito es fraccionario. Por ello, la suma por propietario coincide con el total global salvo redondeo de punto flotante. `remote_shared_aggregate_evaluations_by_owner` aplica la misma atribución fraccionaria, pero solo a los nodos agregados que contienen fuentes de varios rangos. Son créditos de carga estimada, no el número de evaluaciones independientes de partículas de cada rango. Las partículas de masa cero se conservan en el árbol y su cobertura, pero no reciben crédito de evaluación gravitacional.
