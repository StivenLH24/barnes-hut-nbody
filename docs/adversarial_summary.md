# Cierre de la etapa de distribuciones adversariales CPU

La etapa deja dos perfiles de **validación física**, una caracterización de
**rendimiento y balance** a N=1024 y una mejora MPI adoptada tras una comparación
A/B. La validación cubre Python secuencial, multiprocessing, MPI y C/OpenMP.
Los perfiles describen las entradas y duraciones ensayadas. Los valores
predeterminados de los parámetros físicos del código se conservan.

## Entradas reproducibles

El [generador de distribuciones](../python/sequential/distributions.py) usa
una semilla explícita y masas iguales a 1/N. Las campañas usaron la semilla
1729. Todos los backends leen el mismo archivo de siete columnas
`x y z vx vy vz mass`. El archivo conserva el orden de las partículas y se
serializa con 17 cifras significativas y saltos LF. El CLI imprime su SHA-256
y requiere una ruta nueva. Con `input_source=file`, la semilla describe la
generación de la entrada y el campo `seed` de los CSV queda vacío cuando
existe. Los CSV físicos registran el SHA-256 del estado canónico, que coincide
con el hash de los archivos generados usados aquí.

| Distribución | Geometría y población | Velocidad inicial | N mínimo |
|---|---|---|---:|
| `uniform` | Cubo [0,1)³, secuencia del generador histórico | Cero | 1 |
| `colliding_clusters` | Esferas centradas en A=(0.25, 0.5, 0.5) y B=(0.75, 0.5, 0.5), radio 0.1. A recibe ⌈N/2⌉ | A: +0.5 en x. B: −0.5 en x | 2 |
| `concentrated` | Esfera centrada en (0.25, 0.25, 0.25), radio 0.1 | Cero | 1 |
| `asymmetric` | Centros A y B, radios 0.05 y 0.15. A recibe el 85% redondeado al entero más cercano, con empates hacia arriba y máximo N−1 | Cero | 2 |

El muestreo de las esferas es uniforme en volumen por rechazo en el cubo.
El generador mezcla las distribuciones de dos cúmulos de forma determinista.
En colisión con N impar, el reparto deja un momento inicial residual de
`0.5/N` en x con la velocidad predeterminada. Los parámetros opcionales
`--radius` y `--approach-speed` y sus límites se detallan en
[Distribuciones iniciales reproducibles](benchmarks.md#distribuciones-iniciales-reproducibles).

## Fuerzas y perfiles físicos

La [validación cruzada CPU](validacion.md#validación-cruzada-de-las-versiones-cpu)
verifica aceleraciones y estados Leapfrog por ID frente al cálculo directo
en casos pequeños. Con `theta=0` aplica tolerancias absoluta y relativa de
`1e-12`. Con `theta=0.5` caracteriza el error. Las pruebas del repositorio
cubren además la geometría, los lectores y la integración de las entradas
adversariales. Véanse [test_cross_implementation.py](../tests/test_cross_implementation.py),
[test_distributions.py](../tests/test_distributions.py) y
[test_physical_validation.py](../tests/test_physical_validation.py).

Las campañas de fuerzas usaron suavizado Plummer con `G=1` y
`epsilon=0.01`. Las 32 configuraciones
[uniformes](../benchmarks/results/physical_validation/) y las 36
[adversariales](../benchmarks/results/adversarial_validation/forces_n256.SrYEo2Mf/)
cubren los cuatro backends. Con `theta=0` y N=256, el mayor error absoluto
por componente fue `4.88e-15` en uniforme y `3.41e-13` entre las tres
distribuciones adversariales. Con `theta=0.5`, el mayor L2 relativo
uniforme fue 0.60324% en N=256 y 0.51279% en N=1024. Los máximos
individuales llegaron a 18.39% y 8.35%, respectivamente.

Para las entradas adversariales de N=256, la tabla toma el máximo entre
los cuatro backends para cada métrica. Los porcentajes son 100 veces las
fracciones de los CSV.

| Distribución | L2 con theta=0.25 | L2 con theta=0.5 | Máximo individual con theta=0.25 | Máximo individual con theta=0.5 |
|---|---:|---:|---:|---:|
| `colliding_clusters` | 0.08388% | 0.72518% | 0.88960% | 3.36306% |
| `concentrated` | 0.06950% | 0.66694% | 0.20405% | 2.49588% |
| `asymmetric` | 0.07184% | 0.72175% | 3.75401% | 6.33707% |

### Energía a duración física fija

La deriva es `|E(t) − E(0)| / |E(0)|`. Los resultados de esta sección la
expresan en porcentaje. El máximo corresponde a las muestras guardadas.
Las campañas confirmatorias muestrearon el estado inicial y cada paso
completo. El 1% fue un objetivo experimental.

| Perfil para N=256 y T=1 | Theta, dt y pasos | Mayor deriva máxima observada entre backends |
|---|---|---:|
| Uniforme de referencia | 0.5, 0.00125, 800 | 0.338362% |
| Uniforme alternativo | 0.5, 0.0025, 400 | 0.742462% |
| Adversarial confirmado | 0.25, 0.00015625, 6400 | 0.427087% |

En uniforme, el paso fino redujo la deriva máxima en los cuatro backends.
En MPI la deriva final subió de 0.126288% a 0.171598% pese a la reducción
del máximo. El [cierre uniforme](validacion.md#cierre-experimental-de-la-validación-física-cpu)
conserva las tablas completas y los comandos.

El [piloto adversarial](../benchmarks/results/adversarial_validation/energy_pilot_n256.ZR0YKOlK/)
aplicó el perfil uniforme de referencia a las tres entradas distintas de
`uniform` en secuencial. Las derivas máximas fueron 2.364612% en colisión,
9.729244% en concentrada y 10.365148% en asimétrica. Para investigar esta
última se conservó su estado inicial y se acortó la duración a T=0.1.

- En el [diagnóstico](../benchmarks/results/adversarial_validation/energy_diagnostic_n256.bVIWI62z/),
  `theta=0` con el paso original dio 14.904597% de deriva máxima. A ese
  paso eliminar la aproximación espacial fue insuficiente. Con
  `dt=0.000625` los casos de theta positivo siguieron por encima del 1%.
- En el [refinamiento](../benchmarks/results/adversarial_validation/energy_refinement_n256.6wfTQUH4/),
  `theta=0.5` dio 1.352332% con `dt=0.0003125` y 1.600139% con
  `dt=0.00015625`. Con el paso fino y `theta=0` se obtuvo 0.454082%.
  La deriva máxima con theta positivo presentó una respuesta no monótona.
- La [prueba combinada](../benchmarks/results/adversarial_validation/energy_combined_n256.ltkJ8b9i/)
  con `theta=0.25` dio 1.434836% con `dt=0.0003125` y 0.222577%
  con `dt=0.00015625`. Con esa última combinación se volvió a T=1.

La [confirmación secuencial](../benchmarks/results/adversarial_validation/energy_confirmation_n256.Joqxagpl/)
y la [validación paralela](../benchmarks/results/adversarial_validation/energy_parallel_n256.CIk0isG9/)
cubren las tres entradas y los cuatro backends, con un trabajador secuencial
y dos trabajadores por backend paralelo. Los máximos entre backends fueron
0.066935% en colisión, 0.207999% en concentrada y 0.427087% en asimétrica.
Se verificaron las derivas de los 24 CSV adversariales de energía, con
82 264 muestras en total, incluidos los experimentos de descarte. El
refinamiento permite elegir un perfil para estos casos. Un orden de
convergencia formal y la validez con otros N, semillas o duraciones
quedan pendientes.

## Rendimiento y balance

El [piloto global](../benchmarks/results/adversarial_performance/pilot.worPy6SC/)
midió dos pasos con N=1024, `G=1`, `theta=0.5`, `epsilon=0.01` y
`dt=0.00125` (T=0.0025), con tres repeticiones y diagnósticos desactivados.
Esta configuración de rendimiento es distinta del perfil energético
adversarial de T=1. Las cuatro entradas coinciden byte a byte por
distribución entre el piloto, los tres diagnósticos de balance y la
campaña A/B. Las tablas, fórmulas y manifiestos están en
[Rendimiento y balance CPU](adversarial_performance.md).

| Backend | Piloto global, speedup interno P2/P1 | Evidencia de balance y decisión |
|---|---:|---|
| Multiprocessing | 1.78–1.83× | Con bloque 128, cada uno de los dos procesos recibió cuatro bloques y 512 objetivos por evaluación. La reconstrucción privada costó alrededor del 5–6% del trabajo por proceso. Se conserva bloque 128 como referencia. [CSV por proceso](../benchmarks/results/adversarial_performance/multiprocessing_balance.OCG0J9a3/) |
| MPI histórico | 0.81–0.95× | Con partición `count`, cada rank recibió 512 objetivos. El balance temporal remoto fue 0.863–0.940. La fase remota representó el 69–75% de la suma de fuerzas locales y remotas. El intercambio LET fue menor en este piloto. Se conserva `count` como control. [CSV por rank](../benchmarks/results/adversarial_performance/mpi_balance.YRyux7X5/) |
| OpenMP | 1.82–1.93× | El piloto global usó `static`. En el diagnóstico, `static` registró 512 objetivos por hilo y `guided` obtuvo la menor mediana instrumentada en tres distribuciones. `static` queda como referencia de campaña y `guided` como candidato a contrastar sin diagnóstico. [CSV por hilo](../benchmarks/results/adversarial_performance/openmp_balance.UgZyaR5b/) |

El speedup compara tiempos globales dentro de cada backend. La eficiencia
paralela divide ese cociente entre P. El balance divide la carga media
entre la carga máxima por evaluación y depende de la métrica empleada.
La integración OpenMP excluye `energy_seconds`. Los tiempos instrumentados
se analizan dentro de sus campañas. Las fases anidadas se contabilizan
una sola vez. Los rangos de algunos tiempos se solapan y las mediciones
carecen de datos para atribuir diferencias a caché, ancho de banda o
costes de barrera por hilo.

### Kernel remoto MPI

El piloto global y el diagnóstico MPI histórico preceden a la introducción
de `precomputed`. Sus CSV carecen del campo `remote_kernel` y corresponden
a la ruta original, hoy `baseline`. La
[campaña A/B](../benchmarks/results/adversarial_performance/mpi_kernel_ab.glbnqs25/)
registró ambos kernels explícitamente. Con N=1024 y P=2, las medianas
globales bajaron 15.41% en uniforme, 12.88% en colisión, 11.50% en
concentrada y 13.42% en asimétrica. Los 20 pares P2 favorecieron a
`precomputed`. El mayor aumento entre medianas P1 fue 2.09%. En los 12
pares instrumentados coincidieron los contadores remotos y su atribución
por propietario. La fase de evaluación remota bajó 16.05–28.78%.
[Metodología y resultados A/B](adversarial_performance.md#kernel-remoto-mpi-comparación-ab-y-adopción).

La igualdad numérica comprobada en
[test_mpi_remote_kernel.py](../tests/test_mpi_remote_kernel.py) y la campaña
a igual P sustentan la adopción. Con `tree`, la API y los ejecutores MPI
seleccionan `precomputed` por defecto. `flat` y `tree_reference` conservan
`baseline`. Los ejecutores aceptan `--remote-kernel baseline|precomputed`
y registran el kernel efectivo. El ahorro medido se refiere a N=1024 y
P=2 sobre estas entradas.

## Reproducción y alcance pendiente

Los siguientes comandos usan la interfaz vigente desde la raíz. Las rutas
de salida deben ser nuevas. Para MPI, configura `MPI_PYTHON` y `MPIEXEC`
con ejecutables compatibles. Para la validación física OpenMP, compila con
`make -C c ../build/bh_cross_validation`.

```bash
out="$(mktemp -d)"
python3 -B -m python.sequential.distributions --distribution asymmetric \
  --n 256 --seed 1729 --output "$out/asymmetric.txt"
python3 -B -m benchmarks.physical_validation --mode forces --backend sequential \
  --input "$out/asymmetric.txt" --g 1 --theta 0.25 --epsilon 0.01 \
  --output "$out/forces.csv"
python3 -B -m benchmarks.physical_validation --mode energy --backend sequential \
  --input "$out/asymmetric.txt" --g 1 --theta 0.25 --epsilon 0.01 \
  --dt 0.00015625 --steps 6400 --duration 1 --energy-every 1 --output "$out/energy.csv"
```

La [guía de benchmarks](benchmarks.md) documenta el orquestador
`benchmarks.run_cpu`, el [piloto global](benchmarks.md#piloto-global-cpu-con-distribuciones-adversariales)
y las CLI nativas de [diagnóstico por proceso](benchmarks.md#diagnóstico-por-trabajador-de-multiprocessing),
[MPI](benchmarks.md#comandos-mpi) y [OpenMP](benchmarks.md#balance-y-planificación-openmp).
`bash benchmarks/run_mpi_kernel_ab.sh` reproduce la selección explícita
de ambos kernels. Los scripts `run_adversarial_performance.sh` y
`run_mpi_balance.sh` delegan la selección al ejecutor MPI. En el código
actual usan `precomputed`. Para reproducir la ruta histórica con el código
vigente, usa los comandos nativos equivalentes con `--remote-kernel baseline`.

Para las campañas definitivas queda medir tamaños y cantidades de
trabajadores mayores, más semillas y duraciones, y conservar commit,
diff, hashes y entorno por corrida. El perfil adversarial necesita
validación energética a esos tamaños y el muestreo directo cuesta
O(N²) por muestra. La conveniencia del particionado ponderado, la
reutilización de árboles privados y los cambios de bloque o chunk
quedan por medir. El intercambio LET y la migración no justificaron
priorizar rediseños de transporte en el piloto. Los resultados con
`guided` requieren una comparación global controlada para decidir si
conviene cambiar la política de referencia.
