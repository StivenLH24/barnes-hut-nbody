# Validación y pruebas

Este registro distingue pruebas de correctitud de mediciones de rendimiento. Los resultados son los observados en el entorno documentado; no implican que la campaña MPI principal esté completa.

## Entorno de validación

- macOS Apple Silicon, Python 3.13.18.
- mpi4py 4.1.2 con Open MPI 5.0.11.
- Suite ejecutada desde la raíz con el entorno virtual del repositorio.

## Pruebas automatizadas ejecutadas

| Comando | Resultado observado |
|---|---|
| `./.venv/bin/python -B -m unittest discover -s tests -p 'test_*.py' -v` | 181 pruebas, OK, 4 omitidas por condiciones dependientes del tamaño del comunicador. |
| Suite MPI enfocada bajo `mpirun -n 1`, `-n 2`, `-n 4` y `-n 8` | 98 pruebas por proceso/rango en cada configuración; todas OK. Hubo omisiones condicionales cuando un caso no aplicaba a esa cantidad de rangos. |
| `git diff --check` | Sin errores de whitespace en los cambios inspeccionados. |

La suite completa dio inicialmente errores de permisos al crear memoria compartida POSIX dentro del sandbox. Al repetirla con permiso para esa operación, pasó. Los tests de multiprocessing requieren que el sistema permita esa memoria compartida. Las pruebas MPI se ejecutan en cada proceso y cubren casos pequeños; no son benchmarks.

La batería MPI enfocada incluyó:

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

Los casos cubren fuerzas theta cero y positiva, comparación con secuencial/directa en sistemas pequeños, conservación de IDs, LET, intercambios, migración, energía de trayectorias pequeñas, diagnósticos y modos de particionamiento. No todos los casos se ejecutan con N grande.

## Fuerzas y aceleraciones

Las suites `test_direct_force.py`, `test_barnes_hut.py`, `test_mpi_accelerations.py` y `test_mpi_remote_octree.py` comparan contra la fuerza directa o Barnes–Hut secuencial en conjuntos de prueba pequeños. El CSV `benchmarks/results/validation_forces.csv` corresponde a N=256 y es validación numérica, no rendimiento.

## Integración y energía

`test_leapfrog.py` y `test_mpi_leapfrog.py` cubren KDK, theta cero, theta positivo, varios pasos, partículas coincidentes/vacías y comparación de trayectorias. Hay pruebas MPI de trayectoria/energía para N=36 y 12 pasos; las salidas numéricas se imprimen durante el test. El CSV `validation_energy.csv` también es una prueba pequeña, no una medición de escalabilidad.

Las pruebas aprobadas no sustituyen una validación de deriva energética en N=20.000 con 100 pasos ni una comparación experimental de trayectorias de larga duración para todos los modos ponderados.

## Estado de rendimiento

- Los archivos `benchmarks/resultados_20000.csv`, `resultados_50000.csv`, `resultados_100000.csv` y `resultados_200000.csv` contienen resultados secuenciales/multiprocessing de aceleraciones. El informe versionado `docs/informe_benchmarks_barnes_hut.md` documenta esa medición.
- Hay pilotos y diagnósticos MPI con N=5.000 y N=20.000, alcances distintos, modos instrumentados y diferentes cantidades de pasos. No deben combinarse en una sola curva de escalabilidad.
- Los diagnósticos `mpi_diag_p4_flat/tree` instrumentan fases y comparan rutas remotas; no son comparables directamente con tiempos no instrumentados.
- La campaña principal MPI N=20.000, P=1,2,4,8, 100 pasos, tres repeticiones y un warmup no está registrada como completada en estos resultados.
- Los resultados weighted son experimentales. Los pilotos de N=5.000 no demostraron mejora consistente; `weighted_regularized` usó los cortes count al ser el único candidato geométricamente válido en las configuraciones analizadas.

Antes de añadir resultados nuevos, registrar N, semilla, theta, epsilon, G, dt, pasos, modo, P, repeticiones, warmups, alcance cronometrado, hardware y versión MPI. Guardar archivos en rutas nuevas y distinguir explícitamente tiempos instrumentados y end-to-end.
## Validación cruzada de las versiones CPU

`tests/test_cross_implementation.py` compara el estado completo por ID
frente a las aceleraciones directas O(N²) y Leapfrog KDK con fuerza directa.
Ejecutar desde la raíz del repositorio, con un compilador OpenMP compatible
con `c/Makefile`, un lanzador MPI y Python con `mpi4py` compatible con ese
lanzador.

```bash
make -C c ../build/bh_cross_validation
python3 -B -m unittest discover -s tests -p 'test_cross_implementation.py' -v
```

El comando de Python se ejecuta directamente. La prueba inicia sus propios
procesos MPI. `MPIEXEC` selecciona el ejecutable lanzador y `MPI_PYTHON` el
intérprete de los ranks. Por defecto se usan `mpirun` y el intérprete de la
prueba. Los subprocesos MPI tienen 30 segundos de límite y C tiene 15.
El proceso de prueba necesita acceso a memoria compartida y a comunicación
local de MPI.

Los archivos de siete columnas contienen un par de partículas, una
distribución asimétrica de 12 partículas en tres dimensiones y el par de
`data/demo/initial_conditions.txt`. Los dos primeros archivos son
temporales. Se usa gravedad Plummer con `G=1`, `epsilon=0.1`,
`dt=0.01`, dos pasos y `theta` de 0 o 0.5. Se ejecuta Python secuencial
y se usan uno y dos procesos multiprocessing, ranks MPI e hilos OpenMP.

Python llama sus APIs y asocia el índice de entrada al ID, de acuerdo con
el orden que devuelven. MPI reúne los bloques locales solo en la prueba.
`c/tests/cross_validation.c` carga el mismo archivo y exporta el estado
por ID con 17 cifras significativas usando las APIs C/OpenMP. El benchmark
queda fuera de la recuperación de datos. Las aceleraciones finales se
recalculan sobre las posiciones finales con la API de la implementación
correspondiente.

La prueba comprueba N, IDs únicos y completos, masas exactas, posiciones y
velocidades iniciales exactas y valores finitos. Para `theta=0`, se comprueba
cada componente con tolerancia relativa y absoluta de `1e-12`, la misma
combinación empleada en las pruebas multiprocessing. La tolerancia absoluta
cubre componentes cercanas a cero. Para ambos valores de `theta` se
imprimen el error absoluto máximo por componente y
`||resultado - referencia||₂ / ||referencia||₂` para aceleraciones iniciales
y finales, posiciones finales y velocidades finales. Si la norma de
referencia es cero, se informa el máximo absoluto y el L2 relativo figura
como `n/a`.

Con `theta=0.5`, los dos pares quedaron al nivel del redondeo y el caso
asimétrico mostró aproximaciones en las cuatro implementaciones. En la
ejecución de referencia con el caso asimétrico, el L2 relativo de aceleración
inicial estuvo entre `5.53e-6` y `9.99e-5`. Los máximos absolutos
observados de posición y velocidad finales fueron `2.39e-7` y
`2.40e-5`. Son mediciones de caracterización. Para futuras regresiones
de `theta` positivo, se propone establecer bandas por conjunto e
implementación tras repetir la caracterización en los entornos admitidos.
La prueba actual carece de un límite de aceptación para la magnitud de
ese error. Los casos pequeños tampoco caracterizan rendimiento o
escalabilidad.

## Validación física configurable

`benchmarks.physical_validation` selecciona un backend por ejecución:
`direct`, `sequential`, `multiprocessing`, `mpi` u `openmp`. Reutiliza el
lector de siete columnas, el generador determinista, la referencia directa
y las métricas de `benchmarks.validation`. El ejecutor histórico de fuerzas
y energía y `benchmarks.convergence` conservan sus comandos y esquemas.
La interfaz nueva integra toda la trayectoria en una sola llamada y permite
reproducir pares `dt, steps` a duración constante.

Ejemplos funcionales pequeños desde la raíz, con rutas de salida nuevas:

```bash
make -C c ../build/bh_cross_validation
python3 -B -m benchmarks.physical_validation --mode forces --backend sequential \
  --input data/demo/initial_conditions.txt --g 1 --theta 0 --epsilon 0.1 \
  --output /tmp/bh-small-force.csv
python3 -B -m benchmarks.physical_validation --mode energy --backend openmp --workers 2 \
  --input data/demo/initial_conditions.txt --g 1 --theta 0 --epsilon 0.1 \
  --dt 0.01 --steps 5 --duration 0.05 --energy-every 2 --output /tmp/bh-small-energy.csv
python3 -B -m unittest tests.test_physical_validation -v
```

Para MPI se necesita `mpi4py` compatible con el lanzador. Ejecuta Python
directamente y usa `MPIEXEC` o `MPI_PYTHON` para seleccionar los programas
si difieren de `mpirun` o del intérprete actual. La prueba usa hasta dos
trabajadores y pone límites de tiempo a los subprocesos. Las ejecuciones
normales pueden durar lo que requiera la configuración.

En fuerzas se compara cada vector por ID original. El CSV contiene el
máximo absoluto por componente, el máximo de la norma del error por
partícula y el L2 global relativo
`||a - a_directa||₂ / ||a_directa||₂`. También registra la media y el máximo
de los cocientes individuales definidos, junto con el número de cocientes
indefinidos. Las magnitudes absolutas tienen las unidades de aceleración de
la entrada. Todos los cocientes son fracciones. Se calcula la norma de
forma escalada para incluir referencias pequeñas no nulas sin imponer un
piso al denominador. Ante norma cero o cociente fuera del rango finito se
escribe `n/a` y se conservan las métricas absolutas. Cada ejecución de fuerzas
calcula su referencia directa una vez.

En energía, `K = ½ Σ mᵢ ||vᵢ||²`,
`U = −G Σ(i<j) mᵢmⱼ / sqrt(||rᵢ−rⱼ||² + epsilon²)` y `E = K + U`.
Las energías se expresan en unidades de masa por longitud al cuadrado
divididas por tiempo al cuadrado. El tiempo físico es `paso * dt`, en las
unidades del sistema de entrada. La deriva absoluta es `|E−E₀|` y la relativa
es `|E−E₀| / |E₀|`. Si `E₀ = 0`, las derivas relativas figuran como `n/a`.
Se registra el paso 0, los múltiplos de `--energy-every` y el paso final.
La deriva máxima corresponde a esas muestras. Con el ejemplo anterior,
los pasos son 0, 2, 4 y 5 y la deriva relativa final observada es
aproximadamente `1.735e-7`, expresada como fracción.

Los observadores están desactivados en los runners de rendimiento. Python
observa después del kick final, conservando el mismo pool en multiprocessing.
MPI reúne los bloques en el rank raíz únicamente en pasos muestreados.
OpenMP reutiliza el auxiliar C y su API de energía en los mismos puntos.
Los CSV registran `G`, `theta`, `epsilon`, backend, trabajadores, N,
origen, semilla, parámetros temporales y SHA-256 de las siete columnas
canónicas en el orden original, serializadas con 17 cifras significativas.
La referencia directa de fuerzas y cada muestra de energía cuestan O(N²).
Los CSV de validación física no contienen tiempos de rendimiento.

Para preparar campañas posteriores, sustituye `N` por el tamaño elegido.
La opción `--duration` comprueba que se conserve `dt * steps`; se debe usar
el mismo conjunto y los mismos parámetros físicos al variar `dt`.
Los siguientes comandos están disponibles y no se ejecutaron en esta tarea:

```bash
python3 -B -m benchmarks.physical_validation --mode forces --backend sequential \
  --n "$N" --seed 1729 --g 1 --theta 0.5 --epsilon 0.01 --output "forces-N${N}.csv"

for pair in '0.02 50' '0.01 100' '0.005 200' '0.0025 400' '0.00125 800'; do
  read -r dt steps <<< "$pair"
  python3 -B -m benchmarks.physical_validation --mode energy --backend sequential \
    --n "$N" --seed 1729 --g 1 --theta 0.5 --epsilon 0.01 \
    --dt "$dt" --steps "$steps" --duration 1 --energy-every 50 \
    --output "energy-N${N}-dt${dt}.csv"
done
```
