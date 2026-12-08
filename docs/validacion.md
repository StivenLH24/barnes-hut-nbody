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
