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
