# Resultados definitivos CPU de Barnes–Hut

## Metodología y entorno

Las dos campañas integraron **un paso completo de Leapfrog KDK** sobre
una distribución uniforme en el cubo unitario, con velocidades iniciales
nulas y masas iguales a 1/N. Cada campaña generó un archivo externo de siete
columnas con semilla 1729 y compartió ese mismo archivo entre sus backends.
Los parámetros fueron G=1, θ=0.5, ε=0.01 y dt=0.00125. En N=20.000 se
midieron 16 configuraciones con tres repeticiones cada una. En N=200.000
se midieron tres configuraciones con **una única repetición cada una**.

El entorno registrado fue macOS arm64 en Apple M1 con ocho núcleos físicos
y ocho lógicos, Python 3.13.18, mpi4py 4.1.2, Open MPI 5.0.11 y GCC 16.2.0
con OpenMP. Multiprocessing usó bloques de 128 y una sola serie de
referencia secuencial. MPI usó `count`, `tree`, `precomputed`, cero warmups
y `--bind-to none --report-bindings` en todos los lanzamientos. Se añadió
`--oversubscribe` en P=16. OpenMP usó `static`, `OMP_PROC_BIND=false`,
`OMP_THREAD_LIMIT=16` y `--skip-energy`. Los diagnósticos por trabajador
quedaron desactivados.

El tiempo Python es la mediana del integrador y en multiprocessing incluye
el ciclo de vida del pool. Para MPI se toma el máximo entre ranks por
repetición y luego la mediana de esos máximos. El intervalo incluye la
distribución inicial y las operaciones distribuidas de la integración.
Para OpenMP se usa la mediana de `integration_seconds`. La lectura, las
subfases separadas sobre el estado inicial y la comprobación del equipo
quedan fuera de ese intervalo. Omitir la energía elimina los cálculos
directos auxiliares, cuyos campos figuran como `nan`.

## N=20.000 · tiempos y escalado interno

La mediana de Python secuencial fue **79.168 s**. Para cada backend paralelo
el speedup interno es `S(P) = T(1) / T(P)` y la eficiencia es
`E(P) = S(P) / P`. El numerador usa el P1 del mismo backend.

| P | MP tiempo (s) | MP S | MP E | MPI tiempo (s) | MPI S | MPI E | OpenMP tiempo (s) | OpenMP S | OpenMP E |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 78.802 | 1.000× | 100% | 75.481 | 1.000× | 100% | 1.575555 | 1.000× | 100% |
| 2 | 41.486 | 1.899× | 94.97% | 218.880 | 0.345× | 17.24% | 0.809716 | 1.946× | 97.29% |
| 4 | 23.902 | 3.297× | 82.42% | 240.336 | 0.314× | 7.85% | 0.426769 | 3.692× | 92.30% |
| 8 | 20.994 | 3.754× | 46.92% | 229.069 | 0.330× | 4.12% | 0.328484 | 4.796× | 59.96% |
| 16 | 23.243 | 3.390× | 21.19% | 117.647 | 0.642× | 4.01% | 0.364054 | 4.328× | 27.05% |

### Sobresuscripción y límites MPI

P=8 ocupa tantos trabajadores como núcleos lógicos hay registrados. P=16
los supera. De P8 a P16, la mediana **subió 10.72% en multiprocessing** y
**10.83% en OpenMP**. P8 dio el menor tiempo de ambos backends en la
malla probada. OpenMP mantuvo ocho y dieciséis hilos efectivos,
respectivamente. En los dos casos la eficiencia cayó con P16.

En MPI, P16 **redujo 48.64%** la mediana frente a P8, pero siguió siendo
**55.86% más lento que P1**. La eficiencia de P16 fue 4.01%, frente a
4.12% en P8. Los máximos por repetición fueron 228.887–229.296 s en P8
y 116.828–117.671 s en P16. La inversión P8/P16 se observa en las tres
repeticiones de esta campaña. La afinidad solicitada fue la misma,
y P16 activó la sobresuscripción del lanzador. La campaña definitiva
midió tiempos globales y carece del desglose necesario para atribuir
esa diferencia al LET, la migración, el cálculo remoto o la planificación.
El resultado tampoco demuestra escalado favorable al añadir ranks.

## N=200.000 · medida única y crecimiento observado

| Configuración | Tiempo N=20.000 (s) | Tiempo N=200.000 (s) | Cociente de tiempos 200k/20k |
|---|---:|---:|---:|
| MPI P8 | 229.068645 | 19 655.676968 | 85.81× |
| OpenMP P1 | 1.575555 | 23.543761 | 14.94× |
| OpenMP P8 | 0.328484 | 4.904057 | 14.93× |

La fila MPI P8 de N=200.000 equivale a **5 h 27 min 36 s** de integración.
La campaña grande aporta una sola observación por configuración y no
permite estimar dispersión. Carece de referencia MPI P1 equivalente.
OpenMP obtuvo **4.801×** de speedup interno y **60.01%** de eficiencia a P8
en N=200.000, muy cerca del cociente observado a N=20.000. Al multiplicar
N por diez, los tiempos crecieron cerca de 15× en OpenMP y 85.81× en MPI P8.
Son cocientes entre dos tamaños, insuficientes para inferir una ley de
complejidad. No se midieron secuencial Python ni multiprocessing en la
campaña grande.

## Resultados esenciales para el informe

| Resultado | N | Cifra para citar |
|---|---:|---|
| Referencia Python secuencial | 20.000 | 79.168 s |
| Mejor punto multiprocessing de la malla, P8 | 20.000 | 20.994 s · 3.754× interno · 46.92% |
| Mejor punto MPI de la malla, P1 | 20.000 | 75.481 s · todos los P>1 fueron más lentos |
| Mejor punto OpenMP de la malla, P8 | 20.000 | 0.328484 s · 4.796× interno · 59.96% |
| OpenMP P8 frente a OpenMP P1 | 200.000 | 4.904057 frente a 23.543761 s · 4.801×, una repetición |
| MPI P8 | 200.000 | 19 655.676968 s · una repetición |

Como comparación **entre implementaciones**, Python secuencial tardó
241.01 veces lo que OpenMP P8 en N=20.000. Esa razón combina lenguaje,
implementación, número de trabajadores y alcance del cronómetro.
El speedup paralelo de OpenMP en ese caso es 4.796×. La curva histórica
de Python/MP de [fuerzas aisladas](informe_benchmarks_barnes_hut.md) cubre
20.000–200.000. Los [CSV históricos C/OpenMP](../benchmarks/results/c_openmp_scaling/)
miden integraciones de diez pasos con dt=0.01. Ambas series son evidencia
complementaria con su propio protocolo.

La [validación física](validacion.md) documenta las comparaciones con
fuerza directa, la conservación de energía y la validación cruzada por ID.
El [cierre adversarial](adversarial_summary.md) distingue los perfiles
físicos del piloto de rendimiento y explica los controles de bloque 128,
`count` y `static`. El [A/B del kernel remoto](adversarial_performance.md#kernel-remoto-mpi-comparación-ab-y-adopción)
en N=1024 y P=2 respaldó la adopción de `precomputed` con reducciones
globales de 11.50–15.41% y contadores remotos iguales en doce pares
instrumentados. Esa evidencia corresponde a su campaña y tamaño.
Los tiempos definitivos MPI ya usan `precomputed`.

## Trazabilidad y reproducción

| N | Artefactos | Commit registrado | SHA-256 de `uniform.txt` |
|---:|---|---|---|
| 20.000 | [campaign.gyv4u8g7](../benchmarks/results/final_cpu/campaign.gyv4u8g7/) | `6245ffd5d9da903a0e39c24f24f1574e51da0821` | `8f12d3c8c1bd612ac15554b53b25b077d02ca2bf87cc4dff1b86069e34ffa766` |
| 200.000 | [large.u5wm9at6](../benchmarks/results/final_cpu/large.u5wm9at6/) | `891b6eca3542504cbac16b7086b32d957b537faa` | `007e05edf31d5b277750787fbc60f6e98a75cda3787f10e068fba6d1ae471de4` |

Ambas campañas guardaron un `source.patch` vacío. Entre los commits, el
cambio dentro del código de ejecución CPU revisado corresponde al
orquestador. Cada carpeta conserva `commands.sh` con las invocaciones
efectivas, el log, los parámetros, los CSV y el archivo de entrada. Para
reproducir desde la raíz, selecciona un Python con mpi4py compatible con
Open MPI y usa el commit de la campaña correspondiente. Los comandos
archivados contienen rutas locales de la máquina de medición.

```bash
export MPI_PYTHON=python3
export MPIEXEC=mpirun
export BH_CC=gcc-16

bash benchmarks/run_final_cpu.sh          # N=20.000
bash benchmarks/run_final_cpu.sh --large  # N=200.000
```

Se recalcularon las medianas MPI a partir de los máximos de los CSV raw,
las medianas OpenMP a partir de sus filas por repetición y todos los
speedups y eficiencias a partir de los tiempos nativos. Python ya exporta
medianas por configuración en `python.csv`. Los resultados coinciden con
ambos `integration_summary.csv`. También se verificaron los parámetros,
origen de las entradas, hashes, cobertura de ranks y repeticiones,
conteos globales MPI y equipos efectivos OpenMP.
