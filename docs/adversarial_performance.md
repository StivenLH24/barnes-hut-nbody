# Rendimiento y balance CPU sobre distribuciones adversariales

En el piloto global con N=1024, multiprocessing y OpenMP redujeron el tiempo de integración al pasar de uno a dos trabajadores en las cuatro distribuciones. MPI tardó más con dos ranks en los cuatro casos. Su diagnóstico muestra que la **evaluación remota en CPU** ocupa más tiempo que el recorrido local o el intercambio de registros LET. La primera intervención de la tarea 4.4 debe centrarse en comprobar qué trabajo remoto puede evitarse sin cambiar la validez numérica.

## Metodología y trazabilidad

Las cuatro campañas usaron `uniform`, `colliding_clusters`, `concentrated` y `asymmetric`, N=1024, semilla de generación 1729 y archivos externos de siete columnas. Se verificaron `G=1`, `theta=0.5` y `epsilon=0.01`. Las cargas de integración usaron `dt=0.00125` y dos pasos. Las cargas de fuerzas MPI corresponden a una sola evaluación y carecen de parámetros temporales de integración. Los CSV registran origen `file` y semilla vacía. La semilla corresponde a la generación del archivo.

| Campaña | Directorio bajo `benchmarks/results/adversarial_performance/` | Cobertura comprobada | Commit registrado |
|---|---|---|---|
| Global sin diagnóstico | `pilot.worPy6SC` | 28 configuraciones, 84 integraciones, 28 CSV y 80 filas | `2437d83` |
| Multiprocessing instrumentado | `multiprocessing_balance.OCG0J9a3` | 4 configuraciones con P=2, 12 integraciones instrumentadas y 12 referencias secuenciales, 36 evaluaciones y 72 filas de worker, 8 CSV | `7b0de48` |
| MPI instrumentado | `mpi_balance.YRyux7X5` | 8 configuraciones de fuerzas y 8 de Leapfrog, una repetición por configuración, 32 CSV y 80 filas | `2004405` |
| OpenMP instrumentado | `openmp_balance.UgZyaR5b` | 12 configuraciones, 36 integraciones, 144 evaluaciones, 288 filas de hilo, 24 CSV | `977bd26` |

Se recalcularon los hashes a partir de los bytes de las 16 copias, y se contrastaron con los manifiestos y con `state_sha256` de los diagnósticos MPI. Todos coinciden por distribución. Los cuatro ZIP pasaron la comprobación de integridad y coinciden byte a byte con sus directorios, tras normalizar los prefijos de ruta de los ZIP de multiprocessing y MPI. Se comprobó la cobertura de configuraciones de los CSV, el número de repeticiones, los conteos de objetivos y los máximos y medias de los resúmenes MPI usados abajo.

| Distribución | SHA-256 |
|---|---|
| uniform | `8259894b8d8df8d2930839e78abbad21c2ec67fd0daa1013d0bc8c15e2250ca9` |
| colliding_clusters | `9a92f331de89b88e464e5d152ccfc526612192e0a1d4ace6a822b43ae1a405fd` |
| concentrated | `55ab932fcbb83500ca8f4ac54e6dbf26f461281ac80b95aadc05a389cebedfb7` |
| asymmetric | `836d5c7b35ae842441b70f8a3ae34a8e57412dcbb107174cca93b42b9d58dd19` |

Los metadatos disponibles identifican macOS arm64 y Apple M1 con ocho núcleos físicos y lógicos. El piloto registra Python 3.13.18, Open MPI 5.0.11 y GCC 16.2.0. OpenMP instrumentado registra el mismo GCC y Python 3.15.2 para orquestación. Los dos diagnósticos por proceso conservan instantáneas de Git y parámetros en los CSV. Sus directorios carecen de un registro de comandos y entorno equivalente al de los dos ejecutores Bash. Las instantáneas de las cuatro campañas registran cambios en el árbol de trabajo, por lo que el commit identifica la base y no reconstruye por sí solo el código ejecutado.

## Indicadores

- **Tiempo global `T(P)`.** Mediana de integración para P trabajadores. En Python se usa `integration_total_median_seconds`; en MPI, la mediana de los máximos `rank_seconds` por repetición; en OpenMP, la mediana de `integration_seconds`.
- **Speedup interno `S(P) = T(1)/T(P)`.** El numerador usa el mismo backend, distribución y carga. **Eficiencia paralela `E(P) = S(P)/P`.** La referencia secuencial Python del CSV de multiprocessing también permite calcular una razón distinta, `T(sequential)/T(multiprocessing,P)`.
- **Balance `B = media(carga por trabajador)/máximo(carga por trabajador)`.** Se calcula dentro de la misma evaluación o paso con los trabajadores efectivos, incluidos los de carga cero. Cuando el máximo es cero, B queda sin definir. Se aplica por separado a objetivos y a tiempos de trabajo. Un B alto indica reparto parejo para esa métrica y puede coexistir con una eficiencia paralela baja.
- **Dispersión OpenMP.** Desviación estándar muestral y rango mínimo–máximo de tres repeticiones. En las tablas por hilo, se reporta la mediana de B sobre las evaluaciones indicadas.

## Piloto global sin diagnóstico

Los tiempos siguientes están en **ms**. Multiprocessing usó bloques de 128; MPI, partición `count` y cero warmups; OpenMP, `static`. Python mide la llamada del integrador e incluye el ciclo de vida del pool en multiprocessing. MPI incluye distribución inicial, migración y comunicación dentro de la llamada. La energía y las fases iniciales auxiliares de C se miden fuera de `integration_seconds`.

| Distribución | Sec. Python | MP P=1 | MP P=2 | MPI P=1 | MPI P=2 | OMP P=1 | OMP P=2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| uniform | 2476.55 | 2552.77 | 1409.20 | 2512.66 | 3116.11 | 52.000 | 27.083 |
| colliding_clusters | 2607.40 | 2731.00 | 1493.16 | 2711.96 | 3241.51 | 117.751 | 64.636 |
| concentrated | 3232.49 | 3338.07 | 1877.23 | 3073.84 | 3249.17 | 67.171 | 34.885 |
| asymmetric | 3066.97 | 3072.34 | 1685.54 | 2986.00 | 3304.84 | 134.303 | 71.765 |

| Distribución | MP S(2) / E(2) | MPI S(2) / E(2) | OMP S(2) / E(2) | Sec. Python / MP P=2 | Sec. Python / OMP P=2 |
|---|---:|---:|---:|---:|---:|
| uniform | 1.811 / 90.57% | 0.806 / 40.32% | 1.920 / 96.00% | 1.757 | 91.443 |
| colliding_clusters | 1.829 / 91.45% | 0.837 / 41.83% | 1.822 / 91.09% | 1.746 | 40.340 |
| concentrated | 1.778 / 88.91% | 0.946 / 47.30% | 1.926 / 96.28% | 1.722 | 92.661 |
| asymmetric | 1.823 / 91.14% | 0.904 / 45.18% | 1.871 / 93.57% | 1.820 | 42.736 |

Las dos últimas columnas son razones descriptivas con referencia secuencial Python. La última compara implementaciones y lenguajes con alcances temporales distintos y no mide la aceleración de OpenMP por añadir un hilo. Para eso se usa la columna OMP S(2). La distribución que más tarda también depende del backend: `concentrated` en Python y `asymmetric` en OpenMP y MPI P=2.

## Multiprocessing instrumentado

P=2, bloque 128 y tres repeticiones. Las nueve evaluaciones de fuerzas por distribución incluyen 0, 1 y 2 de cada integración. En **todas** las evaluaciones, cada proceso terminó cuatro bloques, 512 objetivos y una reconstrucción privada. Son 18 reconstrucciones por distribución. Se conservaron los mismos dos PID durante las tres evaluaciones de cada integración. La tabla da la media en ms de las 18 observaciones por proceso y evaluación, y B se calcula emparejando los dos procesos de cada evaluación.

| Distribución | Árbol, ms | Fuerzas, ms | Trabajo, ms | B objetivos | B temporal mediana / mínimo | Integración instrumentada, mediana ms |
|---|---:|---:|---:|---:|---:|---:|
| uniform | 27.303 | 416.085 | 444.046 | 1.000 | 0.991 / 0.983 | 1484.88 |
| colliding_clusters | 29.221 | 427.650 | 457.558 | 1.000 | 0.990 / 0.980 | 1495.64 |
| concentrated | 28.332 | 512.494 | 541.528 | 1.000 | 0.988 / 0.982 | 1773.52 |
| asymmetric | 30.105 | 528.240 | 559.073 | 1.000 | 0.989 / 0.983 | 1890.16 |

`work_seconds` ya contiene construcción, fuerzas, preparación y escritura en memoria compartida. Excluye espera en cola y entrega de resultados al padre. Las fuerzas representan el 93.7–94.5% del trabajo medio registrado por proceso. La construcción privada, aunque se repite en ambos procesos, representa alrededor del 5–6%. El bloque 128 repartió bien los objetivos y el tiempo en este piloto. Las diferencias entre el CSV instrumentado y el global histórico incluyen variación entre corridas, por lo que su diferencia no estima el coste de instrumentación.

## MPI instrumentado

Se usó una repetición por combinación de distribución y P. En fuerzas se registró `remote_method=tree`; en Leapfrog, `count` solicitado y efectivo. A P=2 cada rank conservó 512 objetivos por evaluación. A P=1 hubo cero evaluaciones de fuerza remotas. El máximo por rank del diagnóstico independiente de fuerzas pasó de **806.8–968.0 ms** con P=1 a **1088.3–1188.0 ms** con P=2.

En la tabla siguiente, los tiempos son medias por rank sobre las tres evaluaciones Leapfrog de P=2. Se muestra cada rank por separado. Los conteos de evaluaciones remotas, registros LET y KiB enviados son **sumas de ambos ranks por evaluación**, promediadas sobre las tres evaluaciones. Se cuenta el envío una vez. El total recibido coincide.

| Distribución | Recorrido local R0 / R1, ms | Evaluación remota R0 / R1, ms | Evaluaciones remotas | Registros LET | LET enviado, KiB | Intercambio LET, ms por rank |
|---|---:|---:|---:|---:|---:|---:|
| uniform | 284.43 / 276.12 | 825.59 / 599.29 | 433323 | 852.00 | 73.22 | 0.349 |
| colliding_clusters | 251.09 / 236.54 | 771.38 / 678.11 | 452437 | 902.00 | 77.52 | 0.391 |
| concentrated | 326.17 / 309.90 | 817.90 / 601.55 | 436907 | 867.33 | 74.54 | 0.369 |
| asymmetric | 297.08 / 303.89 | 834.96 / 716.88 | 478037 | 946.67 | 81.35 | 0.365 |

| Distribución | B local medio | B remoto medio | Migración media por rank y paso KDK, ms | Máximo por rank de la suma de tiempos de pasos 0–2, P=1 / P=2, ms |
|---|---:|---:|---:|---:|
| uniform | 0.985 | 0.863 | 22.89 | 2544.68 / 3509.19 |
| colliding_clusters | 0.971 | 0.940 | 23.12 | 2508.72 / 3244.84 |
| concentrated | 0.975 | 0.868 | 22.97 | 2965.28 / 3611.03 |
| asymmetric | 0.989 | 0.929 | 22.86 | 2930.09 / 3575.96 |

Para cada distribución, los dos intercambios durante los dos pasos KDK contabilizaron 4096 registros de estado enviados y 256 KiB de carga total **incluidos los envíos al propio rank**. Los destinos cruzados sumaron 25.75 KiB. Se calculó ese subtotal con los campos por destino. Los registros son transferencias contabilizadas en los intercambios, no partículas únicas que cambiaron de dueño. La migración total contiene ordenamientos, preparación e intercambio. Los tiempos anidados de comunicación y las subfases LET quedan excluidos de cualquier suma que ya incluya su fase contenedora.

En P=2, la evaluación remota representa aproximadamente 69–75% de la suma del tiempo de recorrido local y evaluación remota. Construir el árbol remoto tomó 8.10–9.14 ms y construir el plan tomó 0.79–0.88 ms de media por rank y evaluación. El intercambio LET bloqueante, medido por separado, tomó 0.35–0.39 ms de media por rank y evaluación. La coordinación instrumentada de errores registró 55.66–120.88 ms por rank y evaluación. Esa coordinación y el intercambio pueden incluir espera por llegada desigual. Los tiempos totales de paso casi iguales entre ranks reflejan la sincronización del flujo y no prueban que el trabajo remoto se reparta por igual.

## OpenMP instrumentado

Dos hilos efectivos en las 144 evaluaciones de la campaña. Cada evaluación cubrió 1024 objetivos y tuvo dos filas. La dispersión corresponde a las **tres integraciones instrumentadas** por configuración. El rango de objetivos incluye todas las evaluaciones. B temporal usa las tres evaluaciones de integración por repetición. La evaluación independiente `benchmark_initial` se resume aparte.

| Distribución | Política | Integración mediana [mín.–máx.], ms | Desv. muestral, ms | Objetivos/hilo mín.–máx. | B temporal integración mediana / mín. | B temporal inicial mediana |
|---|---|---:|---:|---:|---:|---:|
| uniform | static | 28.524 [27.975–34.305] | 3.507 | 512–512 | 0.995 / 0.964 | 0.989 |
| uniform | dynamic | 30.448 [29.164–31.583] | 1.210 | 500–524 | 0.999 / 0.998 | 1.000 |
| uniform | guided | 27.090 [27.079–27.809] | 0.418 | 509–515 | 0.999 / 0.994 | 0.999 |
| colliding_clusters | static | 61.236 [61.156–61.801] | 0.352 | 512–512 | 0.994 / 0.991 | 0.994 |
| colliding_clusters | dynamic | 61.221 [61.048–61.489] | 0.222 | 506–518 | 1.000 / 0.999 | 1.000 |
| colliding_clusters | guided | 62.771 [61.631–63.256] | 0.834 | 509–515 | 0.997 / 0.991 | 0.999 |
| concentrated | static | 35.658 [35.426–36.069] | 0.326 | 512–512 | 0.996 / 0.991 | 0.998 |
| concentrated | dynamic | 35.665 [35.371–35.815] | 0.226 | 509–515 | 0.999 / 0.999 | 0.999 |
| concentrated | guided | 34.862 [34.848–35.468] | 0.354 | 512–512 | 0.996 / 0.992 | 0.997 |
| asymmetric | static | 71.961 [71.666–73.509] | 0.990 | 512–512 | 0.996 / 0.992 | 0.996 |
| asymmetric | dynamic | 71.788 [71.308–73.002] | 0.873 | 507–517 | 1.000 / 1.000 | 1.000 |
| asymmetric | guided | 70.425 [70.402–70.563] | 0.087 | 493–531 | 1.000 / 0.999 | 1.000 |

`work_seconds` comprende planificación y trabajo dentro del bucle, excluye la espera en la unión de la región y se solapa entre hilos. `integration_seconds` contiene el coste de instrumentar. `guided` obtuvo la menor mediana en tres distribuciones. En `colliding_clusters`, las medianas de `static` y `dynamic` difieren en 0.015 ms y sus rangos se solapan. El buen balance temporal de `dynamic` no implicó el menor tiempo global, como muestra `uniform`. Los valores mostrados como 1.000 están redondeados a tres decimales.

## Decisiones para la tarea 4.4

1. **Priorizar el trabajo remoto MPI.** Comparar variantes que reduzcan el número o coste de las evaluaciones remotas, midiendo el total extremo a extremo, el recorrido local, las evaluaciones remotas y su balance. Conservar `count` como control y volver a verificar IDs y error de fuerzas. El tiempo de intercambio LET y el volumen observado en esta máquina no justifican empezar por un rediseño de transporte o compresión.
2. **Medir antes de adoptar un particionado ponderado.** El reparto de 512/512 coexistió con un B remoto de 0.863–0.940. Eso justifica contrastar `count` con los modos ponderados existentes como hipótesis experimental. Esta campaña carece de datos para afirmar que el ahorro compensaría migración, planificación o cambios en geometría.
3. **Conservar bloque 128 en multiprocessing para el piloto.** El reparto fue exacto y el tiempo por proceso estuvo cerca del equilibrio. Si se amplía la matriz, medir separadamente el coste de fuerza, reconstrucción y transporte para decidir si conviene variar bloques o reutilizar más estructura. El coste observado de las reconstrucciones es secundario frente al recorrido.
4. **Conservar `static` como referencia y repetir `guided` como candidato OpenMP.** La mejora observada merece una prueba alternando el orden de las políticas, con ejecuciones repetidas y una segunda serie sin diagnóstico. El balance actual no justifica cambiar el tamaño de chunk ni instrumentar las tareas individuales del árbol.

Es un piloto de un tamaño, una semilla, dos pasos y hasta dos trabajadores en un equipo. MPI instrumentado tiene una sola repetición por configuración. Las campañas no ofrecen contadores de caché, ancho de banda, divergencia ni esperas de barrera OpenMP. Tampoco aíslan el coste de instrumentación con pares controlados de corridas. Las comparaciones entre tiempos globales e instrumentados sirven para orientar nuevas mediciones, y las conclusiones de escalabilidad quedan pendientes.

## Kernel remoto MPI: comparación A/B y adopción

La campaña `mpi_kernel_ab.glbnqs25` se verificó a partir de sus 208 CSV
nativos y del registro `measurements.csv`. Las cuatro entradas
reutilizadas tienen N=1024 y conservan los SHA-256 del piloto. El commit
medido fue `5ed50dcd3aa873017b50c3f3a5339ef62a798b57`, con el diff de
código medido vacío, Python 3.13.18, mpi4py 4.1.2 y Open MPI 5.0.11 en
macOS arm64. Cada lanzamiento usó dos pasos, una repetición, cero
warmups, `G=1`, `theta=0.5`, `epsilon=0.01`, `dt=0.00125`,
partición `count` y método remoto `tree`.

### A · Integración global sin instrumentación

Las 80 integraciones se agruparon en cinco pares por distribución y P,
con orden AB, BA, AB, BA, AB. A identifica `baseline` y B identifica
`precomputed`. Para cada lanzamiento se verificó que
`median_max_seconds` coincide con el tiempo máximo entre ranks de su
única repetición. La tabla muestra la mediana de los cinco lanzamientos
por kernel. La reducción es `100 × (1 − mediana_precomputed / mediana_baseline)`.
Un valor negativo indica un aumento de tiempo.

| Distribución | P1 baseline (s) | P1 precomputed (s) | Reducción P1 | P2 baseline (s) | P2 precomputed (s) | Reducción P2 | Pares favorables P2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| uniform | 2.612150 | 2.623124 | −0.42% | 3.532562 | 2.988255 | 15.41% | 5/5 |
| colliding_clusters | 2.806468 | 2.865025 | −2.09% | 3.249609 | 2.830930 | 12.88% | 5/5 |
| concentrated | 3.212037 | 3.214778 | −0.09% | 3.556811 | 3.147733 | 11.50% | 5/5 |
| asymmetric | 2.965480 | 2.966394 | −0.03% | 3.290952 | 2.849174 | 13.42% | 5/5 |

Los 20 pares P2 favorecieron a `precomputed`. En P1, sin fuentes
remotas, el mayor aumento entre medianas fue 2.09%. Las reducciones de
la tabla comparan kernels a igual P.

### B · Evaluación remota instrumentada en P2

Las 24 integraciones instrumentadas se agruparon en tres pares por
distribución con orden AB, BA, AB. Se verificaron 72 evaluaciones de
fuerzas (paso inicial y dos pasos KDK) y 144 filas por rank y evaluación.
Los contadores remotos, los registros y bytes LET y la atribución por
propietario coincidieron en los 12 pares al comparar cada rank y paso.

Para cada lanzamiento se promedian las tres medias entre ranks de la
fase `remote_interaction_evaluation`. La tabla toma la mediana de esos
tres lanzamientos por kernel, con la misma fórmula de reducción de A.
La preparación del plan usa la misma agregación.

| Distribución | Evaluación baseline (ms) | Evaluación precomputed (ms) | Reducción evaluación | Preparación baseline (ms) | Preparación precomputed (ms) |
|---|---:|---:|---:|---:|---:|
| uniform | 816.298 | 581.400 | 28.78% | 0.906 | 0.824 |
| colliding_clusters | 913.527 | 748.064 | 18.11% | 1.327 | 1.034 |
| concentrated | 808.778 | 627.960 | 22.36% | 0.837 | 0.890 |
| asymmetric | 823.153 | 691.040 | 16.05% | 0.913 | 0.943 |

La reducción global en las cuatro distribuciones P2, la regresión
máxima de 2.09% en P1 y la igualdad de contadores satisfacen los criterios
de adopción. `precomputed` pasa a ser el valor predeterminado para
`tree`. `baseline` sigue disponible y se utiliza por defecto con
`flat` y `tree_reference`. La mejora está validada para N=1024 y P=2,
con estas entradas y este entorno. La escalabilidad con N o P mayores
queda pendiente. Los comandos de reproducción están en
[Comandos MPI](benchmarks.md#comparación-ab-del-kernel-remoto-mpi).
