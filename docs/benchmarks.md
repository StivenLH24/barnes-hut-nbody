# Benchmarks Barnes-Hut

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

También se puede medir una sola carga con `--workload accelerations` o `--workload integration`. Los tamaños de una batería normal deben estar entre 20 000 y 200 000; solo el modo rápido usa un tamaño menor.

## Qué se mide

Para aceleraciones, la fila secuencial mide construcción del Octree más recorrido Barnes-Hut; el CSV también separa ambas fases. En multiprocessing, la medición end-to-end suma creación del pool y segmentos compartidos, cálculo (`compute`, que incluye la copia de posiciones/masas, construcción local del árbol por worker y recorrido) y cierre del pool. El CSV informa las medianas de esas fases por separado además del total. Las fases se toman en la misma ejecución de cada repetición. El tiempo de cálculo secuencial es solo recorrido; el paralelo incluye la construcción local de árboles, de modo que el total end-to-end es la comparación principal.

Para integración, se mide la llamada completa del integrador KDK. Incluye creación y cierre del pool en multiprocessing; la interfaz actual no expone tiempos separados para cada aceleración o paso del integrador, así que no se atribuyen esas fases internamente.

Cada fila CSV resume una configuración y contiene número de partículas, carga, implementación, procesos, bloque, parámetros, repeticiones, mediana, desviación estándar muestral, speedup y eficiencia. Con una sola repetición la desviación estándar queda vacía porque no es estimable. El resumen de consola muestra las métricas principales.

## Interpretación y reproducción

El speedup se calcula como mediana secuencial dividida por la mediana de la configuración medida. La eficiencia paralela es `speedup / procesos`. La fila secuencial tiene speedup 1 y eficiencia vacía. Un valor alto de speedup no se presupone; el CSV contiene el resultado observado.

La generación usa `random.Random(seed)`, coordenadas uniformes en `[0, 1)`, velocidad inicial cero y masa `1/N`. Cada implementación recibe los mismos datos para un tamaño. La semilla, parámetros y número de pasos se guardan en el CSV. Para reproducir una corrida se deben conservar los mismos argumentos, versión de Python, hardware, estado de carga del sistema y ruta de salida.

El tiempo de cálculo paralelo incluye el árbol local reconstruido por cada worker en cada evaluación de aceleración. El tiempo de inicialización mide la llamada que crea el pool y los segmentos; el pool puede terminar de iniciar algunos workers al comenzar el primer cálculo, por lo que ese tiempo residual queda en la fase de cálculo. El cierre se informa aparte. El benchmark usa el ejecutor interno estable durante esta etapa para aislar dichas fases y excluye la validación de argumentos de la API pública. Los tiempos de integración sí usan las APIs públicas completas.

No se incluyen warmups independientes ni control de frecuencia/temperatura del equipo. Ejecutar procesos de benchmark puede competir por CPU con otras tareas. No se debe concluir que multiprocessing acelera el caso general a partir de una corrida rápida o de una sola máquina.
