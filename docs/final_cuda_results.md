# Resultados definitivos CUDA de Barnes–Hut

## Entorno y arquitectura

La campaña se ejecutó en Google Colab con NVIDIA L4 (23.034 MiB visibles),
Linux x86_64, driver 580.82.07 y CUDA Toolkit 13.0 (nvcc V13.0.88).
El ejecutable seleccionado es `simulation_production_v1`, FP64,
`sm_89`, Morton y 32 hilos por bloque.
[Metadatos originales](../cuda/Barnes_Hut_CUDA_FINAL/results/final_cuda/metadata.json)

Cada evaluación genera claves Morton en GPU y ordena de forma estable
partículas e IDs con Thrust. La CPU construye el octree y transfiere sus
nodos aplanados a la GPU. Un hilo por objetivo recorre el árbol de forma
iterativa con una pila local. Leapfrog KDK actualiza el estado en GPU.
El programa conserva los IDs y escribe el estado final en orden original.
Los 100 pasos registraron 101 evaluaciones de fuerzas por corrida.
[Código definitivo](../cuda/Barnes_Hut_CUDA_FINAL/src/simulation_production_v1.cu)

## Campaña uniforme

N=20.000, 50.000, 100.000 y 200.000, semilla 1729, G=1, θ=0.5, ε=0.01,
dt=0.0025, 100 pasos y tres repeticiones por tamaño. Se recalcularon
las medianas, desviaciones estándar muestrales, extremos y medianas de
fase de los 12 registros. Las cifras coinciden con el resumen original.
[CSV raw](../cuda/Barnes_Hut_CUDA_FINAL/results/final_cuda/cuda_final_raw.csv)
· [Resumen](../cuda/Barnes_Hut_CUDA_FINAL/results/final_cuda/cuda_final_summary.csv)
· [Gráfica](../cuda/Barnes_Hut_CUDA_FINAL/results/final_cuda/cuda_final_benchmark.png)

| N | Total interno mediano (ms) | Desv. muestral (ms) | Mín.–máx. (ms) | Pared mediana (ms) |
|---:|---:|---:|---:|---:|
| 20.000 | 718.311 | 1.305 | 716.544–719.090 | 1050.917 |
| 50.000 | 1857.659 | 8.090 | 1844.497–1859.229 | 2374.069 |
| 100.000 | 3687.226 | 1.874 | 3684.382–3687.919 | 4510.423 |
| 200.000 | 7366.635 | 10.935 | 7365.901–7385.198 | 8808.871 |

`Total ms` es el reloj interno de host desde la preparación de buffers
hasta la reconstrucción y comprobación del estado final, antes de escribirlo.
`wall_ms` conserva la medida de pared archivada para el proceso. Los
eventos CUDA miden ordenamiento, recorrido y actualizaciones KDK. Límites,
construcción en CPU, transferencias y diagnóstico usan relojes de host.
La columna `Integration ms` mide solo los kernels de actualización KDK.
La duración completa se toma de `Total ms`.

| N | Límites | Morton | Árbol CPU | Recorrido | KDK | Transferencias | Diagnóstico | Residual |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20.000 | 17.827 | 52.583 | 136.294 | 371.425 | 2.251 | 111.605 | 13.917 | 12.409 |
| 50.000 | 50.346 | 79.490 | 344.274 | 1059.220 | 3.697 | 260.330 | 45.047 | 15.254 |
| 100.000 | 109.585 | 111.079 | 699.382 | 2113.631 | 5.643 | 516.896 | 111.068 | 19.940 |
| 200.000 | 234.889 | 173.683 | 1382.621 | 4288.005 | 9.382 | 1023.935 | 236.160 | 17.960 |

Todas las fases están en ms y son medianas independientes. El residual es
el total mediano menos la suma de esas medianas. El recorrido representa
51,71–58,21% del total bajo esa misma agregación. El árbol en CPU y las
transferencias forman parte del coste del diseño híbrido. Tres repeticiones
en una L4 y una distribución caracterizan este entorno.

## Selección de variante

- **Morton.** Ordena objetivos próximos en memoria y mantiene la
  correspondencia partícula–ID durante el ordenamiento. Su coste aparece
  separado en la campaña definitiva. El paquete carece de un A/B que
  aísle Morton, de modo que la mejora por localidad queda como motivación
  de diseño.
- **Bloque 32.** En el ajuste de diez pasos de la variante `production`,
  32 obtuvo la menor mediana total entre 32, 64, 128, 256 y 512 hilos en
  N=20.000 y N=200.000 (80.398 y 813.782 ms). La campaña final conservó
  esa configuración. [Ajuste por bloque](../cuda/Barnes_Hut_CUDA_FINAL/results/block_tuning_summary.csv)
- **Production v1.** Conserva el recorrido iterativo con pila y la
  comprobación de errores del recorrido, con contadores detallados
  desactivados (−1 en los campos correspondientes). En el A/B histórico,
  `stackless` redujo ligeramente el tiempo de recorrido, pero su
  tiempo total aumentó 6,93–8,16%, con mayores tiempos de construcción.
  Es evidencia para conservar la ruta con pila y pertenece al piloto,
  con su propio protocolo. [A/B stackless](../cuda/Barnes_Hut_CUDA_FINAL/results/stackless_ab_summary.csv)

## Evidencia de validación y pendientes

- **Fuerza directa.** En N=256, el barrido guardado registra error relativo
  L2 de 6,32e−16 para θ=0 y 0,57856% para θ=0.5.
  [Barrido de θ](../cuda/Barnes_Hut_CUDA_FINAL/results/theta_sweep_n256.csv)
- **Trayectorias y casos extremos.** La validación exacta CPU/GPU registra
  coincidencia cercana al redondeo en pasos tempranos. El caso de 100 pasos
  con dt=0.01 figura como fallido, con errores relativos de posición y
  velocidad de 1,66e−4 y 1,87e−3. El refinamiento a dt=0.0025 y T=1
  registró 1,40e−12 y 3,36e−11 en el caso N=64. La comparación archivada
  de Production registra igualdad de estado en diez configuraciones
  y diez casos extremos aprobados. Esos registros carecen de un hash que
  los vincule al ejecutable final v1.
  [Integración exacta](../cuda/Barnes_Hut_CUDA_FINAL/results/integration_exact_validation.csv)
  · [Refinamiento](../cuda/Barnes_Hut_CUDA_FINAL/results/temporal_convergence_n64.csv)
  · [Production](../cuda/Barnes_Hut_CUDA_FINAL/results/production_validation.csv)
  · [Casos extremos](../cuda/Barnes_Hut_CUDA_FINAL/results/production_extreme.csv)
- **Energía.** En N=256, dt=0.0025 y T=1, la deriva máxima muestreada fue
  0,05583% con θ=0 y 0,85069% con θ=0.5. El segundo caso terminó en
  0,42383%. Son máximos de las muestras guardadas.
  [Resumen de energía](../cuda/Barnes_Hut_CUDA_FINAL/results/energy_validation_summary.csv)
- **Compute Sanitizer.** Los logs guardados de uniforme y árbol profundo
  muestran cero errores de `memcheck` y cero riesgos de `racecheck`.
  El CSV de Production registra ocho salidas 0 para bloques 32 y 128
  e identifica `simulation_production`. Queda pendiente adjuntar
  evidencia identificada de ambas herramientas para `simulation_production_v1`.
  [Registro Production](../cuda/Barnes_Hut_CUDA_FINAL/results/production_sanitizer.csv)
- **Entrega.** No se localizó un notebook Colab definitivo en el
  repositorio ni en el ZIP. `data/adversarial/` y
  `results/adversarial_validation/` están vacíos. Los casos extremos
  pequeños aportan evidencia separada. Quedan por adjuntar el notebook
  probado y los artefactos de la validación adversarial CUDA.

## Reproducción y comparación homologada

Desde la raíz, en Colab con GPU y CUDA 13.0, el comando nativo para un
tamaño es el siguiente. Para reproducir la serie, sustituye N por cada
tamaño y conserva tres repeticiones con rutas nuevas.

```bash
cd cuda/Barnes_Hut_CUDA_FINAL
mkdir -p bin
nvcc -O3 -std=c++17 -arch=sm_89 -lineinfo src/simulation_production_v1.cu -o bin/simulation_production_v1
out="$(mktemp -d)"
N=20000
./bin/simulation_production_v1 "data/benchmark_uniform_${N}.txt" "$out/state.txt" 100 0.0025 0.5 0.01 1 32
```

El SHA-256 del binario archivado coincide con `metadata.json`
(`61859a3e8e98b475edfac7b0dabe4aed804cd0e0998f7d0318bdf1a850156719`).
Los archivos de entrada coinciden con `input_sha256` en las tres
repeticiones por tamaño. Se conservan los bytes originales porque los
hashes de las entradas CPU de 20.000 y 200.000 son distintos.

| N | SHA-256 de la entrada CUDA |
|---:|---|
| 20.000 | `626037625a48bf2884f12ab51a9bfe93cf29982eacbc56bd14f785f4f89145ff` |
| 50.000 | `5dfe7c8153b96e8248e1de086c5a7c052ad8f602935ee0fac562b25bca1137e2` |
| 100.000 | `5e815b6d24f3f4cfbaef2f8ae9c386299364c685d34e0b329f29438039d649ac` |
| 200.000 | `ff52c7540e42016d8914247eacf0d8eded8e7f59cda3d0ef6d21241b934dfcd6` |

Para incorporar la comparación homologada, guarda un CSV nuevo en
`benchmarks/results/cpu_gpu_homologated/` junto con los registros
originales. Usa exactamente el mismo archivo y SHA-256 en ambos entornos,
y fija N, G, θ, ε, dt, pasos y repeticiones. Registra backend, hardware,
versión de código, trabajadores o tamaño de bloque, intervalo cronometrado
y unidades. Conserva tiempos por repetición y deriva el resumen desde esas
filas. Los [resultados definitivos CPU](final_cpu_results.md) midieron un
paso y la campaña CUDA midió 100. Presenta las dos campañas por separado
hasta contar con mediciones homologadas.
