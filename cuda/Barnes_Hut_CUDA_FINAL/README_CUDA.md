
# Barnes-Hut CUDA — Proyecto final

## Entorno experimental

- Google Colab
- NVIDIA L4
- CUDA 13.0
- Arquitectura sm_89
- Precisión FP64

## Versión seleccionada

simulation_production_v1

## Compilación

nvcc -O3 -std=c++17 -arch=sm_89 -lineinfo src/simulation_production_v1.cu -o bin/simulation_production_v1

## Formato de entrada

N filas y siete columnas:

x y z vx vy vz mass

## Ejecución

./bin/simulation_production_v1 data/particles_256.txt results/demo_final.txt 100 0.0025 0.5 0.01 1.0 32

## Argumentos

1. Archivo de entrada
2. Archivo de salida
3. Número de pasos
4. Paso temporal
5. Theta
6. Epsilon
7. Constante gravitacional
8. Hilos por bloque

## Arquitectura

- Construcción del octree en CPU
- Ordenamiento Morton en GPU
- Octree aplanado
- Recorrido iterativo CUDA
- Integración Leapfrog KDK

## Resultados finales

results/final_cuda/cuda_final_raw.csv
results/final_cuda/cuda_final_summary.csv
results/final_cuda/cuda_final_benchmark.png
results/final_cuda/metadata.json

## Variantes experimentales

- simulation_baseline
- simulation_stackless
- simulation_production
- simulation_target_order
- simulation_energy

## Validación

- Comparación contra fuerza directa
- Validación temporal CPU/GPU
- Conservación energética
- Distribuciones adversariales
- Compute Sanitizer

## Limitaciones

La construcción del octree permanece en CPU.
No se implementó Production v2.
La comparación entre backends requiere
condiciones experimentales equivalentes.
