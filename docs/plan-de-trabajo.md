# Plan de trabajo

## Hito 0 — Preparación del entorno
- [ ] Clonar el repositorio en el Mac.
- [ ] Crear un entorno virtual Python dedicado.
- [ ] Verificar compilación C y herramientas Git.
- [ ] Instalar y verificar OpenMPI.
- [ ] Confirmar acceso a GPU NVIDIA en Google Colab.

## Hito 1 — Referencia secuencial
- [ ] Definir el modelo de partícula y el formato de siete columnas.
- [ ] Generar datos uniformes reproducibles con semilla fija.
- [ ] Implementar fuerza directa como referencia.
- [ ] Diseñar e implementar el octree 3D.
- [ ] Implementar recorrido Barnes-Hut y criterio de apertura.
- [ ] Implementar integración leapfrog.
- [ ] Crear pruebas de precisión y energía.

## Hito 2 — Python multiprocessing
- [ ] Medir versión secuencial.
- [ ] Elegir y justificar estrategia para compartir o reconstruir el árbol.
- [ ] Implementar y validar multiprocessing.

## Hito 3 — MPI
- [ ] Confirmar lenguaje permitido para MPI.
- [ ] Diseñar particionado espacial y comunicación remota.
- [ ] Implementar y validar MPI.

## Hito 4 — C con pthreads
- [ ] Diseñar representación del árbol y sincronización.
- [ ] Implementar construcción paralela o estrategia basada en ordenamiento espacial.
- [ ] Balancear trabajo entre hilos y validar.

## Hito 5 — CUDA
- [ ] Preparar notebook de Google Colab.
- [ ] Aplanar el árbol y ordenar partículas.
- [ ] Implementar recorrido iterativo en GPU.
- [ ] Medir fases con cudaEvent.
- [ ] Ejecutar herramientas de comprobación disponibles.

## Hito 6 — Evaluación y entrega
- [ ] Medir escalabilidad con 1, 2, 4 y 8 procesos/hilos.
- [ ] Analizar comportamiento al superar núcleos físicos.
- [ ] Preparar informe de máximo seis páginas.
- [ ] Preparar escenarios de demostración y diagnóstico.
- [ ] Verificar historial Git y notebook probado.
