# Plan de trabajo y estado

## Hito 0 — Entorno Python/MPI
- [x] Entorno Python virtual local creado.
- [x] Open MPI y mpi4py verificados en macOS Apple Silicon.
- [ ] Añadir manifiesto reproducible de dependencias/versiones.
- [ ] Validar el entorno C y comprobar disponibilidad de GPU CUDA; no se declaran completados.

## Hito 1 — Referencia secuencial
- [x] Implementar fuerza directa, octree 3D y recorrido Barnes–Hut.
- [x] Implementar Leapfrog KDK.
- [x] Añadir pruebas de fuerza, invariantes del árbol, trayectoria y energía en casos pequeños.
- [x] Generar partículas deterministas para comparar implementaciones.

## Hito 2 — Python multiprocessing
- [x] Compartir arreglos numéricos mediante memoria compartida.
- [x] Mantener un pool de procesos y reconstruir el árbol por geometría/paso.
- [x] Probar aceleraciones, KDK, errores de workers y limpieza de recursos.
- [x] Medir secuencial/multiprocessing para aceleraciones en los tamaños versionados.

## Hito 3 — MPI
- [x] Particionar y migrar partículas mediante claves Morton, conservando IDs globales.
- [x] Construir LocalOctree y LET por receptor.
- [x] Intercambiar registros LET con `Alltoallv` y calcular aceleraciones locales.
- [x] Implementar Leapfrog KDK y reconstrucción espacial por paso.
- [x] Probar casos pequeños con P=1,2,4,8.
- [ ] Completar y publicar la campaña principal MPI N=20.000–200.000 con alcance y parámetros uniformes.
- [ ] Validar con distribuciones agrupadas/densas y estudiar límites de escalabilidad.

Los modos Morton `weighted` y `weighted_regularized`, el estimador de costes y sus diagnósticos son experimentales; `count` se conserva como predeterminado.

## Hito 4 — C con pthreads/OpenMP
- [ ] Diseñar e implementar la versión nativa.
- [ ] Validar correctitud, memoria y escalabilidad.

## Hito 5 — CUDA
- [ ] Integrar la implementación desarrollada por el otro integrante cuando esté disponible.
- [ ] Validar fuerzas, integración y rendimiento en un dispositivo CUDA.

## Hito 6 — Evaluación y entrega
- [ ] Ejecutar campañas comparables para las implementaciones disponibles.
- [ ] Analizar speedup, eficiencia, balance de carga y sobresuscripción.
- [ ] Integrar métricas y limitaciones en el informe final.
- [ ] Verificar selección de archivos, documentación e historial antes de publicar.
