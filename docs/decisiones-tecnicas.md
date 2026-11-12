# Decisiones técnicas

Este documento registra las decisiones de diseño y sus justificaciones. Las decisiones pendientes se mantienen explícitas hasta ser verificadas.

## Decisiones iniciales

| Tema | Decisión inicial | Justificación |
|---|---|---|
| Plataforma principal | macOS Apple Silicon | Desarrollo local en el Mac. |
| GPU | CUDA en Google Colab | CUDA requiere GPU NVIDIA; la GPU integrada Apple Silicon no es compatible. |
| Paralelismo en C | pthreads | Permitido por el enunciado; permite controlar creación, sincronización y reparto de trabajo. |
| MPI | OpenMPI | Entorno MPI local propuesto para macOS. |
| Python | Entorno virtual independiente | Aísla dependencias del sistema. Se evaluará Python 3.13 por compatibilidad del ecosistema. |

## Parámetros pendientes

- Parámetro de apertura `theta`.
- Suavizado gravitacional `epsilon`.
- Paso temporal `dt` e integración leapfrog.
- Tolerancias para error relativo y conservación de energía.
- Lenguaje para la versión MPI, pendiente de consultar al docente.

## Criterios de validación

1. Comparar fuerzas Barnes-Hut con la suma directa O(N²) en conjuntos pequeños.
2. Medir error relativo para los valores de `theta` evaluados.
3. Comprobar energía total durante la integración.
4. Usar condiciones iniciales y parámetros equivalentes entre versiones.
5. Registrar tiempos por fase y configuración de hardware.
