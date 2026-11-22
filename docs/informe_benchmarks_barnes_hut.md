---
title: Informe de benchmarks --- Barnes--Hut N-body
---

# Informe de benchmarks

## Alcance

Resultados de las pruebas de **cálculo de aceleraciones** para 20.000,
50.000, 100.000 y 200.000 partículas. Se compara la implementación
secuencial con `multiprocessing` usando 1, 2, 4 y 8 procesos. Cinco
repeticiones por configuración.

## Configuración experimental

  Parámetro                                       Valor
  ------------------ ----------------------------------
  Partículas           20.000, 50.000, 100.000, 200.000
  Procesos                                   1, 2, 4, 8
  Repeticiones                                        5
  Theta (θ)                                         0,5
  Epsilon (ε)                                      0,01
  G                                                   1
  Tamaño de bloque                                  128
  Semilla                                          1729
  Carga                                 `accelerations`

## 1. Resumen comparativo

  --------------------------------------------------------------------------
    Partículas   Secuencial        MP 4        MP 8 Speedup con   Eficiencia
                        (s)    procesos    procesos           8        con 8
                                    (s)         (s)
  ------------ ------------ ----------- ----------- ----------- ------------
        20.000        36,50       10,61        9,51       3,84×       48,0 %

        50.000       107,23       31,65       26,44       4,06×       50,7 %

       100.000       247,86       74,61       59,78       4,15×       51,8 %

       200.000       549,84      160,01      130,08       4,23×       52,8 %
  --------------------------------------------------------------------------

### Lectura general

-   **2 procesos:** eficiencia entre 95,6 % y 96,9 %, con speedup
    cercano a 1,9×.
-   **4 procesos:** speedup entre 3,32× y 3,44× y eficiencia entre 83,0
    % y 86,0 %.
-   **8 procesos:** menor tiempo absoluto, speedup entre 3,84× y 4,23×,
    pero eficiencia entre 48,0 % y 52,8 %.

Las eficiencias ligeramente superiores al 100 % en algunas ejecuciones
de un proceso reflejan diferencias pequeñas de medición entre la
ejecución secuencial y la variante `multiprocessing`; no representan
escalamiento físico superior al ideal.

## 2. Resultados por tamaño

### 2.1. 20.000 partículas

Tiempo secuencial mediano: **36,50 s**.

    Procesos   Mediana (s)   Desv. estándar (s)   Speedup   Eficiencia
  ---------- ------------- -------------------- --------- ------------
           1         36,16                 0,45     1,01×      100,9 %
           2         18,93                 0,29     1,93×       96,4 %
           4         10,61                 0,35     3,44×       86,0 %
           8          9,51                 0,33     3,84×       48,0 %

**Interpretación:** Con un proceso, el resultado es prácticamente igual
al secuencial. Dos procesos reducen el tiempo aproximadamente a la mitad
y mantienen una eficiencia alta. Cuatro procesos alcanzan 3,44× de
speedup y 86,0 % de eficiencia. Ocho procesos consiguen el menor tiempo
(9,51 s), pero frente a cuatro procesos la mejora temporal es solo de
aproximadamente 10,4 %, lo que muestra rendimientos decrecientes.

### 2.2. 50.000 partículas

Tiempo secuencial mediano: **107,23 s**.

    Procesos   Mediana (s)   Desv. estándar (s)   Speedup   Eficiencia
  ---------- ------------- -------------------- --------- ------------
           1        107,16                 1,06     1,00×      100,1 %
           2         56,09                 0,21     1,91×       95,6 %
           4         31,65                 0,80     3,39×       84,7 %
           8         26,44                 0,39     4,06×       50,7 %

**Interpretación:** Un proceso reproduce prácticamente el tiempo
secuencial. Dos procesos reducen el tiempo aproximadamente 47,7 %.
Cuatro procesos alcanzan 3,39× de speedup y 84,7 % de eficiencia. Ocho
procesos obtienen el menor tiempo (26,44 s); frente a cuatro procesos,
la mejora temporal es aproximadamente 16,5 %, con una caída de
eficiencia al 50,7 %.

### 2.3. 100.000 partículas

Tiempo secuencial mediano: **247,86 s**.

    Procesos   Mediana (s)   Desv. estándar (s)   Speedup   Eficiencia
  ---------- ------------- -------------------- --------- ------------
           1        246,50                 2,03     1,01×      100,6 %
           2        128,24                 2,68     1,93×       96,6 %
           4         74,61                 3,58     3,32×       83,0 %
           8         59,78                 2,48     4,15×       51,8 %

**Interpretación:** Dos procesos reducen el tiempo aproximadamente 48,2
%, con eficiencia de 96,6 %. Cuatro procesos alcanzan 3,32× de speedup y
83,0 % de eficiencia. Ocho procesos obtienen el menor tiempo (59,78 s),
pero frente a cuatro procesos la mejora temporal es aproximadamente 19,9
% y la eficiencia cae al 51,8 %.

### 2.4. 200.000 partículas

Tiempo secuencial mediano: **549,84 s**.

    Procesos   Mediana (s)   Desv. estándar (s)   Speedup   Eficiencia
  ---------- ------------- -------------------- --------- ------------
           1        548,97                 0,66     1,00×      100,2 %
           2        283,70                 0,83     1,94×       96,9 %
           4        160,01                 2,81     3,44×       85,9 %
           8        130,08                 1,91     4,23×       52,8 %

**Interpretación:** Dos procesos reducen el tiempo aproximadamente 48,4
%, con eficiencia de 96,9 %. Cuatro procesos alcanzan 3,44× de speedup y
85,9 % de eficiencia. Ocho procesos producen el menor tiempo (130,08 s);
frente a cuatro procesos, la mejora temporal es aproximadamente 18,7 %,
con eficiencia del 52,8 %.

## 3. Conclusiones

1.  **Paralelismo efectivo:** `multiprocessing` reduce el tiempo mediano
    frente a la implementación secuencial en los cuatro tamaños.
2.  **Dos procesos:** presentan la mayor eficiencia observada, entre
    95,6 % y 96,9 %, con speedup cercano a 1,9×.
3.  **Cuatro procesos:** ofrecen un compromiso consistente: speedup
    entre 3,32× y 3,44× y eficiencia entre 83,0 % y 86,0 %.
4.  **Ocho procesos:** producen el menor tiempo absoluto y speedup entre
    3,84× y 4,23×, pero la eficiencia cae a aproximadamente 48--53 %.
5.  **Efecto del tamaño:** el speedup con ocho procesos aumenta de 3,84×
    para 20.000 partículas a 4,23× para 200.000 partículas. Esto sugiere
    que las cargas mayores aprovechan mejor el trabajo distribuido.

## 4. Limitaciones

-   Los resultados corresponden a una sola máquina y a las condiciones
    locales de las ejecuciones compartidas.
-   No se documentaron mediciones de consumo energético, temperatura,
    presión de memoria ni control de frecuencia del procesador.
-   No se ha medido todavía la integración completa.
-   Las conclusiones no deben extrapolarse a otras arquitecturas ni a
    las demás implementaciones.
-   Theta y epsilon se mantuvieron constantes; este informe no valida
    por sí solo la precisión física de esos parámetros.
-   La evaluación del error, la estabilidad energética y la comparación
    con fuerza directa deben presentarse en una sección experimental
    independiente.

## 5. Archivos CSV de origen

-   `benchmarks/resultados_20000.csv`
-   `benchmarks/resultados_50000.csv`
-   `benchmarks/resultados_100000.csv`
-   `benchmarks/resultados_200000.csv`
