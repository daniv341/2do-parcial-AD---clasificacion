# Reporte de Análisis Exploratorio de Datos (EDA)

- **Dataset:** `recursos/creditcard.csv`
- **Variable objetivo:** `Class`
- **Generado:** 2026-12-01 11:17:16

## 1. Estructura general y calidad básica

### 1.1 Dimensiones y tipos de datos

| Métrica | Valor |
| :--- | :--- |
| Filas | 284,807 |
| Columnas | 31 |
| Memoria (MB) | 70.63 |

| Tipo | N° columnas | Columnas |
| :--- | ---: | :--- |
| float64 | 30 | Time, V1, V2, ..., V28, Amount |
| int64 | 1 | Class |

### 1.2 Valores nulos y variables categóricas

> **AVISO - Valores nulos:** 0 valores nulos en las 284,807 filas x 31 columnas. No se detectaron valores faltantes.
>
> **AVISO - Variables categóricas/nominales:** 0 columnas categóricas/nominales entre los 30 predictores: todos son numéricos. `Class` es el objetivo binario (dtype int64).

No se generan gráficos para nulos ni para variables categóricas.

### 1.3 Filas duplicadas exactas

Se cuenta como duplicada cada fila idéntica a otra previa (se excluye la primera ocurrencia).

| Grupo | Filas | Duplicadas | % sobre el grupo | % del total de duplicadas |
| :--- | ---: | ---: | ---: | ---: |
| Class = 0 | 284,315 | 1,062 | 0.3735 | 98.2424 |
| Class = 1 | 492 | 19 | 3.8618 | 1.7576 |
| Total | 284,807 | 1,081 | 0.3796 | 100.0000 |

## 2. Variable objetivo

| Clase | Conteo | Porcentaje (%) | Rol |
| ---: | ---: | ---: | :--- |
| 0 | 284,315 | 99.8273 | Mayoritaria |
| 1 | 492 | 0.1727 | Minoritaria |

Ratio de desbalanceo (mayoritaria / minoritaria): **577.88:1**.

![Distribución de Class](01_distribucion_target.png)

## 3. Análisis temporal

### 3.1 Estadísticos de `Time`

| Métrica | Valor |
| :--- | ---: |
| Mínimo | 0.0000 |
| Máximo | 172,792.00 |
| Rango | 172,792.00 |
| Media | 94,813.86 |
| Mediana | 84,692.00 |
| Desvío estándar | 47,488.15 |
| Q1 | 54,201.50 |
| Q3 | 139,320.50 |
| IQR | 85,119.00 |
| Coef. de variación (std/media) | 0.5009 |

### 3.2 Orden cronológico

- ¿`Time` es monótono no decreciente?: **Sí**
- Retrocesos entre filas consecutivas: 0
- Pares consecutivos con valor igual: 160,215

### 3.3 Distribución de `Time` por clase

| Clase | n | Mín | Q1 | Mediana | Q3 | Máx | Media | Desvío |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 284,315 | 0.0000 | 54,230.00 | 84,711.00 | 139,333.00 | 172,792.00 | 94,838.20 | 47,484.02 |
| 1 | 492 | 406.0000 | 41,241.50 | 75,568.50 | 128,483.00 | 170,348.00 | 80,746.81 | 47,835.37 |

### 3.4 Tasa de `Class=1` por tramo cronológico (filas ordenadas por `Time`)

| Tramo | Filas | Time mín | Time máx | Filas Class=1 | % Class=1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1/5 | 56,961 | 0.0000 | 47,694.00 | 157 | 0.2756 |
| 2/5 | 56,961 | 47,694.00 | 73,261.00 | 84 | 0.1475 |
| 3/5 | 56,962 | 73,261.00 | 120,396.00 | 119 | 0.2089 |
| 4/5 | 56,961 | 120,396.00 | 145,247.00 | 57 | 0.1001 |
| 5/5 | 56,962 | 145,248.00 | 172,792.00 | 75 | 0.1317 |

Partición cronológica 80/20: tramo inicial 417/227,845 filas con `Class=1`; tramo final 75/56,962.

## 4. Variables numéricas, escalas y outliers

### 4.1 Estadísticos descriptivos

| Variable | Media | Mediana | Desvío | Mín | Q1 | Q3 | Máx | IQR | Rango |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Time | 94,813.86 | 84,692.00 | 47,488.15 | 0.0000 | 54,201.50 | 139,320.50 | 172,792.00 | 85,119.00 | 172,792.00 |
| V1 | 1.18e-15 | 0.0181 | 1.9587 | -56.4075 | -0.9204 | 1.3156 | 2.4549 | 2.2360 | 58.8624 |
| V2 | 3.38e-16 | 0.0655 | 1.6513 | -72.7157 | -0.5985 | 0.8037 | 22.0577 | 1.4023 | 94.7735 |
| V3 | -1.38e-15 | 0.1798 | 1.5163 | -48.3256 | -0.8904 | 1.0272 | 9.3826 | 1.9176 | 57.7081 |
| V4 | 2.09e-15 | -0.0198 | 1.4159 | -5.6832 | -0.8486 | 0.7433 | 16.8753 | 1.5920 | 22.5585 |
| V5 | 1.02e-15 | -0.0543 | 1.3802 | -113.7433 | -0.6916 | 0.6119 | 34.8017 | 1.3035 | 148.5450 |
| V6 | 1.49e-15 | -0.2742 | 1.3323 | -26.1605 | -0.7683 | 0.3986 | 73.3016 | 1.1669 | 99.4621 |
| V7 | -5.62e-16 | 0.0401 | 1.2371 | -43.5572 | -0.5541 | 0.5704 | 120.5895 | 1.1245 | 164.1467 |
| V8 | 1.15e-16 | 0.0224 | 1.1944 | -73.2167 | -0.2086 | 0.3273 | 20.0072 | 0.5360 | 93.2239 |
| V9 | -2.41e-15 | -0.0514 | 1.0986 | -13.4341 | -0.6431 | 0.5971 | 15.5950 | 1.2402 | 29.0291 |
| V10 | 2.24e-15 | -0.0929 | 1.0888 | -24.5883 | -0.5354 | 0.4539 | 23.7451 | 0.9893 | 48.3334 |
| V11 | 1.72e-15 | -0.0328 | 1.0207 | -4.7975 | -0.7625 | 0.7396 | 12.0189 | 1.5021 | 16.8164 |
| V12 | -1.25e-15 | 0.1400 | 0.9992 | -18.6837 | -0.4056 | 0.6182 | 7.8484 | 1.0238 | 26.5321 |
| V13 | 8.24e-16 | -0.0136 | 0.9953 | -5.7919 | -0.6485 | 0.6625 | 7.1269 | 1.3110 | 12.9188 |
| V14 | 1.21e-15 | 0.0506 | 0.9586 | -19.2143 | -0.4256 | 0.4931 | 10.5268 | 0.9187 | 29.7411 |
| V15 | 4.87e-15 | 0.0481 | 0.9153 | -4.4989 | -0.5829 | 0.6488 | 8.8777 | 1.2317 | 13.3767 |
| V16 | 1.44e-15 | 0.0664 | 0.8763 | -14.1299 | -0.4680 | 0.5233 | 17.3151 | 0.9913 | 31.4450 |
| V17 | -3.77e-16 | -0.0657 | 0.8493 | -25.1628 | -0.4837 | 0.3997 | 9.2535 | 0.8834 | 34.4163 |
| V18 | 9.77e-16 | -0.0036 | 0.8382 | -9.4987 | -0.4988 | 0.5008 | 5.0411 | 0.9997 | 14.5398 |
| V19 | 1.04e-15 | 0.0037 | 0.8140 | -7.2135 | -0.4563 | 0.4589 | 5.5920 | 0.9152 | 12.8055 |
| V20 | 6.42e-16 | -0.0625 | 0.7709 | -54.4977 | -0.2117 | 0.1330 | 39.4209 | 0.3448 | 93.9186 |
| V21 | 1.60e-16 | -0.0295 | 0.7345 | -34.8304 | -0.2284 | 0.1864 | 27.2028 | 0.4148 | 62.0332 |
| V22 | -3.58e-16 | 0.0068 | 0.7257 | -10.9331 | -0.5424 | 0.5286 | 10.5031 | 1.0709 | 21.4362 |
| V23 | 2.62e-16 | -0.0112 | 0.6245 | -44.8077 | -0.1618 | 0.1476 | 22.5284 | 0.3095 | 67.3361 |
| V24 | 4.47e-15 | 0.0410 | 0.6056 | -2.8366 | -0.3546 | 0.4395 | 4.5845 | 0.7941 | 7.4212 |
| V25 | 5.11e-16 | 0.0166 | 0.5213 | -10.2954 | -0.3171 | 0.3507 | 7.5196 | 0.6679 | 17.8150 |
| V26 | 1.69e-15 | -0.0521 | 0.4822 | -2.6046 | -0.3270 | 0.2410 | 3.5173 | 0.5679 | 6.1219 |
| V27 | -3.66e-16 | 0.0013 | 0.4036 | -22.5657 | -0.0708 | 0.0910 | 31.6122 | 0.1619 | 54.1779 |
| V28 | -1.22e-16 | 0.0112 | 0.3301 | -15.4301 | -0.0530 | 0.0783 | 33.8478 | 0.1312 | 49.2779 |
| Amount | 88.3496 | 22.0000 | 250.1201 | 0.0000 | 5.6000 | 77.1650 | 25,691.16 | 71.5650 | 25,691.16 |

### 4.2 Comparación de escalas

| Variable | Desvío | Rango | Mediana |
| :--- | ---: | ---: | ---: |
| Time | 47,488.15 | 172,792.00 | 84,692.00 |
| Amount | 250.1201 | 25,691.16 | 22.0000 |
| V1-V28 (mediana entre variables) | 0.9370 | 32.9306 | 0.0025 |
| V1-V28 (mínimo entre variables) | 0.3301 | 6.1219 | -0.2742 |
| V1-V28 (máximo entre variables) | 1.9587 | 164.1467 | 0.1798 |

- Desvío de `Time` / mediana de desvíos de V1-V28: **50,683.4x**
- Desvío de `Amount` / mediana de desvíos de V1-V28: **266.9x**

### 4.3 Outliers por IQR (límites Q1 - 1.5xIQR y Q3 + 1.5xIQR)

Ordenado por proporción de outliers (1.5xIQR). Se muestra además el criterio extremo (3.0xIQR).

| Variable | Outliers (1.5xIQR) | % (1.5xIQR) | Extremos (3.0xIQR) | % (3.0xIQR) |
| :--- | ---: | ---: | ---: | ---: |
| V27 | 39,163 | 13.7507 | 16,524 | 5.8018 |
| Amount | 31,904 | 11.2020 | 18,941 | 6.6505 |
| V28 | 30,342 | 10.6535 | 12,573 | 4.4146 |
| V20 | 27,770 | 9.7505 | 13,385 | 4.6997 |
| V8 | 24,134 | 8.4738 | 11,285 | 3.9623 |
| V6 | 22,965 | 8.0634 | 5,389 | 1.8922 |
| V23 | 18,541 | 6.5100 | 8,135 | 2.8563 |
| V12 | 15,348 | 5.3889 | 1,305 | 0.4582 |
| V21 | 14,497 | 5.0901 | 6,934 | 2.4346 |
| V14 | 14,149 | 4.9679 | 2,405 | 0.8444 |
| V2 | 13,526 | 4.7492 | 4,453 | 1.5635 |
| V5 | 12,295 | 4.3170 | 2,321 | 0.8149 |
| V4 | 11,148 | 3.9142 | 479 | 0.1682 |
| V19 | 10,205 | 3.5831 | 628 | 0.2205 |
| V10 | 9,496 | 3.3342 | 3,208 | 1.1264 |
| V7 | 8,948 | 3.1418 | 3,051 | 1.0713 |
| V9 | 8,283 | 2.9083 | 1,077 | 0.3782 |
| V16 | 8,184 | 2.8735 | 588 | 0.2065 |
| V18 | 7,533 | 2.6449 | 283 | 0.0994 |
| V17 | 7,420 | 2.6053 | 1,449 | 0.5088 |
| V1 | 7,062 | 2.4796 | 1,994 | 0.7001 |
| V26 | 5,596 | 1.9648 | 514 | 0.1805 |
| V25 | 5,367 | 1.8844 | 452 | 0.1587 |
| V24 | 4,774 | 1.6762 | 137 | 0.0481 |
| V13 | 3,368 | 1.1826 | 2 | 7.02e-04 |
| V3 | 3,363 | 1.1808 | 762 | 0.2675 |
| V15 | 2,894 | 1.0161 | 18 | 0.0063 |
| V22 | 1,317 | 0.4624 | 193 | 0.0678 |
| V11 | 780 | 0.2739 | 154 | 0.0541 |
| Time | 0 | 0.0000 | 0 | 0.0000 |

## 5. Correlación y multicolinealidad

### 5.1 Pares con |r| >= 0.75

> **AVISO:** 0 pares de predictores con |r| >= 0.75.

Pares de mayor magnitud (referencia):

| Variable 1 | Variable 2 | r | |r| |
| :--- | :--- | ---: | ---: |
| V2 | Amount | -0.5314 | 0.5314 |
| Time | V3 | -0.4196 | 0.4196 |
| V7 | Amount | 0.3973 | 0.3973 |
| V5 | Amount | -0.3864 | 0.3864 |
| V20 | Amount | 0.3394 | 0.3394 |

### 5.2 Ranking de correlación con `Class` (por |r|)

Correlación de Pearson (punto-biserial al ser el objetivo binario).

| Rank | Variable | r con Class | |r| |
| ---: | :--- | ---: | ---: |
| 1 | V17 | -0.3265 | 0.3265 |
| 2 | V14 | -0.3025 | 0.3025 |
| 3 | V12 | -0.2606 | 0.2606 |
| 4 | V10 | -0.2169 | 0.2169 |
| 5 | V16 | -0.1965 | 0.1965 |
| 6 | V3 | -0.1930 | 0.1930 |
| 7 | V7 | -0.1873 | 0.1873 |
| 8 | V11 | 0.1549 | 0.1549 |
| 9 | V4 | 0.1334 | 0.1334 |
| 10 | V18 | -0.1115 | 0.1115 |
| 11 | V1 | -0.1013 | 0.1013 |
| 12 | V9 | -0.0977 | 0.0977 |
| 13 | V5 | -0.0950 | 0.0950 |
| 14 | V2 | 0.0913 | 0.0913 |
| 15 | V6 | -0.0436 | 0.0436 |
| 16 | V21 | 0.0404 | 0.0404 |
| 17 | V19 | 0.0348 | 0.0348 |
| 18 | V20 | 0.0201 | 0.0201 |
| 19 | V8 | 0.0199 | 0.0199 |
| 20 | V27 | 0.0176 | 0.0176 |
| 21 | Time | -0.0123 | 0.0123 |
| 22 | V28 | 0.0095 | 0.0095 |
| 23 | V24 | -0.0072 | 0.0072 |
| 24 | Amount | 0.0056 | 0.0056 |
| 25 | V13 | -0.0046 | 0.0046 |
| 26 | V26 | 0.0045 | 0.0045 |
| 27 | V15 | -0.0042 | 0.0042 |
| 28 | V25 | 0.0033 | 0.0033 |
| 29 | V23 | -0.0027 | 0.0027 |
| 30 | V22 | 8.05e-04 | 8.05e-04 |

![Correlación con Class](02_correlacion_con_target.png)

### 5.3 Matriz de correlaciones entre predictores

![Heatmap de correlaciones](03_heatmap_correlaciones.png)

## 6. Comparativa entre clases

Variables: `Time`, `Amount` y las 6 variables V con mayor |r| respecto a `Class` (V17, V14, V12, V10, V16, V3).

| Variable | Mediana (0) | Mediana (1) | Media (0) | Media (1) | IQR (0) | IQR (1) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Time | 84,711.00 | 75,568.50 | 94,838.20 | 80,746.81 | 85,103.00 | 87,241.50 |
| Amount | 22.0000 | 9.2500 | 88.2910 | 122.2113 | 71.4000 | 104.8900 |
| V17 | -0.0648 | -5.3029 | 0.0115 | -6.6658 | 0.8826 | 10.6031 |
| V14 | 0.0519 | -6.7297 | 0.0121 | -6.9717 | 0.9166 | 5.4099 |
| V12 | 0.1417 | -5.5025 | 0.0108 | -6.2594 | 1.0213 | 5.7141 |
| V10 | -0.0919 | -4.5788 | 0.0098 | -5.6769 | 0.9880 | 5.1425 |
| V16 | 0.0674 | -3.5498 | 0.0072 | -4.1399 | 0.9893 | 5.3369 |
| V3 | 0.1822 | -5.0753 | 0.0122 | -7.0333 | 1.9129 | 6.3673 |

![Time y Amount por clase](04_time_amount_por_clase.png)

![Top variables V por clase](05_top_variables_por_clase.png)

## 7. Hallazgos principales

- **Estructura:** 284,807 filas x 31 columnas; 0 valores nulos en las 284,807 filas x 31 columnas. No se detectaron valores faltantes. 0 columnas categóricas/nominales entre los 30 predictores: todos son numéricos. `Class` es el objetivo binario (dtype int64).
- **Desbalanceo:** `Class=0` con 284,315 filas (99.827%) y `Class=1` con 492 filas (0.173%); ratio mayoritaria/minoritaria = 577.9:1.
- **Duplicados exactos:** 1,081 filas (0.3796% del total). `Class=0`: 1,062 (0.3735% de su clase); `Class=1`: 19 (3.8618% de su clase).
- **Orden temporal:** `Time` es monótono no decreciente (rango 0 a 172,792; 160,215 pares consecutivos con valor igual y 0 retrocesos): las filas están ordenadas cronológicamente, por lo que una partición cronológica es directamente aplicable y una partición aleatoria no la preserva.
- **Partición cronológica 80/20:** `Class=1` representa 0.1830% del tramo inicial (417 filas) y 0.1317% del tramo final (75 filas).
- **Escalas:** desvío de `Time` = 50,683.4x la mediana de desvíos de V1-V28; desvío de `Amount` = 266.9x la mediana de desvíos de V1-V28 (mediana de desvíos de V1-V28 = 0.9370). Las variables no comparten escala.
- **Outliers (1.5xIQR):** mayores proporciones en `V27` (13.75%), `Amount` (11.20%), `V28` (10.65%); 9 de 30 variables superan 5% de observaciones fuera de los límites.
- **Multicolinealidad:** 0 pares con |r| >= 0.75. El par de mayor magnitud es V2-Amount (r = -0.531).
- **Correlación con `Class`:** mayores magnitudes en `V17` (-0.326), `V14` (-0.303), `V12` (-0.261); |r| máximo = 0.326, |r| mediano = 0.042.
- **Comparativa entre clases:** `Amount` mediana 22.00 (clase 0) vs 9.25 (clase 1), media 88.29 vs 122.21; `Time` mediana 84,711 vs 75,568.
