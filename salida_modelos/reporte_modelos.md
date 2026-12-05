# Reporte de entrenamiento y comparación de modelos

- **Dataset:** `recursos/creditcard.csv` (284,807 filas)
- **Experimento MLflow:** `clasificacion_creditcard` (tracking URI: `sqlite:///E%3A/FACULTAD UTN FRT/5-QUINTO A%C3%91O/introduccion a analisis de datos/2do parcial/mlflow.db`; tag `fase=split_55_15_30_auprc`)
- **RANDOM_STATE:** 42
- **Generado:** 2026-12-04 20:58:04

## 1. Configuración

### 1.1 Partición cronológica 55/15/30 (sin shuffle)

| Conjunto | Uso | Filas | Time mín | Time máx | Class=1 | % Class=1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Entrenamiento (55%) | Ajuste de preprocesamiento, remuestreo y modelos | 156,643 | 0.0000 | 108,570.00 | 350 | 0.2234 |
| Validación (15%) | Selección del ganador (AUPRC) y umbral (F1) | 42,721 | 108,574.00 | 132,928.00 | 34 | 0.0796 |
| Prueba (30%) | Evaluación final del ganador (una sola vez) | 85,443 | 132,929.00 | 172,792.00 | 108 | 0.1264 |

### 1.2 Preprocesamiento, desbalanceo y criterios de selección

- Filas duplicadas exactas conservadas: 1,081. No se eliminaron outliers.
- `ColumnTransformer` ajustado solo sobre entrenamiento (dentro del pipeline): `Amount` -> `log1p` + `RobustScaler`; `Time` -> `RobustScaler`; `V1`-`V28` -> `passthrough`.
- **`pesos_clase`**: `class_weight="balanced"` (LogisticRegression, DecisionTree, RandomForest); `sample_weight` balanceado en `fit` (Bagging, AdaBoost, GradientBoosting); `scale_pos_weight` = 446.5514 (XGBoost). Todos calculados solo con el 55% de entrenamiento.
- **`hibrido`**: SMOTE (Class=1 -> 3,000) + RandomUnderSampler (Class=0 -> 30,000), aplicados tras el preprocesamiento y solo sobre entrenamiento (configurado: 3,000 / 30,000; SMOTE `k_neighbors`=5). Validación y prueba conservan su distribución real.
- **AVISO:** KNeighborsClassifier se omite en la estrategia 'pesos_clase': no admite class_weight ni sample_weight.
- Métricas de la Fase 1 con umbral 0.5 sobre `predict_proba`; AUPRC con `average_precision_score` y AUC-ROC con `predict_proba[:, 1]`.
- **Selección del ganador:** mayor `val_auprc` (empate: mayor `val_f1`, luego la primera corrida ejecutada).
- **Umbral:** `best_threshold` = umbral que maximiza el F1-Score en validación (solo para el ganador).
- **Test:** solo se usa para la evaluación final del ganador, sin reentrenarlo.
- Corridas completadas: 42 de 42.

## 2. Mejor resultado por algoritmo y estrategia

Se muestra la mejor corrida (por `val_auprc`) de cada combinación algoritmo/estrategia. `Δ AUPRC` positivo indica mayor AUPRC en entrenamiento que en validación (señal de sobreajuste).

| Algoritmo | Estrategia | Hiperparámetros | Train AUPRC | Val AUPRC | Δ AUPRC (train - val) | Val F1 | Val Precision | Val Recall | Val AUC-ROC | Mejor del algoritmo |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| XGBoost | hibrido | n_estimators=150, learning_rate=0.1, eval_metric=logloss, max_depth=6 | 0.9860 | 0.7145 | 0.2714 | 0.6410 | 0.5682 | 0.7353 | 0.9612 | Sí |
| RandomForest | hibrido | min_samples_leaf=2, oob_score=False, n_estimators=100, max_depth=20 | 0.9814 | 0.7022 | 0.2793 | 0.6329 | 0.5556 | 0.7353 | 0.9777 | Sí |
| XGBoost | pesos_clase | n_estimators=150, learning_rate=0.1, eval_metric=logloss, max_depth=6 | 1.0000 | 0.6947 | 0.3053 | 0.6944 | 0.6579 | 0.7353 | 0.9596 |  |
| GradientBoosting | pesos_clase | learning_rate=0.1, max_depth=3, n_estimators=100 | 0.7885 | 0.6835 | 0.1051 | 0.1131 | 0.0607 | 0.8235 | 0.9697 | Sí |
| AdaBoost | pesos_clase | base_max_depth=1, learning_rate=1.0, n_estimators=100 | 0.8746 | 0.6732 | 0.2014 | 0.0408 | 0.0209 | 0.8529 | 0.9582 | Sí |
| RandomForest | pesos_clase | min_samples_leaf=2, oob_score=False, n_estimators=100, max_depth=20 | 1.0000 | 0.6685 | 0.3315 | 0.7541 | 0.8519 | 0.6765 | 0.9879 |  |
| LogisticRegression | pesos_clase | penalty=l2, solver=lbfgs, max_iter=1000, C=1.0 | 0.7532 | 0.6663 | 0.0869 | 0.0218 | 0.0110 | 0.8824 | 0.9763 | Sí |
| AdaBoost | hibrido | base_max_depth=1, learning_rate=1.0, n_estimators=100 | 0.8272 | 0.6460 | 0.1813 | 0.2717 | 0.1667 | 0.7353 | 0.9480 |  |
| Bagging | hibrido | base_max_depth=10, n_estimators=50 | 0.9215 | 0.6407 | 0.2808 | 0.5376 | 0.4237 | 0.7353 | 0.9699 | Sí |
| LogisticRegression | hibrido | penalty=l2, solver=lbfgs, max_iter=1000, C=1.0 | 0.7857 | 0.6338 | 0.1519 | 0.3190 | 0.2016 | 0.7647 | 0.9682 |  |
| Bagging | pesos_clase | base_max_depth=10, n_estimators=50 | 0.8365 | 0.5399 | 0.2966 | 0.3077 | 0.1926 | 0.7647 | 0.9177 |  |
| DecisionTree | pesos_clase | criterion=entropy, max_depth=5 | 0.8130 | 0.4499 | 0.3631 | 0.0181 | 0.0091 | 0.8235 | 0.8340 | Sí |
| GradientBoosting | hibrido | learning_rate=0.1, max_depth=3, n_estimators=100 | 0.7905 | 0.4434 | 0.3471 | 0.3185 | 0.2033 | 0.7353 | 0.9649 |  |
| kNN | hibrido | n_neighbors=11 | 0.8684 | 0.3885 | 0.4799 | 0.2185 | 0.1275 | 0.7647 | 0.9074 | Sí |
| DecisionTree | hibrido | criterion=entropy, max_depth=5 | 0.7610 | 0.3870 | 0.3739 | 0.6098 | 0.5208 | 0.7353 | 0.9691 |  |

![Comparativa de algoritmos](02_comparativa_algoritmos.png)

## 3. Modelo ganador

> **Ganador: XGBoost - estrategia `hibrido`** (val AUPRC = 0.7145; umbral óptimo = 0.9526)

- **Algoritmo:** XGBoost
- **Estrategia:** hibrido
- **Hiperparámetros:** n_estimators=150, learning_rate=0.1, eval_metric=logloss, max_depth=6
- **Corrida de selección:** `XGBoost_hibrido_d6` (run_id `6002d92b140840909ab6dcdc1f9a815b`)
- **Corrida final en MLflow:** `GANADOR_XGBoost_hibrido_d6_th_opt` (run_id `7760a013cb8a461bb0984a7e256f4cc4`)

### 3.1 Trade-off de umbrales en validación

Umbrales evaluados sobre el 15% de validación (nunca sobre test). Si una restricción no es alcanzable, se indica en `Nota`.

| Escenario | Umbral | Precision | Recall | F1-Score | TP | FP | FN | Nota |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Umbral por defecto (0.50) | 0.5000 | 0.5682 | 0.7353 | 0.6410 | 25 | 19 | 9 |  |
| Óptimo por máximo F1 | 0.9526 | 0.8621 | 0.7353 | 0.7937 | 25 | 4 | 9 |  |
| Máx. Recall con Precision ≥ 0.90 | 0.9950 | 0.9167 | 0.6471 | 0.7586 | 22 | 2 | 12 |  |
| Máx. Recall con Precision ≥ 0.80 | 0.9526 | 0.8621 | 0.7353 | 0.7937 | 25 | 4 | 9 |  |
| Máx. Precision con Recall ≥ 0.85 | 0.0033 | 0.0133 | 0.8529 | 0.0261 | 29 | 2,155 | 5 |  |

![Curva Precision-Recall del ganador](03_curva_pr_ganador.png)

### 3.2 Evaluación final en test (30%)

Pipeline entrenado solo con el 55% inicial (sin reentrenar). Comparativa entre el umbral 0.50 y `best_threshold` = 0.9526. AUPRC y AUC-ROC no dependen del umbral.

| Métrica | Umbral 0.50 | Umbral óptimo (0.9526) |
| :--- | ---: | ---: |
| AUPRC | 0.7884 | 0.7884 |
| AUC-ROC | 0.9803 | 0.9803 |
| Accuracy | 0.9994 | 0.9995 |
| Precision | 0.7387 | 0.8837 |
| Recall | 0.7593 | 0.7037 |
| F1-Score | 0.7489 | 0.7835 |
| Specificity | 0.9997 | 0.9999 |
| TP | 82.0000 | 76.0000 |
| FP | 29.0000 | 10.0000 |
| FN | 26.0000 | 32.0000 |
| TN | 85,306.00 | 85,325.00 |

| Tiempo de entrenamiento (s) | Tiempo de predicción en prueba (s) |
| ---: | ---: |
| 0.5735 | 0.0583 |

![Matriz de confusión del ganador en test](04_matriz_confusion_ganador_test.png)

## 4. kNN: tasa de error vs. K

| K | Error train | Error val | Val AUPRC | Val F1 |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 0.0023 | 0.0037 | 0.2427 | 0.2427 |
| 5 | 0.0029 | 0.0039 | 0.3203 | 0.2326 |
| 7 | 0.0031 | 0.0047 | 0.3738 | 0.2047 |
| 11 | 0.0034 | 0.0044 | 0.3885 | 0.2185 |

![kNN error vs K](01_knn_error_vs_k.png)

## 5. Top 10 corridas por val AUPRC

| # | Corrida | Train AUPRC | Val AUPRC | Δ AUPRC (train - val) | Val F1 | Val Precision | Val Recall |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | XGBoost_hibrido_d6 | 0.9860 | 0.7145 | 0.2714 | 0.6410 | 0.5682 | 0.7353 |
| 2 | RandomForest_hibrido_n100_d20 | 0.9814 | 0.7022 | 0.2793 | 0.6329 | 0.5556 | 0.7353 |
| 3 | RandomForest_hibrido_n100_d10 | 0.9514 | 0.6956 | 0.2558 | 0.6250 | 0.5435 | 0.7353 |
| 4 | XGBoost_pesos_clase_d6 | 1.0000 | 0.6947 | 0.3053 | 0.6944 | 0.6579 | 0.7353 |
| 5 | RandomForest_hibrido_n200_d20 | 0.9822 | 0.6845 | 0.2977 | 0.6329 | 0.5556 | 0.7353 |
| 6 | GradientBoosting_pesos_clase_n100 | 0.7885 | 0.6835 | 0.1051 | 0.1131 | 0.0607 | 0.8235 |
| 7 | XGBoost_hibrido_d4 | 0.9727 | 0.6782 | 0.2945 | 0.5618 | 0.4545 | 0.7353 |
| 8 | XGBoost_pesos_clase_d4 | 0.9888 | 0.6742 | 0.3145 | 0.5319 | 0.4167 | 0.7353 |
| 9 | RandomForest_hibrido_n200_d10 | 0.9521 | 0.6740 | 0.2781 | 0.6250 | 0.5435 | 0.7353 |
| 10 | AdaBoost_pesos_clase_n100 | 0.8746 | 0.6732 | 0.2014 | 0.0408 | 0.0209 | 0.8529 |

## 6. Observaciones

- Ganador: XGBoost / hibrido con val AUPRC = 0.7145 (train AUPRC = 0.9860, Δ = +0.2714).
- Ajuste de umbral en test: F1 0.7489 -> 0.7835 (+0.0346), Precision 0.7387 -> 0.8837, Recall 0.7593 -> 0.7037; FP 29 -> 10, FN 26 -> 32.
- Mayor brecha train - val de AUPRC entre los mejores de cada algoritmo: kNN (0.8684 vs 0.3885, Δ = +0.4799).
- Estrategia de la mejor corrida por algoritmo: `hibrido` en 4 algoritmo(s), `pesos_clase` en 4 algoritmo(s).
