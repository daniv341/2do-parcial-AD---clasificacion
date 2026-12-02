# Reporte de entrenamiento y comparación de modelos

- **Dataset:** `recursos/creditcard.csv` (284,807 filas)
- **Experimento MLflow:** `clasificacion_creditcard` (tracking URI: `sqlite:///E%3A/FACULTAD UTN FRT/5-QUINTO A%C3%91O/introduccion a analisis de datos/2do parcial/mlflow.db`)
- **RANDOM_STATE:** 42
- **Generado:** 2026-12-02 16:08:07

## 1. Configuración

### 1.1 Partición cronológica 70/30 (sin shuffle)

| Conjunto | Filas | Time mín | Time máx | Class=1 | % Class=1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Entrenamiento | 199,364 | 0.0000 | 132,928.00 | 384 | 0.1926 |
| Prueba | 85,443 | 132,929.00 | 172,792.00 | 108 | 0.1264 |

### 1.2 Preprocesamiento y manejo de desbalanceo

- Filas duplicadas exactas conservadas: 1,081. No se eliminaron outliers.
- `ColumnTransformer` ajustado solo sobre entrenamiento (dentro del pipeline): `Amount` -> `log1p` + `RobustScaler`; `Time` -> `RobustScaler`; `V1`-`V28` -> `passthrough`.
- **`pesos_clase`**: `class_weight="balanced"` (LogisticRegression, DecisionTree, RandomForest); `sample_weight` balanceado en `fit` (Bagging, AdaBoost, GradientBoosting); `scale_pos_weight` = 518.1771 (XGBoost).
- **`hibrido`**: SMOTE (Class=1 -> 3,000) + RandomUnderSampler (Class=0 -> 30,000), aplicados tras el preprocesamiento y solo sobre entrenamiento (configurado: 3,000 / 30,000; SMOTE `k_neighbors`=5). La partición de prueba conserva su distribución real.
- **AVISO:** KNeighborsClassifier se omite en la estrategia 'pesos_clase': no admite class_weight ni sample_weight.
- Métricas calculadas con umbral 0.5 sobre `predict_proba`; AUC-ROC con `predict_proba[:, 1]`.
- Criterio de selección: mayor `test_f1` (ante empate, prevalece la primera corrida ejecutada).
- Corridas completadas: 42 de 42.

## 2. Mejor resultado por algoritmo y estrategia

Se muestra la mejor corrida (por `test_f1`) de cada combinación algoritmo/estrategia. `Δ F1` positivo indica mayor F1 en entrenamiento que en prueba.

| Algoritmo | Estrategia | Hiperparámetros | Train F1 | Test F1 | Δ F1 (train - test) | Test Precision | Test Recall | Test AUC-ROC | Mejor del algoritmo |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| kNN | hibrido | n_neighbors=3 | 0.5674 | 0.5101 | 0.0573 | 0.3713 | 0.8148 | 0.9114 | Sí |
| LogisticRegression | hibrido | penalty=l2, solver=lbfgs, max_iter=1000, C=0.1 | 0.5506 | 0.5251 | 0.0255 | 0.3853 | 0.8241 | 0.9750 | Sí |
| LogisticRegression | pesos_clase | penalty=l2, solver=lbfgs, max_iter=1000, C=0.1 | 0.1461 | 0.1022 | 0.0439 | 0.0542 | 0.8889 | 0.9792 |  |
| DecisionTree | hibrido | criterion=entropy, max_depth=5 | 0.7937 | 0.7378 | 0.0559 | 0.7094 | 0.7685 | 0.9093 | Sí |
| DecisionTree | pesos_clase | criterion=gini, max_depth=None | 1.0000 | 0.6854 | 0.3146 | 0.6952 | 0.6759 | 0.8378 |  |
| RandomForest | hibrido | min_samples_leaf=2, oob_score=False, n_estimators=100, max_depth=10 | 0.8663 | 0.7589 | 0.1074 | 0.7328 | 0.7870 | 0.9837 |  |
| RandomForest | pesos_clase | min_samples_leaf=2, oob_score=False, n_estimators=100, max_depth=20 | 0.9734 | 0.8466 | 0.1268 | 0.9877 | 0.7407 | 0.9588 | Sí |
| Bagging | hibrido | base_max_depth=10, n_estimators=50 | 0.8470 | 0.6532 | 0.1937 | 0.5786 | 0.7500 | 0.9824 | Sí |
| Bagging | pesos_clase | base_max_depth=10, n_estimators=50 | 0.5330 | 0.3516 | 0.1814 | 0.2333 | 0.7130 | 0.8918 |  |
| AdaBoost | hibrido | base_max_depth=1, learning_rate=1.0, n_estimators=50 | 0.4911 | 0.5289 | -0.0378 | 0.3937 | 0.8056 | 0.9639 | Sí |
| AdaBoost | pesos_clase | base_max_depth=1, learning_rate=1.0, n_estimators=100 | 0.1796 | 0.1302 | 0.0495 | 0.0704 | 0.8611 | 0.9708 |  |
| GradientBoosting | hibrido | learning_rate=0.1, max_depth=3, n_estimators=100 | 0.7321 | 0.5479 | 0.1843 | 0.4256 | 0.7685 | 0.9819 | Sí |
| GradientBoosting | pesos_clase | learning_rate=0.1, max_depth=3, n_estimators=100 | 0.4107 | 0.2599 | 0.1508 | 0.1533 | 0.8519 | 0.9825 |  |
| XGBoost | hibrido | n_estimators=150, learning_rate=0.1, eval_metric=logloss, max_depth=6 | 0.8982 | 0.7593 | 0.1390 | 0.7593 | 0.7593 | 0.9836 |  |
| XGBoost | pesos_clase | n_estimators=150, learning_rate=0.1, eval_metric=logloss, max_depth=6 | 0.9922 | 0.8079 | 0.1844 | 0.8632 | 0.7593 | 0.9827 | Sí |

![Comparativa de algoritmos](02_comparativa_algoritmos.png)

## 3. Modelo ganador

> **Ganador: RandomForest - estrategia `pesos_clase`** (test F1 = 0.8466)

- **Algoritmo:** RandomForest
- **Estrategia:** pesos_clase
- **Hiperparámetros:** min_samples_leaf=2, oob_score=False, n_estimators=100, max_depth=20
- **Corrida MLflow:** `RandomForest_pesos_clase_n100_d20` (run_id `d0b7bd6a4e8c4bf28f3ac5eb83661520`)

| Métrica | Entrenamiento | Prueba |
| :--- | ---: | ---: |
| Accuracy | 0.9999 | 0.9997 |
| Precision | 0.9481 | 0.9877 |
| Recall | 1.0000 | 0.7407 |
| F1-Score | 0.9734 | 0.8466 |
| Specificity | 0.9999 | 1.0000 |
| AUC-ROC | 1.0000 | 0.9588 |

Matriz de confusión en prueba y tiempos:

| TP | FP | FN | TN | Tiempo de entrenamiento (s) | Tiempo de predicción en prueba (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 80 | 1 | 28 | 85,334 | 9.9397 | 0.1164 |

![Matriz de confusión del ganador](03_matriz_confusion_ganador.png)

## 4. kNN: tasa de error vs. K

| K | Error train | Error test | Train F1 | Test F1 |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 0.0029 | 0.0020 | 0.5674 | 0.5101 |
| 5 | 0.0034 | 0.0020 | 0.5321 | 0.5014 |
| 7 | 0.0035 | 0.0021 | 0.5214 | 0.4972 |
| 11 | 0.0035 | 0.0020 | 0.5147 | 0.5071 |

![kNN error vs K](01_knn_error_vs_k.png)

## 5. Top 10 corridas por test F1

| # | Corrida | Test F1 | Test Precision | Test Recall | Train F1 |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 1 | RandomForest_pesos_clase_n100_d20 | 0.8466 | 0.9877 | 0.7407 | 0.9734 |
| 2 | RandomForest_pesos_clase_n200_d20 | 0.8466 | 0.9877 | 0.7407 | 0.9709 |
| 3 | RandomForest_pesos_clase_n200_d10 | 0.8218 | 0.8830 | 0.7685 | 0.9161 |
| 4 | XGBoost_pesos_clase_d6 | 0.8079 | 0.8632 | 0.7593 | 0.9922 |
| 5 | RandomForest_pesos_clase_n100_d10 | 0.8039 | 0.8542 | 0.7593 | 0.9183 |
| 6 | XGBoost_hibrido_d6 | 0.7593 | 0.7593 | 0.7593 | 0.8982 |
| 7 | RandomForest_hibrido_n100_d10 | 0.7589 | 0.7328 | 0.7870 | 0.8663 |
| 8 | RandomForest_hibrido_n200_d10 | 0.7568 | 0.7368 | 0.7778 | 0.8625 |
| 9 | RandomForest_hibrido_n200_d20 | 0.7477 | 0.7281 | 0.7685 | 0.9050 |
| 10 | RandomForest_hibrido_n100_d20 | 0.7411 | 0.7155 | 0.7685 | 0.9026 |

## 6. Observaciones

- Ganador: RandomForest / pesos_clase con test F1 = 0.8466, precision = 0.9877, recall = 0.7407.
- Mayor brecha train - test de F1 entre los mejores de cada algoritmo: Bagging (0.8470 vs 0.6532, Δ = +0.1937).
- Estrategia de la mejor corrida por algoritmo: `hibrido` en 6 algoritmo(s), `pesos_clase` en 2 algoritmo(s).
