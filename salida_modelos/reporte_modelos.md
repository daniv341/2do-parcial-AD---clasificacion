# Reporte de entrenamiento y comparación de modelos

- **Dataset:** `recursos/creditcard.csv` (284,807 filas)
- **Experimento MLflow:** `clasificacion_creditcard` (tracking URI: `sqlite:///E%3A/FACULTAD UTN FRT/5-QUINTO A%C3%91O/introduccion a analisis de datos/2do parcial/mlflow.db`)
- **RANDOM_STATE:** 42
- **Generado:** 2026-12-02 15:39:00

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
- Corridas completadas: 3 de 42.
- Corridas fallidas (39): DecisionTree_pesos_clase_critgini_d5 (MlflowException); DecisionTree_pesos_clase_critgini_d10 (MlflowException); DecisionTree_pesos_clase_critgini_dNone (MlflowException); DecisionTree_pesos_clase_critentropy_d5 (MlflowException); DecisionTree_pesos_clase_critentropy_d10 (MlflowException); DecisionTree_pesos_clase_critentropy_dNone (MlflowException); RandomForest_pesos_clase_n100_d10 (MlflowException); RandomForest_pesos_clase_n100_d20 (MlflowException); RandomForest_pesos_clase_n200_d10 (MlflowException); RandomForest_pesos_clase_n200_d20 (MlflowException); Bagging_pesos_clase_n50 (MlflowException); AdaBoost_pesos_clase_n50 (MlflowException); AdaBoost_pesos_clase_n100 (MlflowException); GradientBoosting_pesos_clase_n100 (MlflowException); XGBoost_pesos_clase_d4 (MlflowException); XGBoost_pesos_clase_d6 (MlflowException); kNN_hibrido_k3 (MlflowException); kNN_hibrido_k5 (MlflowException); kNN_hibrido_k7 (MlflowException); kNN_hibrido_k11 (MlflowException); LogisticRegression_hibrido_C0.1 (MlflowException); LogisticRegression_hibrido_C1.0 (MlflowException); LogisticRegression_hibrido_C10.0 (MlflowException); DecisionTree_hibrido_critgini_d5 (MlflowException); DecisionTree_hibrido_critgini_d10 (MlflowException); DecisionTree_hibrido_critgini_dNone (MlflowException); DecisionTree_hibrido_critentropy_d5 (MlflowException); DecisionTree_hibrido_critentropy_d10 (MlflowException); DecisionTree_hibrido_critentropy_dNone (MlflowException); RandomForest_hibrido_n100_d10 (MlflowException); RandomForest_hibrido_n100_d20 (MlflowException); RandomForest_hibrido_n200_d10 (MlflowException); RandomForest_hibrido_n200_d20 (MlflowException); Bagging_hibrido_n50 (MlflowException); AdaBoost_hibrido_n50 (MlflowException); AdaBoost_hibrido_n100 (MlflowException); GradientBoosting_hibrido_n100 (MlflowException); XGBoost_hibrido_d4 (MlflowException); XGBoost_hibrido_d6 (MlflowException)

## 2. Mejor resultado por algoritmo y estrategia

Se muestra la mejor corrida (por `test_f1`) de cada combinación algoritmo/estrategia. `Δ F1` positivo indica mayor F1 en entrenamiento que en prueba.

| Algoritmo | Estrategia | Hiperparámetros | Train F1 | Test F1 | Δ F1 (train - test) | Test Precision | Test Recall | Test AUC-ROC | Mejor del algoritmo |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| LogisticRegression | pesos_clase | penalty=l2, solver=lbfgs, max_iter=1000, C=0.1 | 0.1461 | 0.1022 | 0.0439 | 0.0542 | 0.8889 | 0.9792 | Sí |

![Comparativa de algoritmos](02_comparativa_algoritmos.png)

## 3. Modelo ganador

> **Ganador: LogisticRegression - estrategia `pesos_clase`** (test F1 = 0.1022)

- **Algoritmo:** LogisticRegression
- **Estrategia:** pesos_clase
- **Hiperparámetros:** penalty=l2, solver=lbfgs, max_iter=1000, C=0.1
- **Corrida MLflow:** `LogisticRegression_pesos_clase_C0.1` (run_id `03968c714126470d853ff0eb8822c493`)

| Métrica | Entrenamiento | Prueba |
| :--- | ---: | ---: |
| Accuracy | 0.9791 | 0.9803 |
| Precision | 0.0793 | 0.0542 |
| Recall | 0.9271 | 0.8889 |
| F1-Score | 0.1461 | 0.1022 |
| Specificity | 0.9792 | 0.9804 |
| AUC-ROC | 0.9862 | 0.9792 |

Matriz de confusión en prueba y tiempos:

| TP | FP | FN | TN | Tiempo de entrenamiento (s) | Tiempo de predicción en prueba (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | 1,675 | 12 | 83,660 | 0.8653 | 0.0160 |

![Matriz de confusión del ganador](03_matriz_confusion_ganador.png)

## 5. Top 10 corridas por test F1

| # | Corrida | Test F1 | Test Precision | Test Recall | Train F1 |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 1 | LogisticRegression_pesos_clase_C0.1 | 0.1022 | 0.0542 | 0.8889 | 0.1461 |
| 2 | LogisticRegression_pesos_clase_C1.0 | 0.1010 | 0.0536 | 0.8796 | 0.1455 |
| 3 | LogisticRegression_pesos_clase_C10.0 | 0.1010 | 0.0536 | 0.8796 | 0.1455 |

## 6. Observaciones

- Ganador: LogisticRegression / pesos_clase con test F1 = 0.1022, precision = 0.0542, recall = 0.8889.
- Mayor brecha train - test de F1 entre los mejores de cada algoritmo: LogisticRegression (0.1461 vs 0.1022, Δ = +0.0439).
- Estrategia de la mejor corrida por algoritmo: `pesos_clase` en 1 algoritmo(s).
