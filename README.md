# Proyecto de clasificación binaria desbalanceada

Proyecto para realizar análisis exploratorio, entrenar y comparar clasificadores binarios sobre datos desbalanceados. El pipeline registra parámetros, métricas, artefactos y modelos en MLflow.

## Estructura del proyecto

```text
.
├── 0-introduccion.py
├── 1-eda.py
├── 2-entrenamiento.py
├── requirements.txt
├── recursos/
│   └── creditcard.csv
├── salida_eda/
│   ├── 01_distribucion_target.png
│   ├── 02_correlacion_con_target.png
│   ├── 03_heatmap_correlaciones.png
│   ├── 04_time_amount_por_clase.png
│   ├── 05_top_variables_por_clase.png
│   └── reporte_eda.md
└── salida_modelos/
    ├── 01_knn_error_vs_k.png
    ├── 02_comparativa_algoritmos.png
    ├── 03_matriz_confusion_ganador.png
    ├── comparativa_modelos.csv
    └── reporte_modelos.md
```

## Dataset

`recursos/creditcard.csv` no está versionado por su tamaño. Antes de ejecutar el pipeline, colocá el archivo exactamente en:

```text
<raíz del proyecto>/recursos/creditcard.csv
```

## Instalación y primera ejecución

1. Crear y activar el entorno virtual:

   Windows (PowerShell):

   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

   Linux/macOS:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Instalar las dependencias desde la raíz del proyecto:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Ejecutar los scripts en orden:

   ```bash
   python 0-introduccion.py
   python 1-eda.py
   python 2-entrenamiento.py
   ```

## Visualización en MLflow

Desde la raíz del proyecto:

```bash
mlflow ui
```

Abrir: <http://127.0.0.1:5000>

## Salidas generadas

- `salida_eda/reporte_eda.md`: análisis descriptivo, desbalanceo, temporalidad, outliers y correlaciones, acompañado de cinco gráficos PNG.
- `salida_modelos/comparativa_modelos.csv`: métricas y configuraciones de todas las corridas.
- `salida_modelos/reporte_modelos.md`: [reporte comparativo de resultados](salida_modelos/reporte_modelos.md), con métricas y matriz de confusión del ganador.
- `salida_modelos/`: hasta tres gráficos PNG de kNN, comparación de algoritmos y matriz de confusión; el experimento `clasificacion_creditcard` y sus artefactos quedan registrados en MLflow.
