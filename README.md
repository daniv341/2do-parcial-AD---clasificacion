# Proyecto de clasificación binaria desbalanceada

Proyecto de análisis exploratorio, entrenamiento y comparación de clasificadores binarios sobre datos desbalanceados. El pipeline usa una partición cronológica 55/15/30, ajusta el umbral por F1 en validación y registra corridas y artefactos en MLflow.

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
    ├── 03_curva_pr_ganador.png
    ├── 04_matriz_confusion_ganador_test.png
    ├── comparativa_modelos.csv
    ├── umbrales_ganador_validacion.csv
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

- `salida_eda/reporte_eda.md`: reporte de EDA y cinco gráficos PNG.
- `salida_modelos/comparativa_modelos.csv`: comparación de las corridas y sus métricas.
- `salida_modelos/umbrales_ganador_validacion.csv`: trade-off de umbrales del ganador en validación.
- `salida_modelos/reporte_modelos.md`: [reporte de resultados](salida_modelos/reporte_modelos.md), incluido el ganador y la evaluación final en test.
- `salida_modelos/`: gráficos de kNN, comparación de algoritmos, curva precision-recall y matriz de confusión.
