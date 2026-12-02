#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2-entrenamiento.py - Entrenamiento, comparación y registro en MLflow de
modelos de clasificación binaria sobre un dataset altamente desbalanceado.

Flujo:
  1. Carga `recursos/creditcard.csv`, ordena por `Time` y hace split cronológico 70/30.
  2. Preprocesa con un `ColumnTransformer` ajustado solo sobre entrenamiento (dentro del pipeline).
  3. Compara dos estrategias de desbalanceo (`pesos_clase` e `hibrido`) sobre 8 algoritmos
     con grillas de hiperparámetros acotadas.
  4. Registra cada corrida en MLflow (parámetros, métricas, matriz de confusión y modelo).
  5. Genera `salida_modelos/` con CSV comparativo, 3 gráficos y `reporte_modelos.md`.

Uso:
    python 2-entrenamiento.py
    mlflow ui          # (desde la misma carpeta donde se ejecutó el script)
"""
from __future__ import annotations

import inspect
import itertools
import logging
import sys
import tempfile
import textwrap
import time
import traceback
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # backend sin interfaz gráfica
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier,
                              GradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

# Silencia advertencias repetitivas de sklearn y MLflow durante las 42 corridas.
warnings.filterwarnings("ignore", message=".*'penalty' was deprecated.*")
warnings.filterwarnings("ignore", message=".*Inferred schema contains integer column.*")
logging.getLogger("mlflow.sklearn").setLevel(logging.ERROR)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "recursos" / "creditcard.csv"
TARGET = "Class"
TIME_COL = "Time"
AMOUNT_COL = "Amount"
V_COLS = [f"V{i}" for i in range(1, 29)]
FEATURE_COLS = [TIME_COL, *V_COLS, AMOUNT_COL]

RANDOM_STATE = 42
TRAIN_FRACTION = 0.70
SPLIT_NAME = "cronologico_70_30"

MLFLOW_EXPERIMENT_NAME = "clasificacion_creditcard"
OUT_DIR = BASE_DIR / "salida_modelos"
CSV_PATH = OUT_DIR / "comparativa_modelos.csv"
REPORT_PATH = OUT_DIR / "reporte_modelos.md"

# Enfoque híbrido (se validan contra el tamaño real de train en `resolve_hybrid_sizes`)
HYBRID_POS_SAMPLES = 3000    # Class=1 tras SMOTE
HYBRID_NEG_SAMPLES = 30000   # Class=0 tras RandomUnderSampler

LOG_MODELS = True            # False: omite log_model (ahorra disco si hay muchas corridas)
DPI = 150

STRATEGY_WEIGHTS = "pesos_clase"
STRATEGY_HYBRID = "hibrido"

FIG_FILES = {
    "knn": "01_knn_error_vs_k.png",
    "algos": "02_comparativa_algoritmos.png",
    "cm": "03_matriz_confusion_ganador.png",
}

# Grillas acotadas (las claves coinciden con los nombres de parámetros de cada estimador)
GRIDS = {
    "kNN": {"n_neighbors": [3, 5, 7, 11]},
    "LogisticRegression": {"C": [0.1, 1.0, 10.0]},
    "DecisionTree": {"criterion": ["gini", "entropy"], "max_depth": [5, 10, None]},
    "RandomForest": {"n_estimators": [100, 200], "max_depth": [10, 20]},
    "Bagging": {"n_estimators": [50]},
    "AdaBoost": {"n_estimators": [50, 100]},
    "GradientBoosting": {"n_estimators": [100]},
    "XGBoost": {"max_depth": [4, 6]},
}
# Hiperparámetros fijos (se registran junto con los de la grilla)
FIXED_PARAMS = {
    "kNN": {},
    "LogisticRegression": {"penalty": "l2", "solver": "lbfgs", "max_iter": 1000},
    "DecisionTree": {},
    "RandomForest": {"min_samples_leaf": 2, "oob_score": False},
    "Bagging": {"base_max_depth": 10},
    "AdaBoost": {"base_max_depth": 1, "learning_rate": 1.0},
    "GradientBoosting": {"learning_rate": 0.1, "max_depth": 3},
    "XGBoost": {"n_estimators": 150, "learning_rate": 0.1, "eval_metric": "logloss"},
}
ALGO_ORDER = list(GRIDS)
CLASS_WEIGHT_ALGOS = {"LogisticRegression", "DecisionTree", "RandomForest"}
SAMPLE_WEIGHT_ALGOS = {"Bagging", "AdaBoost", "GradientBoosting"}
RUN_NAME_ABBR = {"n_estimators": "n", "max_depth": "d", "C": "C", "n_neighbors": "k",
                 "criterion": "crit", "learning_rate": "lr"}

KNN_OMITTED_NOTE = ("KNeighborsClassifier se omite en la estrategia 'pesos_clase': "
                    "no admite class_weight ni sample_weight.")


# ---------------------------------------------------------------------------
# Utilidades de formato
# ---------------------------------------------------------------------------
def fmt(v) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "Sí" if v else "No"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        return "NaN" if np.isnan(v) else (f"{v:,.2f}" if abs(v) >= 1000 else f"{v:.4f}")
    return str(v)


def df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    aligns = ["---:" if pd.api.types.is_numeric_dtype(df[c]) else ":---" for c in cols]
    rows = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, "| " + " | ".join(aligns) + " |", *rows])


def param_str(params: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items()) or "-"


def make_run_name(algo: str, strategy: str, params: dict) -> str:
    suffix = "_".join(f"{RUN_NAME_ABBR.get(k, k)}{v}" for k, v in params.items())
    return f"{algo}_{strategy}_{suffix}"


# ---------------------------------------------------------------------------
# Datos y preprocesamiento
# ---------------------------------------------------------------------------
def load_and_split(path: Path) -> dict:
    """Carga, ordena por Time (estable) y separa 70/30 sin shuffle. No elimina duplicados ni outliers."""
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el dataset en: {path}")
    df = pd.read_csv(path)
    missing = [c for c in [*FEATURE_COLS, TARGET] if c not in df.columns]
    if missing:
        raise KeyError(f"Faltan columnas en el dataset: {missing}")
    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError(f"'{TARGET}' debe ser binaria con valores {{0, 1}}.")

    n_duplicates = int(df.duplicated().sum())
    df = df.sort_values(TIME_COL, kind="stable").reset_index(drop=True)
    n_train = int(len(df) * TRAIN_FRACTION)

    X, y = df[FEATURE_COLS], df[TARGET].to_numpy()
    data = {"X_train": X.iloc[:n_train], "y_train": y[:n_train],
            "X_test": X.iloc[n_train:], "y_test": y[n_train:],
            "n_rows": len(df), "n_duplicates": n_duplicates}
    for part in ("train", "test"):
        if len(np.unique(data[f"y_{part}"])) < 2:
            raise ValueError(f"El conjunto de {part} no contiene ambas clases.")
    return data


def build_preprocessor() -> ColumnTransformer:
    """Se instancia nuevo en cada corrida; se ajusta solo con los datos de entrenamiento del pipeline."""
    return ColumnTransformer([
        ("amount", Pipeline([("log1p", FunctionTransformer(np.log1p)), ("scale", RobustScaler())]), [AMOUNT_COL]),
        ("time", RobustScaler(), [TIME_COL]),
        ("v", "passthrough", V_COLS),
    ], remainder="drop")


def resolve_hybrid_sizes(y_train: np.ndarray) -> dict:
    """Ajusta los tamaños objetivo del enfoque híbrido al tamaño real de train."""
    n_pos, n_neg = int((y_train == 1).sum()), int((y_train == 0).sum())
    neg = min(HYBRID_NEG_SAMPLES, n_neg)          # el undersampling solo puede reducir
    pos = min(max(HYBRID_POS_SAMPLES, n_pos), neg)  # SMOTE solo puede aumentar; no superar a Class=0
    if (pos, neg) != (HYBRID_POS_SAMPLES, HYBRID_NEG_SAMPLES):
        print(f"[AVISO] Tamaños híbridos ajustados a train: Class=1 {HYBRID_POS_SAMPLES} -> {pos} "
              f"(train tiene {n_pos}), Class=0 {HYBRID_NEG_SAMPLES} -> {neg} (train tiene {n_neg}).")
    return {"pos_cfg": HYBRID_POS_SAMPLES, "neg_cfg": HYBRID_NEG_SAMPLES, "pos": pos, "neg": neg,
            "k_neighbors": max(1, min(5, n_pos - 1))}


def build_context(data: dict) -> dict:
    y_train = data["y_train"]
    n_pos, n_neg = int((y_train == 1).sum()), int((y_train == 0).sum())
    return {**data,
            "scale_pos_weight": n_neg / n_pos,
            "sample_weights": compute_sample_weight("balanced", y_train),
            "hybrid": resolve_hybrid_sizes(y_train)}


# ---------------------------------------------------------------------------
# Modelos y pipelines
# ---------------------------------------------------------------------------
def build_experiments() -> list[tuple[str, str, dict]]:
    """Lista (algoritmo, estrategia, hiperparámetros de grilla). kNN solo en 'hibrido'."""
    experiments = []
    for strategy in (STRATEGY_WEIGHTS, STRATEGY_HYBRID):
        for algo, grid in GRIDS.items():
            if algo == "kNN" and strategy == STRATEGY_WEIGHTS:
                continue
            for values in itertools.product(*grid.values()):
                experiments.append((algo, strategy, dict(zip(grid, values))))
    return experiments


def build_model(algo: str, params: dict, strategy: str, scale_pos_weight: float):
    p = {**FIXED_PARAMS[algo], **params}
    cw = "balanced" if strategy == STRATEGY_WEIGHTS else None
    rs = RANDOM_STATE

    if algo == "kNN":
        return KNeighborsClassifier(n_neighbors=p["n_neighbors"], n_jobs=-1)
    if algo == "LogisticRegression":
        return LogisticRegression(C=p["C"], penalty=p["penalty"], solver=p["solver"],
                                  max_iter=p["max_iter"], class_weight=cw, random_state=rs)
    if algo == "DecisionTree":
        return DecisionTreeClassifier(criterion=p["criterion"], max_depth=p["max_depth"],
                                      class_weight=cw, random_state=rs)
    if algo == "RandomForest":
        return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                      min_samples_leaf=p["min_samples_leaf"], oob_score=p["oob_score"],
                                      class_weight=cw, n_jobs=-1, random_state=rs)
    if algo == "Bagging":
        base = DecisionTreeClassifier(max_depth=p["base_max_depth"], random_state=rs)
        return BaggingClassifier(estimator=base, n_estimators=p["n_estimators"], n_jobs=-1, random_state=rs)
    if algo == "AdaBoost":
        base = DecisionTreeClassifier(max_depth=p["base_max_depth"], random_state=rs)
        return AdaBoostClassifier(estimator=base, n_estimators=p["n_estimators"],
                                  learning_rate=p["learning_rate"], random_state=rs)
    if algo == "GradientBoosting":
        return GradientBoostingClassifier(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                                          max_depth=p["max_depth"], random_state=rs)
    if algo == "XGBoost":
        spw = scale_pos_weight if strategy == STRATEGY_WEIGHTS else 1.0
        return XGBClassifier(max_depth=p["max_depth"], n_estimators=p["n_estimators"],
                             learning_rate=p["learning_rate"], eval_metric=p["eval_metric"],
                             scale_pos_weight=spw, n_jobs=-1, random_state=rs)
    raise ValueError(f"Algoritmo desconocido: {algo}")


def build_pipeline(model, strategy: str, hybrid: dict):
    prep = build_preprocessor()
    if strategy == STRATEGY_HYBRID:
        # Los samplers solo actúan en fit (sobre train ya preprocesado); predict/test no se resamplea.
        return ImbPipeline([
            ("prep", prep),
            ("smote", SMOTE(sampling_strategy={1: hybrid["pos"]}, k_neighbors=hybrid["k_neighbors"],
                            random_state=RANDOM_STATE)),
            ("under", RandomUnderSampler(sampling_strategy={0: hybrid["neg"]}, random_state=RANDOM_STATE)),
            ("clf", model),
        ])
    return Pipeline([("prep", prep), ("clf", model)])


def imbalance_detail(algo: str, strategy: str, ctx: dict) -> str:
    if strategy == STRATEGY_HYBRID:
        h = ctx["hybrid"]
        return f"SMOTE(Class=1 -> {h['pos']}) + RandomUnderSampler(Class=0 -> {h['neg']})"
    if algo in CLASS_WEIGHT_ALGOS:
        return "class_weight=balanced"
    if algo in SAMPLE_WEIGHT_ALGOS:
        return "sample_weight=balanced (en fit)"
    if algo == "XGBoost":
        return f"scale_pos_weight={ctx['scale_pos_weight']:.4f}"
    return "-"


# ---------------------------------------------------------------------------
# Evaluación y gráficos por corrida
# ---------------------------------------------------------------------------
def evaluate(pipe, X, y, prefix: str):
    """Métricas con umbral 0.5 sobre predict_proba (equivale a predict() en estos clasificadores binarios)."""
    t0 = time.perf_counter()
    proba = pipe.predict_proba(X)[:, 1]
    elapsed = time.perf_counter() - t0
    y_pred = (proba > 0.5).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, y_pred, labels=[0, 1]).ravel())
    metrics = {
        f"{prefix}_accuracy": accuracy_score(y, y_pred),
        f"{prefix}_precision": precision_score(y, y_pred, zero_division=0),
        f"{prefix}_recall": recall_score(y, y_pred, zero_division=0),
        f"{prefix}_f1": f1_score(y, y_pred, zero_division=0),
        f"{prefix}_specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        f"{prefix}_roc_auc": roc_auc_score(y, proba),
    }
    return {k: float(v) for k, v in metrics.items()}, (tn, fp, fn, tp), elapsed


def plot_confusion_matrix(tn: int, fp: int, fn: int, tp: int, title: str, path: Path) -> None:
    cm = np.array([[tn, fp], [fn, tp]])
    row_pct = cm / cm.sum(axis=1, keepdims=True) * 100  # % sobre la clase real

    fig, ax = plt.subplots(figsize=(6, 5.2))
    im = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({row_pct[i, j]:.2f}%)", ha="center", va="center", fontsize=12,
                    color="white" if row_pct[i, j] > 50 else "black")
    ax.set_xticks([0, 1], ["Predicho 0", "Predicho 1"])
    ax.set_yticks([0, 1], ["Real 0", "Real 1"])
    ax.grid(False)
    ax.set_title(textwrap.fill(title, 42), fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8, label="% sobre la clase real")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def log_sklearn_model(model, input_example: pd.DataFrame) -> None:
    """Compatible con MLflow 2.x (artifact_path) y 3.x (name). Usa cloudpickle para soportar imblearn/xgboost/árboles."""
    sig_params = inspect.signature(mlflow.sklearn.log_model).parameters
    key = "name" if "name" in sig_params else "artifact_path"
    kwargs = {
        key: "modelo",
        "input_example": input_example.astype("float64"),
    }
    if "serialization_format" in sig_params:
        kwargs["serialization_format"] = getattr(
            mlflow.sklearn, "SERIALIZATION_FORMAT_CLOUDPICKLE", "cloudpickle"
        )
    mlflow.sklearn.log_model(model, **kwargs)


# ---------------------------------------------------------------------------
# Corrida individual
# ---------------------------------------------------------------------------
def run_experiment(idx: int, total: int, algo: str, strategy: str, params: dict, ctx: dict) -> dict:
    run_name = make_run_name(algo, strategy, params)
    full_params = {**FIXED_PARAMS[algo], **params}
    print(f"[{idx:>2}/{total}] Entrenando {algo} | {strategy} | {param_str(params)} ...", flush=True)

    pipe = build_pipeline(build_model(algo, params, strategy, ctx["scale_pos_weight"]), strategy, ctx["hybrid"])
    fit_params = {}
    if strategy == STRATEGY_WEIGHTS and algo in SAMPLE_WEIGHT_ALGOS:
        fit_params["clf__sample_weight"] = ctx["sample_weights"]  # prefijo del paso del modelo

    with mlflow.start_run(run_name=run_name) as run:
        t0 = time.perf_counter()
        pipe.fit(ctx["X_train"], ctx["y_train"], **fit_params)
        train_time = time.perf_counter() - t0

        train_m, _, _ = evaluate(pipe, ctx["X_train"], ctx["y_train"], "train")
        test_m, (tn, fp, fn, tp), predict_time = evaluate(pipe, ctx["X_test"], ctx["y_test"], "test")
        metrics = {**train_m, **test_m, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                   "train_time_sec": train_time, "predict_time_sec": predict_time}

        mlflow.log_params({
            "algoritmo": algo, "estrategia_desbalanceo": strategy, "split": SPLIT_NAME,
            "random_state": RANDOM_STATE, "detalle_desbalanceo": imbalance_detail(algo, strategy, ctx),
            "n_train": len(ctx["y_train"]), "n_test": len(ctx["y_test"]),
            **{k: str(v) for k, v in full_params.items()},
        })
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})

        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / f"matriz_confusion_{run_name}.png"
            plot_confusion_matrix(tn, fp, fn, tp, f"{run_name}\nMatriz de confusión (test)", png)
            mlflow.log_artifact(str(png))
        if LOG_MODELS:
            log_sklearn_model(pipe, ctx["X_train"].head(5))
        run_id = run.info.run_id

    print(f"        -> test_f1={metrics['test_f1']:.4f} | test_precision={metrics['test_precision']:.4f} | "
          f"test_recall={metrics['test_recall']:.4f} | entrenamiento={train_time:.1f}s", flush=True)
    return {"algoritmo": algo, "estrategia": strategy, "run_name": run_name,
            "hiperparametros": param_str(full_params), "params": params, **metrics, "run_id": run_id}


# ---------------------------------------------------------------------------
# Resultados y gráficos globales
# ---------------------------------------------------------------------------
def save_comparison_csv(results: pd.DataFrame) -> None:
    id_cols = ["algoritmo", "estrategia", "run_name", "hiperparametros"]
    test_cols = [c for c in results.columns if c.startswith("test_")]
    train_cols = [c for c in results.columns if c.startswith("train_") and not c.endswith("_time_sec")]
    rest = ["tp", "fp", "fn", "tn", "train_time_sec", "predict_time_sec", "run_id"]
    results[id_cols + test_cols + train_cols + rest].round(6).to_csv(CSV_PATH, index=False, encoding="utf-8")


def plot_knn(results: pd.DataFrame) -> bool:
    knn = results[results["algoritmo"] == "kNN"].copy()
    if knn.empty:
        return False
    knn["k"] = knn["params"].map(lambda p: p["n_neighbors"])
    knn = knn.sort_values("k")
    ks = knn["k"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    panels = [("Tasa de error (1 - accuracy)", "error", "Tasa de error vs. K"),
              ("F1-Score", "f1", "F1-Score vs. K")]
    for ax, (ylabel, kind, title) in zip(axes, panels):
        for part, color, label in (("train", "#4C72B0", "Entrenamiento"), ("test", "#C44E52", "Prueba")):
            y = 1 - knn[f"{part}_accuracy"] if kind == "error" else knn[f"{part}_f1"]
            ax.plot(ks, y, marker="o", color=color, label=label)
        ax.set_xticks(ks)
        ax.set_xlabel("K (número de vecinos)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
    fig.suptitle(f"kNN ({STRATEGY_HYBRID})", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_DIR / FIG_FILES["knn"], dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_algorithm_comparison(best_algo: pd.DataFrame) -> None:
    data = best_algo.sort_values("test_f1", ascending=False)
    labels = [f"{a}\n({s})" for a, s in zip(data["algoritmo"], data["estrategia"])]
    metrics = [("test_precision", "Precision", "#4C72B0"), ("test_recall", "Recall", "#DD8452"),
               ("test_f1", "F1-Score", "#55A868")]
    x, w = np.arange(len(data)), 0.26

    fig, ax = plt.subplots(figsize=(14, 6.5))
    for k, (col, label, color) in enumerate(metrics):
        bars = ax.bar(x + (k - 1) * w, data[col], w, label=label, color=color)
        ax.bar_label(bars, fmt="%.2f", rotation=90, padding=3, fontsize=8)
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Valor en prueba")
    ax.set_title("Mejor modelo de cada algoritmo (según test F1) - métricas en prueba")
    ax.legend(loc="upper right", ncol=3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / FIG_FILES["algos"], dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Reporte
# ---------------------------------------------------------------------------
def build_report(ctx: dict, results: pd.DataFrame, best_pair: pd.DataFrame, best_algo: pd.DataFrame,
                 winner: pd.Series, failures: list[str], n_planned: int, has_knn_plot: bool) -> str:
    h = ctx["hybrid"]
    Xtr, Xte, ytr, yte = ctx["X_train"], ctx["X_test"], ctx["y_train"], ctx["y_test"]

    split_tbl = pd.DataFrame([
        {"Conjunto": "Entrenamiento", "Filas": len(ytr), f"{TIME_COL} mín": Xtr[TIME_COL].min(),
         f"{TIME_COL} máx": Xtr[TIME_COL].max(), f"{TARGET}=1": int(ytr.sum()), f"% {TARGET}=1": 100 * ytr.mean()},
        {"Conjunto": "Prueba", "Filas": len(yte), f"{TIME_COL} mín": Xte[TIME_COL].min(),
         f"{TIME_COL} máx": Xte[TIME_COL].max(), f"{TARGET}=1": int(yte.sum()), f"% {TARGET}=1": 100 * yte.mean()},
    ])

    # Mejor resultado por (algoritmo, estrategia)
    tbl = best_pair.copy()
    tbl["_o"] = tbl["algoritmo"].map(ALGO_ORDER.index)
    tbl = tbl.sort_values(["_o", "estrategia"])
    best_names = set(best_algo["run_name"])
    summary_tbl = pd.DataFrame({
        "Algoritmo": tbl["algoritmo"], "Estrategia": tbl["estrategia"], "Hiperparámetros": tbl["hiperparametros"],
        "Train F1": tbl["train_f1"], "Test F1": tbl["test_f1"], "Δ F1 (train - test)": tbl["train_f1"] - tbl["test_f1"],
        "Test Precision": tbl["test_precision"], "Test Recall": tbl["test_recall"],
        "Test AUC-ROC": tbl["test_roc_auc"],
        "Mejor del algoritmo": ["Sí" if r in best_names else "" for r in tbl["run_name"]],
    })

    w = winner
    win_tbl = pd.DataFrame({
        "Métrica": ["Accuracy", "Precision", "Recall", "F1-Score", "Specificity", "AUC-ROC"],
        "Entrenamiento": [w[f"train_{m}"] for m in ("accuracy", "precision", "recall", "f1", "specificity", "roc_auc")],
        "Prueba": [w[f"test_{m}"] for m in ("accuracy", "precision", "recall", "f1", "specificity", "roc_auc")],
    })
    cm_tbl = pd.DataFrame({"TP": [int(w["tp"])], "FP": [int(w["fp"])], "FN": [int(w["fn"])], "TN": [int(w["tn"])],
                           "Tiempo de entrenamiento (s)": [w["train_time_sec"]],
                           "Tiempo de predicción en prueba (s)": [w["predict_time_sec"]]})

    top10 = results.head(10)
    top_tbl = pd.DataFrame({"#": np.arange(1, len(top10) + 1), "Corrida": top10["run_name"].to_numpy(),
                            "Test F1": top10["test_f1"].to_numpy(), "Test Precision": top10["test_precision"].to_numpy(),
                            "Test Recall": top10["test_recall"].to_numpy(), "Train F1": top10["train_f1"].to_numpy()})

    gap = (best_algo["train_f1"] - best_algo["test_f1"])
    g = best_algo.loc[gap.idxmax()]
    strat_counts = best_algo["estrategia"].value_counts()

    L = ["# Reporte de entrenamiento y comparación de modelos", "",
         f"- **Dataset:** `{DATA_PATH.relative_to(BASE_DIR).as_posix()}` ({ctx['n_rows']:,} filas)",
         f"- **Experimento MLflow:** `{MLFLOW_EXPERIMENT_NAME}` (tracking URI: `{mlflow.get_tracking_uri()}`)",
         f"- **RANDOM_STATE:** {RANDOM_STATE}",
         f"- **Generado:** {datetime.now():%Y-%m-%d %H:%M:%S}", "",
         "## 1. Configuración", "", "### 1.1 Partición cronológica 70/30 (sin shuffle)", "",
         df_to_md(split_tbl), "", "### 1.2 Preprocesamiento y manejo de desbalanceo", "",
         f"- Filas duplicadas exactas conservadas: {ctx['n_duplicates']:,}. No se eliminaron outliers.",
         "- `ColumnTransformer` ajustado solo sobre entrenamiento (dentro del pipeline): "
         f"`{AMOUNT_COL}` -> `log1p` + `RobustScaler`; `{TIME_COL}` -> `RobustScaler`; `V1`-`V28` -> `passthrough`.",
         f"- **`{STRATEGY_WEIGHTS}`**: `class_weight=\"balanced\"` (LogisticRegression, DecisionTree, RandomForest); "
         "`sample_weight` balanceado en `fit` (Bagging, AdaBoost, GradientBoosting); "
         f"`scale_pos_weight` = {ctx['scale_pos_weight']:.4f} (XGBoost).",
         f"- **`{STRATEGY_HYBRID}`**: SMOTE (Class=1 -> {h['pos']:,}) + RandomUnderSampler (Class=0 -> {h['neg']:,}), "
         f"aplicados tras el preprocesamiento y solo sobre entrenamiento (configurado: {h['pos_cfg']:,} / {h['neg_cfg']:,}; "
         f"SMOTE `k_neighbors`={h['k_neighbors']}). La partición de prueba conserva su distribución real.",
         f"- **AVISO:** {KNN_OMITTED_NOTE}",
         "- Métricas calculadas con umbral 0.5 sobre `predict_proba`; AUC-ROC con `predict_proba[:, 1]`.",
         "- Criterio de selección: mayor `test_f1` (ante empate, prevalece la primera corrida ejecutada).",
         f"- Corridas completadas: {len(results)} de {n_planned}."]
    if failures:
        L += [f"- Corridas fallidas ({len(failures)}): " + "; ".join(failures)]
    L += ["", "## 2. Mejor resultado por algoritmo y estrategia", "",
          "Se muestra la mejor corrida (por `test_f1`) de cada combinación algoritmo/estrategia. "
          "`Δ F1` positivo indica mayor F1 en entrenamiento que en prueba.", "", df_to_md(summary_tbl), "",
          f"![Comparativa de algoritmos]({FIG_FILES['algos']})", "",
          "## 3. Modelo ganador", "",
          f"> **Ganador: {w['algoritmo']} - estrategia `{w['estrategia']}`** (test F1 = {w['test_f1']:.4f})", "",
          f"- **Algoritmo:** {w['algoritmo']}", f"- **Estrategia:** {w['estrategia']}",
          f"- **Hiperparámetros:** {w['hiperparametros']}",
          f"- **Corrida MLflow:** `{w['run_name']}` (run_id `{w['run_id']}`)", "",
          df_to_md(win_tbl), "", "Matriz de confusión en prueba y tiempos:", "", df_to_md(cm_tbl), "",
          f"![Matriz de confusión del ganador]({FIG_FILES['cm']})", ""]

    if has_knn_plot:
        knn = results[results["algoritmo"] == "kNN"].copy()
        knn["K"] = knn["params"].map(lambda p: p["n_neighbors"])
        knn = knn.sort_values("K")
        knn_tbl = pd.DataFrame({"K": knn["K"].to_numpy(),
                                "Error train": (1 - knn["train_accuracy"]).to_numpy(),
                                "Error test": (1 - knn["test_accuracy"]).to_numpy(),
                                "Train F1": knn["train_f1"].to_numpy(), "Test F1": knn["test_f1"].to_numpy()})
        L += ["## 4. kNN: tasa de error vs. K", "", df_to_md(knn_tbl), "",
              f"![kNN error vs K]({FIG_FILES['knn']})", ""]

    L += ["## 5. Top 10 corridas por test F1", "", df_to_md(top_tbl), "",
          "## 6. Observaciones", "",
          f"- Ganador: {w['algoritmo']} / {w['estrategia']} con test F1 = {w['test_f1']:.4f}, "
          f"precision = {w['test_precision']:.4f}, recall = {w['test_recall']:.4f}.",
          f"- Mayor brecha train - test de F1 entre los mejores de cada algoritmo: {g['algoritmo']} "
          f"({g['train_f1']:.4f} vs {g['test_f1']:.4f}, Δ = {g['train_f1'] - g['test_f1']:+.4f}).",
          f"- Estrategia de la mejor corrida por algoritmo: "
          + ", ".join(f"`{k}` en {v} algoritmo(s)" for k, v in strat_counts.items()) + ".", ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    sns.set_theme(style="whitegrid", context="notebook")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    ctx = build_context(load_and_split(DATA_PATH))
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    experiments = build_experiments()

    print("=" * 78)
    print("ENTRENAMIENTO Y COMPARACIÓN DE MODELOS")
    print("=" * 78)
    print(f"Filas: {ctx['n_rows']:,} (duplicados exactos conservados: {ctx['n_duplicates']:,})")
    print(f"Train: {len(ctx['y_train']):,} filas, Class=1: {int(ctx['y_train'].sum()):,} | "
          f"Test: {len(ctx['y_test']):,} filas, Class=1: {int(ctx['y_test'].sum()):,}")
    print(f"scale_pos_weight (XGBoost, {STRATEGY_WEIGHTS}): {ctx['scale_pos_weight']:.4f}")
    print(f"Híbrido: SMOTE Class=1 -> {ctx['hybrid']['pos']:,} | RandomUnderSampler Class=0 -> {ctx['hybrid']['neg']:,}")
    print(f"[AVISO] {KNN_OMITTED_NOTE}")
    print(f"Experimento MLflow: {MLFLOW_EXPERIMENT_NAME} | corridas planificadas: {len(experiments)}")
    print("-" * 78)

    rows, failures = [], []
    for i, (algo, strategy, params) in enumerate(experiments, 1):
        try:
            rows.append(run_experiment(i, len(experiments), algo, strategy, params, ctx))
        except Exception as exc:  # una corrida fallida no debe frenar el resto
            failures.append(f"{make_run_name(algo, strategy, params)} ({type(exc).__name__})")
            print(f"        !! Falló la corrida: {exc}", flush=True)
            traceback.print_exc()
    if not rows:
        raise SystemExit("No se completó ninguna corrida.")

    results = pd.DataFrame(rows).sort_values("test_f1", ascending=False, kind="stable").reset_index(drop=True)
    best_pair = results.drop_duplicates(["algoritmo", "estrategia"])  # ya ordenado por test_f1 desc
    best_algo = results.drop_duplicates("algoritmo")
    winner = results.iloc[0]

    save_comparison_csv(results)
    has_knn_plot = plot_knn(results)
    plot_algorithm_comparison(best_algo)
    plot_confusion_matrix(int(winner["tn"]), int(winner["fp"]), int(winner["fn"]), int(winner["tp"]),
                          f"Ganador: {winner['run_name']}\nMatriz de confusión (test)", OUT_DIR / FIG_FILES["cm"])
    REPORT_PATH.write_text(build_report(ctx, results, best_pair, best_algo, winner, failures,
                                        len(experiments), has_knn_plot), encoding="utf-8")

    # Corrida resumen con los artefactos globales
    with mlflow.start_run(run_name="resumen_comparativa"):
        mlflow.set_tag("tipo", "resumen")
        mlflow.log_params({"ganador_run_name": winner["run_name"], "ganador_algoritmo": winner["algoritmo"],
                           "ganador_estrategia": winner["estrategia"], "split": SPLIT_NAME})
        for f in (CSV_PATH, REPORT_PATH, *(OUT_DIR / n for n in FIG_FILES.values() if (OUT_DIR / n).exists())):
            mlflow.log_artifact(str(f))

    print("\n" + "=" * 78)
    print("TOP 5 POR test_f1")
    print("=" * 78)
    cols = ["run_name", "test_f1", "test_precision", "test_recall", "train_f1"]
    print(results[cols].head(5).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n" + "=" * 78)
    print(f"GANADOR: {winner['algoritmo']} | {winner['estrategia']} | {winner['hiperparametros']}")
    print(f"  test_f1={winner['test_f1']:.4f}  precision={winner['test_precision']:.4f}  "
          f"recall={winner['test_recall']:.4f}  AUC-ROC={winner['test_roc_auc']:.4f}")
    print(f"  TP={int(winner['tp'])}  FP={int(winner['fp'])}  FN={int(winner['fn'])}  TN={int(winner['tn'])}")
    print("=" * 78)
    if failures:
        print(f"[AVISO] Corridas fallidas: {', '.join(failures)}")
    print(f"Archivos en {OUT_DIR.relative_to(BASE_DIR).as_posix()}/: {CSV_PATH.name}, {REPORT_PATH.name}, "
          f"{', '.join(FIG_FILES.values())}")
    print(f"Tiempo total: {(time.perf_counter() - t_start) / 60:.1f} min")
    print(f"\nPara abrir la interfaz de MLflow, ejecutá desde {Path.cwd()}:\n    mlflow ui")
    print(f"(tracking URI: {mlflow.get_tracking_uri()})\n")


if __name__ == "__main__":
    main()