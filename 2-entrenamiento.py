#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_entrenamiento_mlflow.py - Entrenamiento, selección por AUPRC, ajuste de umbral por F1 y
evaluación final en test para clasificación binaria sobre un dataset altamente desbalanceado.

Flujo (partición cronológica 55% train / 15% val / 30% test, sin shuffle):
  Fase 1. Entrena las 42 combinaciones SOLO con train y las evalúa en train y val.
          El ganador es el de mayor `val_auprc` (empate: mayor `val_f1`, luego la primera corrida).
  Fase 2. Con las probabilidades del ganador en val, elige `best_threshold` (máximo F1) y arma
          la tabla de trade-off de umbrales.
  Fase 3. Evalúa UNA sola vez el ganador (sin reentrenar) en test con `best_threshold`.
  El bloque de test nunca se usa para elegir modelo ni umbral.

Uso:
    python 02_entrenamiento_mlflow.py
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
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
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
TRAIN_FRACTION = 0.55        # train: primer 55% (ajuste de preprocesamiento y remuestreo)
TEST_START_FRACTION = 0.70   # test: último 30% (mismo bloque final que el split 70/30 previo)
                             # val: el 15% intermedio [0.55, 0.70)
SPLIT_NAME = "cronologico_55_15_30"
PHASE_TAG = "split_55_15_30_auprc"   # distingue estas corridas de las del split 70/30

DEFAULT_THRESHOLD = 0.50
PRECISION_TARGETS = (0.90, 0.80)     # escenarios "máximo Recall con Precision >= x"
RECALL_TARGET = 0.85                 # escenario "máxima Precision con Recall >= x"

MLFLOW_EXPERIMENT_NAME = "clasificacion_creditcard"
OUT_DIR = BASE_DIR / "salida_modelos"
CSV_PATH = OUT_DIR / "comparativa_modelos.csv"
THRESHOLDS_CSV_PATH = OUT_DIR / "umbrales_ganador_validacion.csv"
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
    "pr": "03_curva_pr_ganador.png",
    "cm": "04_matriz_confusion_ganador_test.png",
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

RATE_KEYS = ("accuracy", "precision", "recall", "f1", "specificity", "auprc", "roc_auc")
COUNT_KEYS = ("tp", "fp", "fn", "tn")

KNN_OMITTED_NOTE = ("KNeighborsClassifier se omite en la estrategia 'pesos_clase': "
                    "no admite class_weight ni sample_weight.")


# ---------------------------------------------------------------------------
# Utilidades de formato
# ---------------------------------------------------------------------------
def fmt(v) -> str:
    if not isinstance(v, str) and pd.isna(v):
        return "—"
    if isinstance(v, (bool, np.bool_)):
        return "Sí" if v else "No"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        return f"{v:,.2f}" if abs(v) >= 1000 else f"{v:.4f}"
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
    """Carga, ordena por Time (estable) y parte 55/15/30 sin shuffle. No elimina duplicados ni outliers."""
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
    n_val_end = int(len(df) * TEST_START_FRACTION)

    X, y = df[FEATURE_COLS], df[TARGET].to_numpy()
    data = {"X_train": X.iloc[:n_train], "y_train": y[:n_train],
            "X_val": X.iloc[n_train:n_val_end], "y_val": y[n_train:n_val_end],
            "X_test": X.iloc[n_val_end:], "y_test": y[n_val_end:],
            "n_rows": len(df), "n_duplicates": n_duplicates}
    for part in ("train", "val", "test"):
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
    """Ajusta los tamaños objetivo del enfoque híbrido al tamaño real de train (55%)."""
    n_pos, n_neg = int((y_train == 1).sum()), int((y_train == 0).sum())
    neg = min(HYBRID_NEG_SAMPLES, n_neg)          # el undersampling solo puede reducir
    pos = min(max(HYBRID_POS_SAMPLES, n_pos), neg)  # SMOTE solo puede aumentar; no superar a Class=0
    if (pos, neg) != (HYBRID_POS_SAMPLES, HYBRID_NEG_SAMPLES):
        print(f"[AVISO] Tamaños híbridos ajustados a train: Class=1 {HYBRID_POS_SAMPLES} -> {pos} "
              f"(train tiene {n_pos}), Class=0 {HYBRID_NEG_SAMPLES} -> {neg} (train tiene {n_neg}).")
    return {"pos_cfg": HYBRID_POS_SAMPLES, "neg_cfg": HYBRID_NEG_SAMPLES, "pos": pos, "neg": neg,
            "k_neighbors": max(1, min(5, n_pos - 1))}


def build_context(data: dict) -> dict:
    """Todo lo dependiente de las etiquetas se calcula solo con el 55% de entrenamiento."""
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
        # Los samplers solo actúan en fit (sobre train ya preprocesado); val/test no se remuestrean.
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
# Métricas
# ---------------------------------------------------------------------------
def predict_proba_timed(pipe, X) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    proba = pipe.predict_proba(X)[:, 1]
    return proba, time.perf_counter() - t0


def threshold_scores(y, proba, threshold: float) -> dict:
    """Métricas dependientes del umbral (predicción positiva si proba >= umbral)."""
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, y_pred, labels=[0, 1]).ravel())
    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def full_scores(y, proba, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Métricas por umbral + AUPRC (average_precision_score) y AUC-ROC, que no dependen del umbral."""
    return {**threshold_scores(y, proba, threshold),
            "auprc": average_precision_score(y, proba), "roc_auc": roc_auc_score(y, proba)}


def prefixed(scores: dict, prefix: str, keys=RATE_KEYS) -> dict:
    return {f"{prefix}_{k}": float(scores[k]) for k in keys}


# ---------------------------------------------------------------------------
# Ajuste de umbral (Fase 2)
# ---------------------------------------------------------------------------
def tune_threshold(y_val, proba) -> tuple[float, pd.DataFrame]:
    """Elige `best_threshold` por máximo F1 en validación y arma la tabla de trade-off."""
    precision, recall, thresholds = precision_recall_curve(y_val, proba)
    if len(thresholds) != len(precision) - 1:
        raise ValueError("precision_recall_curve devolvió longitudes inesperadas.")
    p, r = precision[:-1], recall[:-1]            # el último punto (P=1, R=0) no tiene umbral asociado
    denom = p + r
    f1 = np.divide(2 * p * r, denom, out=np.zeros_like(denom), where=denom > 0)  # evita 0/0
    best_threshold = float(thresholds[int(np.argmax(f1))])  # ante empate: el umbral más bajo

    def pick(mask: np.ndarray, primary: np.ndarray, secondary: np.ndarray):
        """Umbral que maximiza `primary` (desempate por `secondary`) dentro de `mask`; None si no hay."""
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return None
        return float(thresholds[idx[np.lexsort((secondary[idx], primary[idx]))[-1]]])

    scenarios = [("Umbral por defecto (0.50)", DEFAULT_THRESHOLD),
                 ("Óptimo por máximo F1", best_threshold)]
    for target in PRECISION_TARGETS:
        scenarios.append((f"Máx. Recall con Precision ≥ {target:.2f}", pick(p >= target, r, p)))
    scenarios.append((f"Máx. Precision con Recall ≥ {RECALL_TARGET:.2f}", pick(r >= RECALL_TARGET, p, r)))

    rows = []
    for name, th in scenarios:
        if th is None:
            rows.append({"escenario": name, "umbral": np.nan, "precision": np.nan, "recall": np.nan, "f1": np.nan,
                         "tp": np.nan, "fp": np.nan, "fn": np.nan, "nota": "No alcanzable en validación"})
            continue
        s = threshold_scores(y_val, proba, th)
        rows.append({"escenario": name, "umbral": th, "precision": s["precision"], "recall": s["recall"],
                     "f1": s["f1"], "tp": s["tp"], "fp": s["fp"], "fn": s["fn"], "nota": ""})
    table = pd.DataFrame(rows).astype({"tp": "Int64", "fp": "Int64", "fn": "Int64"})
    return best_threshold, table


# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------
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


def plot_knn(results: pd.DataFrame) -> bool:
    knn = results[results["algoritmo"] == "kNN"].copy()
    if knn.empty:
        return False
    knn["k"] = knn["params"].map(lambda p: p["n_neighbors"])
    knn = knn.sort_values("k")
    ks = knn["k"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    ax.plot(ks, 1 - knn["train_accuracy"], marker="o", color="#4C72B0", label="Entrenamiento")
    ax.plot(ks, 1 - knn["val_accuracy"], marker="o", color="#C44E52", label="Validación")
    ax.set_ylabel("Tasa de error (1 - accuracy)")
    ax.set_title("Tasa de error vs. K")
    ax = axes[1]
    ax.plot(ks, knn["val_auprc"], marker="o", color="#55A868", label="val_auprc")
    ax.plot(ks, knn["val_f1"], marker="s", color="#DD8452", label="val_f1")
    ax.set_ylabel("Valor en validación")
    ax.set_title("AUPRC y F1-Score en validación vs. K")
    for ax in axes:
        ax.set_xticks(ks)
        ax.set_xlabel("K (número de vecinos)")
        ax.legend()
    fig.suptitle(f"kNN ({STRATEGY_HYBRID})", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_DIR / FIG_FILES["knn"], dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_algorithm_comparison(best_algo: pd.DataFrame) -> None:
    data = best_algo.sort_values("val_auprc", ascending=False)
    labels = [f"{a}\n({s})" for a, s in zip(data["algoritmo"], data["estrategia"])]
    metrics = [("val_auprc", "AUPRC", "#4C72B0"), ("val_f1", "F1-Score", "#55A868"),
               ("val_precision", "Precision", "#DD8452"), ("val_recall", "Recall", "#8172B3")]
    x, w = np.arange(len(data)), 0.2

    fig, ax = plt.subplots(figsize=(16, 7))
    for k, (col, label, color) in enumerate(metrics):
        bars = ax.bar(x + (k - 1.5) * w, data[col], w, label=label, color=color)
        ax.bar_label(bars, fmt="%.2f", rotation=90, padding=3, fontsize=8)
    ax.set_xticks(x, labels, fontsize=9)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Valor en validación")
    ax.set_title("Mejor corrida de cada algoritmo (según val AUPRC) - métricas en validación (umbral 0.50)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / FIG_FILES["algos"], dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_pr_curve(y_val, proba, best_threshold: float, run_name: str, path: Path) -> None:
    precision, recall, _ = precision_recall_curve(y_val, proba)
    auprc = average_precision_score(y_val, proba)
    prevalence = float(np.mean(y_val))

    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.plot(recall, precision, color="#4C72B0", lw=2, label=f"Curva PR (AUPRC = {auprc:.4f})")
    ax.axhline(prevalence, ls="--", color="gray", label=f"Línea base: prevalencia = {prevalence:.4f}")
    points = [(DEFAULT_THRESHOLD, "Umbral 0.50", "o", "#DD8452", 10),
              (best_threshold, f"Umbral óptimo F1 = {best_threshold:.4f}", "*", "#C44E52", 18)]
    for th, name, marker, color, size in points:
        s = threshold_scores(y_val, proba, th)
        ax.plot(s["recall"], s["precision"], marker, ms=size, color=color, mec="black", ls="",
                label=f"{name}\n(P={s['precision']:.3f}, R={s['recall']:.3f}, F1={s['f1']:.3f})")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(textwrap.fill(f"Curva Precision-Recall en validación - {run_name}", 60), fontsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------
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
# Fase 1: corrida individual (solo train y val)
# ---------------------------------------------------------------------------
def run_experiment(idx: int, total: int, algo: str, strategy: str, params: dict, ctx: dict):
    run_name = make_run_name(algo, strategy, params)
    full_params = {**FIXED_PARAMS[algo], **params}
    print(f"[{idx:>2}/{total}] Entrenando {algo} | {strategy} | {param_str(params)} ...", flush=True)

    pipe = build_pipeline(build_model(algo, params, strategy, ctx["scale_pos_weight"]), strategy, ctx["hybrid"])
    fit_params = {}
    if strategy == STRATEGY_WEIGHTS and algo in SAMPLE_WEIGHT_ALGOS:
        fit_params["clf__sample_weight"] = ctx["sample_weights"]  # prefijo del paso del modelo

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("fase", PHASE_TAG)
        mlflow.set_tag("tipo", "seleccion_validacion")

        t0 = time.perf_counter()
        pipe.fit(ctx["X_train"], ctx["y_train"], **fit_params)
        train_time = time.perf_counter() - t0

        train_proba, _ = predict_proba_timed(pipe, ctx["X_train"])
        val_proba, val_time = predict_proba_timed(pipe, ctx["X_val"])
        train_s = full_scores(ctx["y_train"], train_proba)
        val_s = full_scores(ctx["y_val"], val_proba)
        metrics = {**prefixed(train_s, "train"), **prefixed(val_s, "val"),
                   **{f"val_{k}": int(val_s[k]) for k in COUNT_KEYS},
                   "delta_auprc": train_s["auprc"] - val_s["auprc"],
                   "train_time_sec": train_time, "val_predict_time_sec": val_time}

        mlflow.log_params({
            "algoritmo": algo, "estrategia_desbalanceo": strategy, "split": SPLIT_NAME,
            "random_state": RANDOM_STATE, "detalle_desbalanceo": imbalance_detail(algo, strategy, ctx),
            "n_train": len(ctx["y_train"]), "n_val": len(ctx["y_val"]),
            **{k: str(v) for k, v in full_params.items()},
        })
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})

        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / f"matriz_confusion_val_{run_name}.png"
            plot_confusion_matrix(val_s["tn"], val_s["fp"], val_s["fn"], val_s["tp"],
                                  f"{run_name}\nMatriz de confusión (validación, umbral 0.50)", png)
            mlflow.log_artifact(str(png))
        if LOG_MODELS:
            log_sklearn_model(pipe, ctx["X_train"].head(5))
        run_id = run.info.run_id

    print(f"        -> val_auprc={metrics['val_auprc']:.4f} | val_f1={metrics['val_f1']:.4f} | "
          f"delta_auprc={metrics['delta_auprc']:+.4f} | entrenamiento={train_time:.1f}s", flush=True)
    row = {"run_idx": idx, "algoritmo": algo, "estrategia": strategy, "run_name": run_name,
           "hiperparametros": param_str(full_params), "params": params, **metrics, "run_id": run_id}
    return row, pipe


# ---------------------------------------------------------------------------
# Fase 3: corrida final dedicada al ganador
# ---------------------------------------------------------------------------
def log_final_run(winner: pd.Series, best_threshold: float, val_best: dict, test_best: dict, test_05: dict,
                  test_time: float, pipe, ctx: dict) -> str:
    full_params = {**FIXED_PARAMS[winner["algoritmo"]], **winner["params"]}
    metrics = {k: float(winner[k]) for k in winner.index if k.startswith("val_")}
    metrics.update({f"val_{k}_th_opt": float(val_best[k]) for k in ("precision", "recall", "f1")})
    metrics.update({f"test_{k}": float(test_best[k]) for k in ("auprc", "roc_auc", "f1", "precision", "recall",
                                                                "accuracy", "specificity")})
    metrics.update({k: float(test_best[k]) for k in COUNT_KEYS})
    metrics.update({"test_predict_time_sec": test_time, "test_f1_th05": float(test_05["f1"]),
                    "test_precision_th05": float(test_05["precision"]), "test_recall_th05": float(test_05["recall"])})

    with mlflow.start_run(run_name=f"GANADOR_{winner['run_name']}_th_opt") as run:
        mlflow.set_tag("fase", PHASE_TAG)
        mlflow.set_tag("tipo", "evaluacion_final_test")
        mlflow.log_params({
            "algoritmo": winner["algoritmo"], "estrategia_desbalanceo": winner["estrategia"], "split": SPLIT_NAME,
            "random_state": RANDOM_STATE, "detalle_desbalanceo": imbalance_detail(winner["algoritmo"], winner["estrategia"], ctx),
            "n_train": len(ctx["y_train"]), "n_val": len(ctx["y_val"]), "n_test": len(ctx["y_test"]),
            **{k: str(v) for k, v in full_params.items()},
            "best_threshold": best_threshold, "selection_metric": "val_auprc", "threshold_metric": "val_f1",
            "run_origen": winner["run_name"], "run_origen_id": winner["run_id"],
        })
        mlflow.log_metrics(metrics)
        for name in (FIG_FILES["pr"], FIG_FILES["cm"], THRESHOLDS_CSV_PATH.name):
            mlflow.log_artifact(str(OUT_DIR / name))
        if LOG_MODELS:
            log_sklearn_model(pipe, ctx["X_train"].head(5))
        return run.info.run_id


# ---------------------------------------------------------------------------
# Resultados globales
# ---------------------------------------------------------------------------
def save_comparison_csv(results: pd.DataFrame) -> None:
    id_cols = ["algoritmo", "estrategia", "run_name", "hiperparametros"]
    key_cols = ["val_auprc", "train_auprc", "delta_auprc", "val_f1", "val_precision", "val_recall", "val_roc_auc"]
    skip = {*id_cols, *key_cols, "params", "run_id"}
    rest = [c for c in results.columns if c not in skip]
    results[id_cols + key_cols + rest + ["run_id"]].round(6).to_csv(CSV_PATH, index=False, encoding="utf-8")


# ---------------------------------------------------------------------------
# Reporte
# ---------------------------------------------------------------------------
def build_report(ctx: dict, results: pd.DataFrame, best_pair: pd.DataFrame, best_algo: pd.DataFrame,
                 winner: pd.Series, final: dict, failures: list[str], n_planned: int, has_knn_plot: bool) -> str:
    h = ctx["hybrid"]
    th = final["best_threshold"]

    def split_row(name, use, X, y):
        return {"Conjunto": name, "Uso": use, "Filas": len(y), f"{TIME_COL} mín": X[TIME_COL].min(),
                f"{TIME_COL} máx": X[TIME_COL].max(), f"{TARGET}=1": int(y.sum()), f"% {TARGET}=1": 100 * y.mean()}

    split_tbl = pd.DataFrame([
        split_row("Entrenamiento (55%)", "Ajuste de preprocesamiento, remuestreo y modelos", ctx["X_train"], ctx["y_train"]),
        split_row("Validación (15%)", "Selección del ganador (AUPRC) y umbral (F1)", ctx["X_val"], ctx["y_val"]),
        split_row("Prueba (30%)", "Evaluación final del ganador (una sola vez)", ctx["X_test"], ctx["y_test"]),
    ])

    def overfit_cols(df):
        return {"Train AUPRC": df["train_auprc"], "Val AUPRC": df["val_auprc"],
                "Δ AUPRC (train - val)": df["delta_auprc"], "Val F1": df["val_f1"],
                "Val Precision": df["val_precision"], "Val Recall": df["val_recall"]}

    tbl = best_pair.copy()  # ya ordenado por val_auprc desc
    best_names = set(best_algo["run_name"])
    summary_tbl = pd.DataFrame({
        "Algoritmo": tbl["algoritmo"], "Estrategia": tbl["estrategia"], "Hiperparámetros": tbl["hiperparametros"],
        **overfit_cols(tbl), "Val AUC-ROC": tbl["val_roc_auc"],
        "Mejor del algoritmo": ["Sí" if r in best_names else "" for r in tbl["run_name"]],
    })

    thr_tbl = final["thresholds"].rename(columns={
        "escenario": "Escenario", "umbral": "Umbral", "precision": "Precision", "recall": "Recall",
        "f1": "F1-Score", "tp": "TP", "fp": "FP", "fn": "FN", "nota": "Nota"})

    t05, tb = final["test_05"], final["test_best"]
    metric_rows = [("AUPRC", "auprc"), ("AUC-ROC", "roc_auc"), ("Accuracy", "accuracy"), ("Precision", "precision"),
                   ("Recall", "recall"), ("F1-Score", "f1"), ("Specificity", "specificity"),
                   ("TP", "tp"), ("FP", "fp"), ("FN", "fn"), ("TN", "tn")]
    test_tbl = pd.DataFrame({"Métrica": [m for m, _ in metric_rows],
                             "Umbral 0.50": [t05[k] for _, k in metric_rows],
                             f"Umbral óptimo ({th:.4f})": [tb[k] for _, k in metric_rows]})
    time_tbl = pd.DataFrame({"Tiempo de entrenamiento (s)": [winner["train_time_sec"]],
                             "Tiempo de predicción en prueba (s)": [final["test_time"]]})

    top10 = results.head(10)
    top_tbl = pd.DataFrame({"#": np.arange(1, len(top10) + 1), "Corrida": top10["run_name"].to_numpy(),
                            **{k: v.to_numpy() for k, v in overfit_cols(top10).items()}})

    g = best_algo.loc[best_algo["delta_auprc"].idxmax()]
    strat_counts = best_algo["estrategia"].value_counts()

    L = ["# Reporte de entrenamiento y comparación de modelos", "",
         f"- **Dataset:** `{DATA_PATH.relative_to(BASE_DIR).as_posix()}` ({ctx['n_rows']:,} filas)",
         f"- **Experimento MLflow:** `{MLFLOW_EXPERIMENT_NAME}` (tracking URI: `{mlflow.get_tracking_uri()}`; "
         f"tag `fase={PHASE_TAG}`)",
         f"- **RANDOM_STATE:** {RANDOM_STATE}",
         f"- **Generado:** {datetime.now():%Y-%m-%d %H:%M:%S}", "",
         "## 1. Configuración", "", "### 1.1 Partición cronológica 55/15/30 (sin shuffle)", "",
         df_to_md(split_tbl), "", "### 1.2 Preprocesamiento, desbalanceo y criterios de selección", "",
         f"- Filas duplicadas exactas conservadas: {ctx['n_duplicates']:,}. No se eliminaron outliers.",
         "- `ColumnTransformer` ajustado solo sobre entrenamiento (dentro del pipeline): "
         f"`{AMOUNT_COL}` -> `log1p` + `RobustScaler`; `{TIME_COL}` -> `RobustScaler`; `V1`-`V28` -> `passthrough`.",
         f"- **`{STRATEGY_WEIGHTS}`**: `class_weight=\"balanced\"` (LogisticRegression, DecisionTree, RandomForest); "
         "`sample_weight` balanceado en `fit` (Bagging, AdaBoost, GradientBoosting); "
         f"`scale_pos_weight` = {ctx['scale_pos_weight']:.4f} (XGBoost). Todos calculados solo con el 55% de entrenamiento.",
         f"- **`{STRATEGY_HYBRID}`**: SMOTE (Class=1 -> {h['pos']:,}) + RandomUnderSampler (Class=0 -> {h['neg']:,}), "
         f"aplicados tras el preprocesamiento y solo sobre entrenamiento (configurado: {h['pos_cfg']:,} / {h['neg_cfg']:,}; "
         f"SMOTE `k_neighbors`={h['k_neighbors']}). Validación y prueba conservan su distribución real.",
         f"- **AVISO:** {KNN_OMITTED_NOTE}",
         "- Métricas de la Fase 1 con umbral 0.5 sobre `predict_proba`; AUPRC con `average_precision_score` y "
         "AUC-ROC con `predict_proba[:, 1]`.",
         "- **Selección del ganador:** mayor `val_auprc` (empate: mayor `val_f1`, luego la primera corrida ejecutada).",
         "- **Umbral:** `best_threshold` = umbral que maximiza el F1-Score en validación (solo para el ganador).",
         "- **Test:** solo se usa para la evaluación final del ganador, sin reentrenarlo.",
         f"- Corridas completadas: {len(results)} de {n_planned}."]
    if failures:
        L += [f"- Corridas fallidas ({len(failures)}): " + "; ".join(failures)]
    L += ["", "## 2. Mejor resultado por algoritmo y estrategia", "",
          "Se muestra la mejor corrida (por `val_auprc`) de cada combinación algoritmo/estrategia. "
          "`Δ AUPRC` positivo indica mayor AUPRC en entrenamiento que en validación (señal de sobreajuste).", "",
          df_to_md(summary_tbl), "", f"![Comparativa de algoritmos]({FIG_FILES['algos']})", "",
          "## 3. Modelo ganador", "",
          f"> **Ganador: {winner['algoritmo']} - estrategia `{winner['estrategia']}`** "
          f"(val AUPRC = {winner['val_auprc']:.4f}; umbral óptimo = {th:.4f})", "",
          f"- **Algoritmo:** {winner['algoritmo']}", f"- **Estrategia:** {winner['estrategia']}",
          f"- **Hiperparámetros:** {winner['hiperparametros']}",
          f"- **Corrida de selección:** `{winner['run_name']}` (run_id `{winner['run_id']}`)",
          f"- **Corrida final en MLflow:** `GANADOR_{winner['run_name']}_th_opt` (run_id `{final['run_id']}`)", "",
          "### 3.1 Trade-off de umbrales en validación", "",
          "Umbrales evaluados sobre el 15% de validación (nunca sobre test). Si una restricción no es alcanzable, se indica en `Nota`.", "",
          df_to_md(thr_tbl), "", f"![Curva Precision-Recall del ganador]({FIG_FILES['pr']})", "",
          "### 3.2 Evaluación final en test (30%)", "",
          f"Pipeline entrenado solo con el 55% inicial (sin reentrenar). Comparativa entre el umbral 0.50 y `best_threshold` = {th:.4f}. "
          "AUPRC y AUC-ROC no dependen del umbral.", "", df_to_md(test_tbl), "", df_to_md(time_tbl), "",
          f"![Matriz de confusión del ganador en test]({FIG_FILES['cm']})", ""]

    if has_knn_plot:
        knn = results[results["algoritmo"] == "kNN"].copy()
        knn["K"] = knn["params"].map(lambda p: p["n_neighbors"])
        knn = knn.sort_values("K")
        knn_tbl = pd.DataFrame({"K": knn["K"].to_numpy(),
                                "Error train": (1 - knn["train_accuracy"]).to_numpy(),
                                "Error val": (1 - knn["val_accuracy"]).to_numpy(),
                                "Val AUPRC": knn["val_auprc"].to_numpy(), "Val F1": knn["val_f1"].to_numpy()})
        L += ["## 4. kNN: tasa de error vs. K", "", df_to_md(knn_tbl), "",
              f"![kNN error vs K]({FIG_FILES['knn']})", ""]

    L += ["## 5. Top 10 corridas por val AUPRC", "", df_to_md(top_tbl), "",
          "## 6. Observaciones", "",
          f"- Ganador: {winner['algoritmo']} / {winner['estrategia']} con val AUPRC = {winner['val_auprc']:.4f} "
          f"(train AUPRC = {winner['train_auprc']:.4f}, Δ = {winner['delta_auprc']:+.4f}).",
          f"- Ajuste de umbral en test: F1 {t05['f1']:.4f} -> {tb['f1']:.4f} ({tb['f1'] - t05['f1']:+.4f}), "
          f"Precision {t05['precision']:.4f} -> {tb['precision']:.4f}, Recall {t05['recall']:.4f} -> {tb['recall']:.4f}; "
          f"FP {t05['fp']:,} -> {tb['fp']:,}, FN {t05['fn']:,} -> {tb['fn']:,}.",
          f"- Mayor brecha train - val de AUPRC entre los mejores de cada algoritmo: {g['algoritmo']} "
          f"({g['train_auprc']:.4f} vs {g['val_auprc']:.4f}, Δ = {g['delta_auprc']:+.4f}).",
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
    y_train, y_val, y_test = ctx["y_train"], ctx["y_val"], ctx["y_test"]
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    experiments = build_experiments()

    print("=" * 78)
    print("FASE 1 - ENTRENAMIENTO Y SELECCIÓN POR AUPRC EN VALIDACIÓN (split 55/15/30)")
    print("=" * 78)
    print(f"Filas: {ctx['n_rows']:,} (duplicados exactos conservados: {ctx['n_duplicates']:,})")
    print(f"Train: {len(y_train):,} filas, Class=1: {int(y_train.sum()):,} | "
          f"Val: {len(y_val):,} filas, Class=1: {int(y_val.sum()):,} | "
          f"Test: {len(y_test):,} filas, Class=1: {int(y_test.sum()):,} (no se usa en esta fase)")
    print(f"scale_pos_weight (XGBoost, {STRATEGY_WEIGHTS}): {ctx['scale_pos_weight']:.4f}")
    print(f"Híbrido: SMOTE Class=1 -> {ctx['hybrid']['pos']:,} | RandomUnderSampler Class=0 -> {ctx['hybrid']['neg']:,}")
    print(f"[AVISO] {KNN_OMITTED_NOTE}")
    print(f"Experimento MLflow: {MLFLOW_EXPERIMENT_NAME} (tag fase={PHASE_TAG}) | corridas planificadas: {len(experiments)}")
    print("-" * 78)

    rows, failures = [], []
    best_key, best_idx, best_pipe = None, None, None
    for i, (algo, strategy, params) in enumerate(experiments, 1):
        try:
            row, pipe = run_experiment(i, len(experiments), algo, strategy, params, ctx)
        except Exception as exc:  # una corrida fallida no debe frenar el resto
            failures.append(f"{make_run_name(algo, strategy, params)} ({type(exc).__name__})")
            print(f"        !! Falló la corrida: {exc}", flush=True)
            traceback.print_exc()
            continue
        rows.append(row)
        key = (row["val_auprc"], row["val_f1"])
        if best_key is None or key > best_key:  # comparación estricta: ante empate gana la primera corrida
            best_key, best_idx, best_pipe = key, i, pipe
    if not rows:
        raise SystemExit("No se completó ninguna corrida.")

    results = pd.DataFrame(rows).sort_values(["val_auprc", "val_f1", "run_idx"],
                                             ascending=[False, False, True]).reset_index(drop=True)
    best_pair = results.drop_duplicates(["algoritmo", "estrategia"])  # ya ordenado por val_auprc desc
    best_algo = results.drop_duplicates("algoritmo")
    winner = results[results["run_idx"] == best_idx].iloc[0]
    save_comparison_csv(results)

    print("\n" + "=" * 78)
    print("TOP 5 POR val_auprc")
    print("=" * 78)
    cols = ["run_name", "val_auprc", "val_f1", "val_precision", "val_recall", "delta_auprc"]
    print(results[cols].head(5).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nGANADOR: {winner['algoritmo']} | {winner['estrategia']} | {winner['hiperparametros']}")

    # ---- Fase 2: ajuste de umbral (solo validación) ----
    print("\n" + "=" * 78)
    print("FASE 2 - AJUSTE DE UMBRAL POR F1 EN VALIDACIÓN")
    print("=" * 78)
    val_proba = best_pipe.predict_proba(ctx["X_val"])[:, 1]
    best_threshold, thr_tbl = tune_threshold(y_val, val_proba)
    thr_tbl.to_csv(THRESHOLDS_CSV_PATH, index=False, encoding="utf-8")
    val_best = threshold_scores(y_val, val_proba, best_threshold)
    print(f"best_threshold = {best_threshold:.6f} -> val_f1 = {val_best['f1']:.4f} "
          f"(precision = {val_best['precision']:.4f}, recall = {val_best['recall']:.4f}) "
          f"| val_f1 con umbral 0.50 = {winner['val_f1']:.4f}")
    print(thr_tbl.to_string(index=False, na_rep="n/a", float_format=lambda x: f"{x:.4f}"))

    # ---- Fase 3: evaluación final en test (sin reentrenar) ----
    print("\n" + "=" * 78)
    print("FASE 3 - EVALUACIÓN FINAL EN TEST (30%)")
    print("=" * 78)
    test_proba, test_time = predict_proba_timed(best_pipe, ctx["X_test"])
    test_best = full_scores(y_test, test_proba, best_threshold)
    test_05 = full_scores(y_test, test_proba, DEFAULT_THRESHOLD)
    print(f"{'':>20}{'umbral 0.50':>14}{'umbral óptimo':>16}")
    for label, k in (("F1-Score", "f1"), ("Precision", "precision"), ("Recall", "recall")):
        print(f"{label:>20}{test_05[k]:>14.4f}{test_best[k]:>16.4f}")
    print(f"test_auprc={test_best['auprc']:.4f}  test_roc_auc={test_best['roc_auc']:.4f}  "
          f"accuracy={test_best['accuracy']:.4f}  specificity={test_best['specificity']:.4f}")
    print(f"TP={test_best['tp']}  FP={test_best['fp']}  FN={test_best['fn']}  TN={test_best['tn']}  "
          f"(predicción en test: {test_time:.2f}s)")

    has_knn_plot = plot_knn(results)
    plot_algorithm_comparison(best_algo)
    plot_pr_curve(y_val, val_proba, best_threshold, winner["run_name"], OUT_DIR / FIG_FILES["pr"])
    plot_confusion_matrix(test_best["tn"], test_best["fp"], test_best["fn"], test_best["tp"],
                          f"Ganador: {winner['run_name']}\nMatriz de confusión (test, umbral={best_threshold:.4f})",
                          OUT_DIR / FIG_FILES["cm"])

    final_run_id = log_final_run(winner, best_threshold, val_best, test_best, test_05, test_time, best_pipe, ctx)
    final = {"best_threshold": best_threshold, "thresholds": thr_tbl, "test_best": test_best, "test_05": test_05,
             "test_time": test_time, "run_id": final_run_id}
    REPORT_PATH.write_text(build_report(ctx, results, best_pair, best_algo, winner, final, failures,
                                        len(experiments), has_knn_plot), encoding="utf-8")

    # Corrida resumen con los artefactos globales
    with mlflow.start_run(run_name="resumen_comparativa"):
        mlflow.set_tag("fase", PHASE_TAG)
        mlflow.set_tag("tipo", "resumen")
        mlflow.log_params({"ganador_run_name": winner["run_name"], "ganador_algoritmo": winner["algoritmo"],
                           "ganador_estrategia": winner["estrategia"], "split": SPLIT_NAME,
                           "best_threshold": best_threshold})
        for f in (CSV_PATH, THRESHOLDS_CSV_PATH, REPORT_PATH,
                  *(OUT_DIR / n for n in FIG_FILES.values() if (OUT_DIR / n).exists())):
            mlflow.log_artifact(str(f))

    print("\n" + "=" * 78)
    if failures:
        print(f"[AVISO] Corridas fallidas: {', '.join(failures)}")
    print(f"Archivos en {OUT_DIR.relative_to(BASE_DIR).as_posix()}/: {CSV_PATH.name}, {THRESHOLDS_CSV_PATH.name}, "
          f"{REPORT_PATH.name}, {', '.join(FIG_FILES.values())}")
    print(f"Tiempo total: {(time.perf_counter() - t_start) / 60:.1f} min")
    print(f"\nPara abrir la interfaz de MLflow, ejecutá desde {Path.cwd()}:\n    mlflow ui")
    print(f"(tracking URI: {mlflow.get_tracking_uri()})\n")


if __name__ == "__main__":
    main()