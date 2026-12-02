#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_eda.py - Análisis Exploratorio de Datos (EDA) para clasificación binaria.

Lee `recursos/creditcard.csv` (solo lectura), analiza calidad, target, variable
temporal, escalas/outliers, correlaciones y diferencias entre clases, y genera en
`salida_eda/` cinco gráficos PNG y un reporte Markdown (`reporte_eda.md`).
No entrena modelos ni modifica el archivo original.

Uso:
    python 01_eda.py
"""
from __future__ import annotations

import re
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # backend sin interfaz gráfica
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "recursos" / "creditcard.csv"
TARGET = "Class"
TIME_COL = "Time"
AMOUNT_COL = "Amount"
V_PATTERN = r"V\d+"

OUT_DIR = BASE_DIR / "salida_eda"
REPORT_PATH = OUT_DIR / "reporte_eda.md"

CORR_THRESHOLD = 0.75      # |r| >= umbral => multicolinealidad alta
IQR_K = 1.5                # outliers por IQR
IQR_K_EXTREME = 3.0        # outliers extremos por IQR
N_TOP_V = 6                # variables V más correlacionadas con el target
TRAIN_FRACTION = 0.8       # partición cronológica de referencia
N_TIME_SEGMENTS = 5        # tramos cronológicos para tasa de clase positiva
DPI = 150

CLASS_COLORS = {0: "#4C72B0", 1: "#C44E52"}

FIG_FILES = {
    "target": "01_distribucion_target.png",
    "corr_target": "02_correlacion_con_target.png",
    "heatmap": "03_heatmap_correlaciones.png",
    "time_amount": "04_time_amount_por_clase.png",
    "top_vars": "05_top_variables_por_clase.png",
}


# ---------------------------------------------------------------------------
# Utilidades de formato
# ---------------------------------------------------------------------------
def fmt(v) -> str:
    """Formatea un valor para tablas Markdown."""
    if isinstance(v, (bool, np.bool_)):
        return "Sí" if v else "No"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "NaN"
        a = abs(v)
        if a != 0 and a < 1e-3:
            return f"{v:.2e}"
        if a >= 1000:
            return f"{v:,.2f}"
        return f"{v:.4f}"
    return str(v)


def df_to_md(df: pd.DataFrame) -> str:
    """Convierte un DataFrame a tabla Markdown (sin depender de `tabulate`)."""
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    aligns = ["---:" if pd.api.types.is_numeric_dtype(df[c]) else ":---" for c in cols]
    sep = "| " + " | ".join(aligns) + " |"
    rows = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


def short_list(items, n: int = 6) -> str:
    items = list(items)
    if len(items) <= n:
        return ", ".join(items)
    return f"{', '.join(items[:3])}, ..., {', '.join(items[-2:])}"


def console_table(df: pd.DataFrame) -> str:
    return df.to_string(index=False, float_format=lambda x: f"{x:,.4f}")


# ---------------------------------------------------------------------------
# Carga
# ---------------------------------------------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el dataset en: {path}")
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise KeyError(f"La variable objetivo '{TARGET}' no existe en el dataset.")
    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError(f"'{TARGET}' debe ser binaria con valores {{0, 1}}.")
    return df


# ---------------------------------------------------------------------------
# Análisis
# ---------------------------------------------------------------------------
def analyze_structure(df: pd.DataFrame) -> dict:
    n_rows, n_cols = df.shape

    groups: dict[str, list[str]] = {}
    for col, dt in df.dtypes.astype(str).items():
        groups.setdefault(dt, []).append(col)
    dtype_table = pd.DataFrame(
        [{"Tipo": dt, "N° columnas": len(c), "Columnas": short_list(c)} for dt, c in groups.items()]
    )

    null_counts = df.isna().sum()
    total_nulls = int(null_counts.sum())
    cols_with_nulls = null_counts[null_counts > 0]

    feature_cols = [c for c in df.columns if c != TARGET]
    cat_cols = df[feature_cols].select_dtypes(exclude="number").columns.tolist()

    if total_nulls == 0:
        null_notice = f"0 valores nulos en las {n_rows:,} filas x {n_cols} columnas. No se detectaron valores faltantes."
    else:
        detail = ", ".join(f"{c} ({n:,})" for c, n in cols_with_nulls.items())
        null_notice = f"{total_nulls:,} valores nulos en {len(cols_with_nulls)} columna(s): {detail}."

    if not cat_cols:
        cat_notice = (
            f"0 columnas categóricas/nominales entre los {len(feature_cols)} predictores: "
            f"todos son numéricos. `{TARGET}` es el objetivo binario (dtype {df[TARGET].dtype})."
        )
    else:
        cat_notice = (
            f"{len(cat_cols)} columna(s) no numérica(s) entre los predictores: {', '.join(cat_cols)}. "
            f"`{TARGET}` es el objetivo binario (dtype {df[TARGET].dtype})."
        )

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "memory_mb": df.memory_usage(deep=True).sum() / 1e6,
        "dtype_table": dtype_table,
        "total_nulls": total_nulls,
        "cat_cols": cat_cols,
        "null_notice": null_notice,
        "cat_notice": cat_notice,
    }


def analyze_duplicates(df: pd.DataFrame) -> dict:
    """Duplicados exactos: se cuenta cada fila repetida salvo su primera ocurrencia."""
    dup_mask = df.duplicated(keep="first")
    total_dup = int(dup_mask.sum())
    class_counts = df[TARGET].value_counts().sort_index()
    dup_by_class = df.loc[dup_mask, TARGET].value_counts().reindex(class_counts.index, fill_value=0)

    rows = []
    for cls, n_cls in class_counts.items():
        d = int(dup_by_class[cls])
        rows.append({
            "Grupo": f"{TARGET} = {cls}",
            "Filas": int(n_cls),
            "Duplicadas": d,
            "% sobre el grupo": 100 * d / n_cls,
            "% del total de duplicadas": 100 * d / total_dup if total_dup else 0.0,
        })
    rows.append({
        "Grupo": "Total",
        "Filas": len(df),
        "Duplicadas": total_dup,
        "% sobre el grupo": 100 * total_dup / len(df),
        "% del total de duplicadas": 100.0 if total_dup else 0.0,
    })
    return {"total": total_dup, "table": pd.DataFrame(rows), "by_class": dup_by_class,
            "pct_total": 100 * total_dup / len(df)}


def analyze_target(df: pd.DataFrame) -> dict:
    counts = df[TARGET].value_counts().sort_index()
    pcts = 100 * counts / len(df)
    maj, mino = counts.idxmax(), counts.idxmin()
    table = pd.DataFrame({
        "Clase": counts.index,
        "Conteo": counts.values,
        "Porcentaje (%)": pcts.values,
        "Rol": ["Mayoritaria" if c == maj else "Minoritaria" for c in counts.index],
    })
    return {"counts": counts, "pcts": pcts, "ratio": counts.max() / counts.min(),
            "majority": maj, "minority": mino, "table": table}


def analyze_time(df: pd.DataFrame) -> dict:
    t = df[TIME_COL]
    diffs = t.diff().dropna()
    q1, q3 = t.quantile(0.25), t.quantile(0.75)

    summary = pd.DataFrame({
        "Métrica": ["Mínimo", "Máximo", "Rango", "Media", "Mediana", "Desvío estándar",
                    "Q1", "Q3", "IQR", "Coef. de variación (std/media)"],
        "Valor": [t.min(), t.max(), t.max() - t.min(), t.mean(), t.median(), t.std(),
                  q1, q3, q3 - q1, t.std() / t.mean() if t.mean() else np.nan],
    })

    by_class = df.groupby(TARGET)[TIME_COL].describe()[["count", "min", "25%", "50%", "75%", "max", "mean", "std"]]
    by_class = by_class.rename(columns={"count": "n", "min": "Mín", "25%": "Q1", "50%": "Mediana",
                                        "75%": "Q3", "max": "Máx", "mean": "Media", "std": "Desvío"})
    by_class["n"] = by_class["n"].astype(int)
    by_class = by_class.reset_index().rename(columns={TARGET: "Clase"})

    # Tasa de clase positiva por orden cronológico
    ordered = df.sort_values(TIME_COL, kind="stable")[[TIME_COL, TARGET]]
    n = len(ordered)
    edges = np.linspace(0, n, N_TIME_SEGMENTS + 1).astype(int)
    seg_rows = []
    for i in range(N_TIME_SEGMENTS):
        seg = ordered.iloc[edges[i]:edges[i + 1]]
        pos = int(seg[TARGET].sum())
        seg_rows.append({"Tramo": f"{i + 1}/{N_TIME_SEGMENTS}", "Filas": len(seg),
                         f"{TIME_COL} mín": seg[TIME_COL].min(), f"{TIME_COL} máx": seg[TIME_COL].max(),
                         f"Filas {TARGET}=1": pos, f"% {TARGET}=1": 100 * pos / len(seg)})
    cut = int(n * TRAIN_FRACTION)
    train, test = ordered.iloc[:cut], ordered.iloc[cut:]

    return {
        "summary": summary,
        "by_class": by_class,
        "is_monotonic": bool(t.is_monotonic_increasing),
        "n_decreasing": int((diffs < 0).sum()),
        "n_ties": int((diffs == 0).sum()),
        "segments": pd.DataFrame(seg_rows),
        "train_pos": int(train[TARGET].sum()), "train_n": len(train),
        "test_pos": int(test[TARGET].sum()), "test_n": len(test),
        "min": t.min(), "max": t.max(),
    }


def analyze_numeric(df: pd.DataFrame, predictors: list[str]) -> dict:
    d = df[predictors].describe().T
    stats = pd.DataFrame({
        "Media": d["mean"], "Mediana": d["50%"], "Desvío": d["std"], "Mín": d["min"],
        "Q1": d["25%"], "Q3": d["75%"], "Máx": d["max"], "IQR": d["75%"] - d["25%"],
    })
    stats["Rango"] = stats["Máx"] - stats["Mín"]

    v_cols = [c for c in predictors if re.fullmatch(V_PATTERN, c)]
    scale_rows = []
    for c in (TIME_COL, AMOUNT_COL):
        if c in stats.index:
            scale_rows.append({"Variable": c, "Desvío": stats.loc[c, "Desvío"],
                               "Rango": stats.loc[c, "Rango"], "Mediana": stats.loc[c, "Mediana"]})
    for label, fn in (("mediana", np.median), ("mínimo", np.min), ("máximo", np.max)):
        scale_rows.append({"Variable": f"V1-V28 ({label} entre variables)",
                           "Desvío": fn(stats.loc[v_cols, "Desvío"]),
                           "Rango": fn(stats.loc[v_cols, "Rango"]),
                           "Mediana": fn(stats.loc[v_cols, "Mediana"])})
    v_med_std = float(np.median(stats.loc[v_cols, "Desvío"]))
    ratios = {c: stats.loc[c, "Desvío"] / v_med_std for c in (TIME_COL, AMOUNT_COL) if c in stats.index}

    return {"stats": stats.reset_index().rename(columns={"index": "Variable"}),
            "scale_table": pd.DataFrame(scale_rows), "std_ratios": ratios,
            "v_cols": v_cols, "v_median_std": v_med_std}


def analyze_outliers(df: pd.DataFrame, predictors: list[str]) -> pd.DataFrame:
    k1, k2 = IQR_K, IQR_K_EXTREME
    rows = []
    for c in predictors:
        s = df[c]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        n1 = int(((s < q1 - k1 * iqr) | (s > q3 + k1 * iqr)).sum())
        n2 = int(((s < q1 - k2 * iqr) | (s > q3 + k2 * iqr)).sum())
        rows.append({"Variable": c, "Límite inf.": q1 - k1 * iqr, "Límite sup.": q3 + k1 * iqr,
                     f"Outliers ({k1}xIQR)": n1, f"% ({k1}xIQR)": 100 * n1 / len(s),
                     f"Extremos ({k2}xIQR)": n2, f"% ({k2}xIQR)": 100 * n2 / len(s)})
    return pd.DataFrame(rows).sort_values(f"% ({k1}xIQR)", ascending=False).reset_index(drop=True)


def analyze_correlations(df: pd.DataFrame, predictors: list[str], v_cols: list[str]) -> dict:
    corr = df[predictors].corr()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    pairs = upper.stack().rename("r").reset_index()
    pairs.columns = ["Variable 1", "Variable 2", "r"]
    pairs["|r|"] = pairs["r"].abs()
    pairs = pairs.sort_values("|r|", ascending=False).reset_index(drop=True)
    high = pairs[pairs["|r|"] >= CORR_THRESHOLD].reset_index(drop=True)

    target_corr = df[predictors].corrwith(df[TARGET])
    ranking = (pd.DataFrame({"Variable": target_corr.index, "r con Class": target_corr.values,
                             "|r|": target_corr.abs().values})
               .sort_values("|r|", ascending=False).reset_index(drop=True))
    ranking.insert(0, "Rank", np.arange(1, len(ranking) + 1))

    top_v = target_corr[v_cols].abs().nlargest(N_TOP_V).index.tolist()
    return {"corr": corr, "pairs": pairs, "high_pairs": high, "top_pairs": pairs.head(5),
            "ranking": ranking, "target_corr": target_corr, "top_v": top_v}


def analyze_class_comparison(df: pd.DataFrame, top_v: list[str]) -> pd.DataFrame:
    rows = []
    for c in [TIME_COL, AMOUNT_COL, *top_v]:
        g = df.groupby(TARGET)[c]
        med, mean = g.median(), g.mean()
        iqr = g.quantile(0.75) - g.quantile(0.25)
        rows.append({"Variable": c,
                     "Mediana (0)": med[0], "Mediana (1)": med[1],
                     "Media (0)": mean[0], "Media (1)": mean[1],
                     "IQR (0)": iqr[0], "IQR (1)": iqr[1]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------
def _save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT_DIR / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_target(tgt: dict) -> None:
    counts, pcts = tgt["counts"], tgt["pcts"]
    labels = [f"{TARGET} = {c}" for c in counts.index]
    colors = [CLASS_COLORS[c] for c in counts.index]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    for ax, log in zip(axes, (False, True)):
        bars = ax.bar(labels, counts.values, color=colors, width=0.55)
        for bar, n, p in zip(bars, counts.values, pcts.values):
            ax.annotate(f"{n:,}\n({p:.3f}%)", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=10)
        if log:
            ax.set_yscale("log")
            ax.set_ylim(1, counts.max() * 6)
            ax.set_title("Escala logarítmica (clase minoritaria visible)", fontsize=11)
        else:
            ax.set_ylim(0, counts.max() * 1.18)
            ax.set_title("Escala lineal", fontsize=11)
        ax.set_ylabel("Cantidad de filas")
        ax.grid(axis="x", visible=False)
    fig.suptitle(f"Distribución de {TARGET} - ratio de desbalanceo {tgt['ratio']:,.1f}:1", fontsize=13)
    fig.tight_layout()
    _save(fig, FIG_FILES["target"])


def plot_corr_with_target(ranking: pd.DataFrame) -> None:
    data = ranking.iloc[::-1]  # la mayor |r| queda arriba en el barh
    colors = ["#C44E52" if r < 0 else "#4C72B0" for r in data["r con Class"]]
    fig, ax = plt.subplots(figsize=(8.5, 10))
    bars = ax.barh(data["Variable"], data["r con Class"], color=colors)
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.margins(x=0.14)
    ax.set_xlabel(f"Correlación de Pearson con {TARGET}")
    ax.set_title(f"Correlación de cada predictor con {TARGET}\n(ordenado por magnitud absoluta)", fontsize=12)
    ax.tick_params(axis="y", labelsize=9)
    fig.tight_layout()
    _save(fig, FIG_FILES["corr_target"])


def plot_heatmap(corr: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 9.5))
    sns.heatmap(corr, cmap="coolwarm", vmin=-1, vmax=1, center=0, annot=False, square=True,
                xticklabels=True, yticklabels=True, cbar_kws={"shrink": 0.8, "label": "Correlación (r)"}, ax=ax)
    ax.tick_params(axis="x", labelsize=8, rotation=90)
    ax.tick_params(axis="y", labelsize=8, rotation=0)
    ax.set_title(f"Matriz de correlación entre los {len(corr)} predictores", fontsize=13)
    fig.tight_layout()
    _save(fig, FIG_FILES["heatmap"])


def plot_time_amount(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    classes = (0, 1)

    # Time: densidad normalizada por clase
    ax = axes[0]
    bins = np.linspace(df[TIME_COL].min(), df[TIME_COL].max(), 49)
    for c in classes:
        s = df.loc[df[TARGET] == c, TIME_COL]
        ax.hist(s, bins=bins, density=True, histtype="stepfilled", alpha=0.45, color=CLASS_COLORS[c],
                edgecolor=CLASS_COLORS[c], linewidth=1.2, label=f"{TARGET} = {c} (n={len(s):,})")
    ax.set_xlabel(TIME_COL)
    ax.set_ylabel("Densidad (normalizada por clase)")
    ax.set_title(f"Distribución de {TIME_COL} por clase")
    ax.legend(loc="best")

    # Amount: densidad normalizada sobre log10(1 + Amount)
    ax = axes[1]
    log_amt = np.log10(1 + df[AMOUNT_COL].clip(lower=0))
    bins = np.linspace(0, log_amt.max(), 49)
    for c in classes:
        s = log_amt[df[TARGET] == c]
        ax.hist(s, bins=bins, density=True, histtype="stepfilled", alpha=0.45, color=CLASS_COLORS[c],
                edgecolor=CLASS_COLORS[c], linewidth=1.2, label=f"{TARGET} = {c}")
    ticks = [t for t in (0, 1, 10, 100, 1000, 10000, 100000) if np.log10(1 + t) <= log_amt.max()]
    ax.set_xticks([np.log10(1 + t) for t in ticks])
    ax.set_xticklabels([f"{t:,}" for t in ticks])
    ax.set_xlabel(f"{AMOUNT_COL} (eje en escala log10(1 + x))")
    ax.set_ylabel("Densidad (normalizada por clase)")
    ax.set_title(f"Distribución de {AMOUNT_COL} por clase")
    ax.legend(loc="best")

    fig.suptitle(f"{TIME_COL} y {AMOUNT_COL}: {TARGET} = 0 vs {TARGET} = 1", fontsize=13)
    fig.tight_layout()
    _save(fig, FIG_FILES["time_amount"])


def plot_top_variables(df: pd.DataFrame, top_v: list[str], target_corr: pd.Series) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    for ax, var in zip(axes.ravel(), top_v):
        data = [df.loc[df[TARGET] == c, var].values for c in (0, 1)]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.5,
                        medianprops={"color": "black", "linewidth": 1.5})
        for patch, c in zip(bp["boxes"], (0, 1)):
            patch.set_facecolor(CLASS_COLORS[c])
            patch.set_alpha(0.8)
        ax.set_xticks([1, 2])
        ax.set_xticklabels([f"{TARGET} = 0", f"{TARGET} = 1"])
        ax.set_title(f"{var} (r = {target_corr[var]:+.3f})", fontsize=11)
    fig.suptitle(f"Top {len(top_v)} variables V más correlacionadas con {TARGET} "
                 f"(boxplots sin outliers; whiskers a {IQR_K}xIQR)", fontsize=13)
    fig.tight_layout()
    _save(fig, FIG_FILES["top_vars"])


# ---------------------------------------------------------------------------
# Reporte
# ---------------------------------------------------------------------------
def build_findings(res: dict) -> list[str]:
    s, d, tg, tm = res["structure"], res["duplicates"], res["target"], res["time"]
    num, out, cor, cmpt = res["numeric"], res["outliers"], res["corr"], res["class_cmp"]
    f = []

    f.append(f"**Estructura:** {s['n_rows']:,} filas x {s['n_cols']} columnas; "
             f"{s['null_notice']} {s['cat_notice']}")

    c = tg["counts"]
    f.append(f"**Desbalanceo:** `{TARGET}=0` con {c[0]:,} filas ({tg['pcts'][0]:.3f}%) y `{TARGET}=1` con "
             f"{c[1]:,} filas ({tg['pcts'][1]:.3f}%); ratio mayoritaria/minoritaria = {tg['ratio']:,.1f}:1.")

    bc = d["by_class"]
    pct_c = {k: (100 * bc[k] / c[k]) for k in c.index}
    f.append(f"**Duplicados exactos:** {d['total']:,} filas ({d['pct_total']:.4f}% del total). "
             f"`{TARGET}=0`: {int(bc[0]):,} ({pct_c[0]:.4f}% de su clase); "
             f"`{TARGET}=1`: {int(bc[1]):,} ({pct_c[1]:.4f}% de su clase).")

    if tm["is_monotonic"]:
        f.append(f"**Orden temporal:** `{TIME_COL}` es monótono no decreciente (rango {tm['min']:,.0f} a "
                 f"{tm['max']:,.0f}; {tm['n_ties']:,} pares consecutivos con valor igual y 0 retrocesos): "
                 "las filas están ordenadas cronológicamente, por lo que una partición cronológica "
                 "es directamente aplicable y una partición aleatoria no la preserva.")
    else:
        f.append(f"**Orden temporal:** `{TIME_COL}` no es monótono ({tm['n_decreasing']:,} retrocesos entre filas "
                 f"consecutivas; rango {tm['min']:,.0f} a {tm['max']:,.0f}); el orden de las filas no coincide "
                 "con el orden cronológico.")
    tr_rate = 100 * tm["train_pos"] / tm["train_n"]
    te_rate = 100 * tm["test_pos"] / tm["test_n"]
    f.append(f"**Partición cronológica {int(TRAIN_FRACTION * 100)}/{int(round((1 - TRAIN_FRACTION) * 100))}:** "
             f"`{TARGET}=1` representa {tr_rate:.4f}% del tramo inicial ({tm['train_pos']:,} filas) y "
             f"{te_rate:.4f}% del tramo final ({tm['test_pos']:,} filas).")

    r = num["std_ratios"]
    ratio_txt = "; ".join(f"desvío de `{k}` = {v:,.1f}x la mediana de desvíos de V1-V28" for k, v in r.items())
    f.append(f"**Escalas:** {ratio_txt} (mediana de desvíos de V1-V28 = {num['v_median_std']:.4f}). "
             "Las variables no comparten escala.")

    top_out = out.head(3)
    txt = ", ".join(f"`{row['Variable']}` ({row[f'% ({IQR_K}xIQR)']:.2f}%)" for _, row in top_out.iterrows())
    n_gt5 = int((out[f"% ({IQR_K}xIQR)"] > 5).sum())
    f.append(f"**Outliers ({IQR_K}xIQR):** mayores proporciones en {txt}; {n_gt5} de {len(out)} variables "
             "superan 5% de observaciones fuera de los límites.")

    if len(cor["high_pairs"]):
        pr = cor["high_pairs"]
        listing = ", ".join(f"{a}-{b} (r={v:+.3f})" for a, b, v in zip(pr["Variable 1"], pr["Variable 2"], pr["r"]))
        f.append(f"**Multicolinealidad:** {len(pr)} par(es) con |r| >= {CORR_THRESHOLD}: {listing}.")
    else:
        tp = cor["top_pairs"].iloc[0]
        f.append(f"**Multicolinealidad:** 0 pares con |r| >= {CORR_THRESHOLD}. "
                 f"El par de mayor magnitud es {tp['Variable 1']}-{tp['Variable 2']} (r = {tp['r']:+.3f}).")

    rk = cor["ranking"]
    top3 = ", ".join(f"`{row['Variable']}` ({row['r con Class']:+.3f})" for _, row in rk.head(3).iterrows())
    f.append(f"**Correlación con `{TARGET}`:** mayores magnitudes en {top3}; "
             f"|r| máximo = {rk['|r|'].max():.3f}, |r| mediano = {rk['|r|'].median():.3f}.")

    am = cmpt[cmpt["Variable"] == AMOUNT_COL].iloc[0]
    tmr = cmpt[cmpt["Variable"] == TIME_COL].iloc[0]
    f.append(f"**Comparativa entre clases:** `{AMOUNT_COL}` mediana {am['Mediana (0)']:.2f} (clase 0) vs "
             f"{am['Mediana (1)']:.2f} (clase 1), media {am['Media (0)']:.2f} vs {am['Media (1)']:.2f}; "
             f"`{TIME_COL}` mediana {tmr['Mediana (0)']:,.0f} vs {tmr['Mediana (1)']:,.0f}.")
    return f


def build_report(res: dict) -> str:
    s, d, tg, tm = res["structure"], res["duplicates"], res["target"], res["time"]
    num, out, cor = res["numeric"], res["outliers"], res["corr"]
    rel = lambda key: FIG_FILES[key]  # imágenes en la misma carpeta que el reporte

    summary_tbl = pd.DataFrame({"Métrica": ["Filas", "Columnas", "Memoria (MB)"],
                                "Valor": [f"{s['n_rows']:,}", str(s["n_cols"]), f"{s['memory_mb']:.2f}"]})
    out_cols = ["Variable", f"Outliers ({IQR_K}xIQR)", f"% ({IQR_K}xIQR)",
                f"Extremos ({IQR_K_EXTREME}xIQR)", f"% ({IQR_K_EXTREME}xIQR)"]

    L: list[str] = []
    L += ["# Reporte de Análisis Exploratorio de Datos (EDA)", "",
          f"- **Dataset:** `{DATA_PATH.relative_to(BASE_DIR).as_posix()}`",
          f"- **Variable objetivo:** `{TARGET}`",
          f"- **Generado:** {datetime.now():%Y-%m-%d %H:%M:%S}", ""]

    L += ["## 1. Estructura general y calidad básica", "", "### 1.1 Dimensiones y tipos de datos", "",
          df_to_md(summary_tbl), "", df_to_md(s["dtype_table"]), "",
          "### 1.2 Valores nulos y variables categóricas", "",
          f"> **AVISO - Valores nulos:** {s['null_notice']}", ">",
          f"> **AVISO - Variables categóricas/nominales:** {s['cat_notice']}", "",
          "No se generan gráficos para nulos ni para variables categóricas.", "",
          "### 1.3 Filas duplicadas exactas", "",
          "Se cuenta como duplicada cada fila idéntica a otra previa (se excluye la primera ocurrencia).", "",
          df_to_md(d["table"]), ""]

    L += ["## 2. Variable objetivo", "", df_to_md(tg["table"]), "",
          f"Ratio de desbalanceo (mayoritaria / minoritaria): **{tg['ratio']:,.2f}:1**.", "",
          f"![Distribución de {TARGET}]({rel('target')})", ""]

    L += ["## 3. Análisis temporal", "", f"### 3.1 Estadísticos de `{TIME_COL}`", "",
          df_to_md(tm["summary"]), "", "### 3.2 Orden cronológico", "",
          f"- ¿`{TIME_COL}` es monótono no decreciente?: **{fmt(tm['is_monotonic'])}**",
          f"- Retrocesos entre filas consecutivas: {tm['n_decreasing']:,}",
          f"- Pares consecutivos con valor igual: {tm['n_ties']:,}", "",
          f"### 3.3 Distribución de `{TIME_COL}` por clase", "", df_to_md(tm["by_class"]), "",
          f"### 3.4 Tasa de `{TARGET}=1` por tramo cronológico (filas ordenadas por `{TIME_COL}`)", "",
          df_to_md(tm["segments"]), "",
          f"Partición cronológica {int(TRAIN_FRACTION * 100)}/{int(round((1 - TRAIN_FRACTION) * 100))}: "
          f"tramo inicial {tm['train_pos']:,}/{tm['train_n']:,} filas con `{TARGET}=1`; "
          f"tramo final {tm['test_pos']:,}/{tm['test_n']:,}.", ""]

    L += ["## 4. Variables numéricas, escalas y outliers", "", "### 4.1 Estadísticos descriptivos", "",
          df_to_md(num["stats"]), "", "### 4.2 Comparación de escalas", "", df_to_md(num["scale_table"]), ""]
    for k, v in num["std_ratios"].items():
        L.append(f"- Desvío de `{k}` / mediana de desvíos de V1-V28: **{v:,.1f}x**")
    L += ["", f"### 4.3 Outliers por IQR (límites Q1 - {IQR_K}xIQR y Q3 + {IQR_K}xIQR)", "",
          f"Ordenado por proporción de outliers ({IQR_K}xIQR). Se muestra además el criterio extremo ({IQR_K_EXTREME}xIQR).", "",
          df_to_md(out[out_cols]), ""]

    L += ["## 5. Correlación y multicolinealidad", "",
          f"### 5.1 Pares con |r| >= {CORR_THRESHOLD}", ""]
    if len(cor["high_pairs"]):
        L += [df_to_md(cor["high_pairs"]), ""]
    else:
        L += [f"> **AVISO:** 0 pares de predictores con |r| >= {CORR_THRESHOLD}.", "",
              "Pares de mayor magnitud (referencia):", "", df_to_md(cor["top_pairs"]), ""]
    L += [f"### 5.2 Ranking de correlación con `{TARGET}` (por |r|)", "",
          "Correlación de Pearson (punto-biserial al ser el objetivo binario).", "",
          df_to_md(cor["ranking"]), "",
          f"![Correlación con {TARGET}]({rel('corr_target')})", "",
          "### 5.3 Matriz de correlaciones entre predictores", "",
          f"![Heatmap de correlaciones]({rel('heatmap')})", ""]

    L += ["## 6. Comparativa entre clases", "",
          f"Variables: `{TIME_COL}`, `{AMOUNT_COL}` y las {N_TOP_V} variables V con mayor |r| respecto a `{TARGET}` "
          f"({', '.join(cor['top_v'])}).", "",
          df_to_md(res["class_cmp"]), "",
          f"![{TIME_COL} y {AMOUNT_COL} por clase]({rel('time_amount')})", "",
          f"![Top variables V por clase]({rel('top_vars')})", ""]

    L += ["## 7. Hallazgos principales", ""]
    L += [f"- {x}" for x in build_findings(res)]
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Consola
# ---------------------------------------------------------------------------
def print_summary(res: dict) -> None:
    s, d, tg, tm = res["structure"], res["duplicates"], res["target"], res["time"]
    num, out, cor = res["numeric"], res["outliers"], res["corr"]
    bar = "=" * 78

    def title(t: str) -> None:
        print(f"\n{bar}\n{t}\n{bar}")

    title("RESUMEN EDA")
    print(f"Dataset : {DATA_PATH}")
    print(f"Forma   : {s['n_rows']:,} filas x {s['n_cols']} columnas ({s['memory_mb']:.1f} MB)")
    print(f"\n[AVISO] Valores nulos: {s['null_notice']}")
    print(f"[AVISO] Variables categóricas/nominales: {s['cat_notice']}")

    title("DUPLICADOS EXACTOS")
    print(console_table(d["table"]))

    title(f"VARIABLE OBJETIVO ({TARGET})")
    print(console_table(tg["table"]))
    print(f"Ratio de desbalanceo: {tg['ratio']:,.2f}:1")

    title(f"TIEMPO ({TIME_COL})")
    print(f"Rango: {tm['min']:,.0f} -> {tm['max']:,.0f} | monótono creciente: {fmt(tm['is_monotonic'])} "
          f"| retrocesos: {tm['n_decreasing']:,}")
    print(console_table(tm["by_class"]))

    title("ESCALAS")
    print(console_table(num["scale_table"]))

    title(f"OUTLIERS IQR ({IQR_K}x) - TOP 10")
    print(console_table(out.head(10)[["Variable", f"Outliers ({IQR_K}xIQR)", f"% ({IQR_K}xIQR)"]]))

    title(f"MULTICOLINEALIDAD (|r| >= {CORR_THRESHOLD})")
    if len(cor["high_pairs"]):
        print(console_table(cor["high_pairs"]))
    else:
        print(f"0 pares con |r| >= {CORR_THRESHOLD}. Mayores magnitudes:")
        print(console_table(cor["top_pairs"]))

    title(f"CORRELACIÓN CON {TARGET} - TOP 10 POR |r|")
    print(console_table(cor["ranking"].head(10)))

    title("COMPARATIVA ENTRE CLASES")
    print(console_table(res["class_cmp"]))

    title("ARCHIVOS GENERADOS")
    for name in [*FIG_FILES.values(), REPORT_PATH.name]:
        print(f" - {(OUT_DIR / name).relative_to(BASE_DIR).as_posix()}")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # evita errores de codificación en consolas antiguas

    sns.set_theme(style="whitegrid", context="notebook")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data(DATA_PATH)
    predictors = [c for c in df.select_dtypes(include="number").columns if c != TARGET]

    numeric = analyze_numeric(df, predictors)
    corr = analyze_correlations(df, predictors, numeric["v_cols"])
    res = {
        "structure": analyze_structure(df),
        "duplicates": analyze_duplicates(df),
        "target": analyze_target(df),
        "time": analyze_time(df),
        "numeric": numeric,
        "outliers": analyze_outliers(df, predictors),
        "corr": corr,
        "class_cmp": analyze_class_comparison(df, corr["top_v"]),
    }

    plot_target(res["target"])
    plot_corr_with_target(corr["ranking"])
    plot_heatmap(corr["corr"])
    plot_time_amount(df)
    plot_top_variables(df, corr["top_v"], corr["target_corr"])

    REPORT_PATH.write_text(build_report(res), encoding="utf-8")
    print_summary(res)


if __name__ == "__main__":
    main()