import pandas as pd
import statsmodels.api as sm

# --- Configuración ---
RUTA_CSV = "recursos/creditcard.csv"
COLUMNA_OBJETIVO = "id"  # Nombre exacto de la variable a predecir
COLUMNAS_A_EXCLUIR = []             # Ej: ["id", "fecha", "nombre"] para no romper el OLS


def vistazo_general(df: pd.DataFrame) -> None:
    print("=== DIMENSIONES ===")
    print(f"Filas: {df.shape[0]} | Columnas: {df.shape[1]}\n")

    print("=== VARIABLES, TIPOS Y NULOS ===")
    resumen = pd.DataFrame({
        "Tipo": df.dtypes,
        "Nulos": df.isna().sum(),
        "% Nulos": (df.isna().mean() * 100).round(2),
        "Únicos": df.nunique(),
    })
    print(resumen, "\n")

    print("=== PRIMERAS 5 FILAS ===")
    print(df.head(), "\n")

    print("=== DESCRIPTIVOS (NUMÉRICAS) ===")
    print(df.describe().T.round(3), "\n")

    categoricas = df.select_dtypes(include=["object", "category", "string"]).columns
    if len(categoricas) > 0:
        print("=== DESCRIPTIVOS (CATEGÓRICAS) ===")
        print(df[categoricas].describe().T, "\n")


def tabla_ols(df: pd.DataFrame, target: str, excluir: list[str] | None = None) -> None:
    if target not in df.columns:
        print(f"Aviso: '{target}' no existe en el CSV. Columnas: {list(df.columns)}")
        return

    df_modelo = df.drop(columns=excluir or [], errors="ignore").dropna().copy()
    y = df_modelo[target]

    if not pd.api.types.is_numeric_dtype(y):
        print(f"Aviso: '{target}' no es numérica. OLS requiere una variable objetivo continua.")
        return

    X = df_modelo.drop(columns=[target])
    X = pd.get_dummies(X, drop_first=True).astype(float)
    X = sm.add_constant(X)

    modelo = sm.OLS(y, X).fit()
    print("=== TABLA OLS ===")
    print(modelo.summary())


if __name__ == "__main__":
    df = pd.read_csv(RUTA_CSV)
    vistazo_general(df)
    tabla_ols(df, COLUMNA_OBJETIVO, excluir=COLUMNAS_A_EXCLUIR)