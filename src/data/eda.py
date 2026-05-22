"""Análisis exploratorio de datos: una función por figura, cada una guarda su PNG en figures/."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

FIGURES_DIR = Path(__file__).resolve().parents[2] / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

_DPI = 200


def plot_class_distribution(y: pd.Series) -> None:
    """Genera y guarda el gráfico de distribución de clases (abandono vs no abandono).

    Args:
        y: Serie binaria del target (1=abandono, 0=no abandono).
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = y.value_counts()
    ax.bar(
        ["No abandono (0)", "Abandono (1)"],
        [counts.get(0, 0), counts.get(1, 0)],
        color=["steelblue", "tomato"],
    )
    ax.set_title("Distribución de clases")
    ax.set_ylabel("Cantidad de estudiantes")
    for bar in ax.patches:
        ax.annotate(
            f"{int(bar.get_height())}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center", va="bottom",
        )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_distribution.png", dpi=_DPI)
    plt.close(fig)


def plot_correlations(X: pd.DataFrame, y: pd.Series, top_n: int = 15) -> None:
    """Genera y guarda un gráfico de correlaciones de features con el target.

    Args:
        X: DataFrame de features numéricas.
        y: Serie del target.
        top_n: Número de features con mayor correlación absoluta a mostrar.
    """
    corr = X.corrwith(y).abs().sort_values(ascending=False).head(top_n)
    fig, ax = plt.subplots(figsize=(8, 5))
    corr.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title(f"Top {top_n} features por correlación con el target")
    ax.set_xlabel("Correlación absoluta")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_correlations.png", dpi=_DPI)
    plt.close(fig)


def plot_top_feature_boxplots(X: pd.DataFrame, y: pd.Series, top_n: int = 6) -> None:
    """Genera y guarda boxplots de las top features por correlación con el target.

    Args:
        X: DataFrame de features numéricas.
        y: Serie del target.
        top_n: Número de features a mostrar (default 6).
    """
    top_features = X.corrwith(y).abs().sort_values(ascending=False).head(top_n).index.tolist()
    df_plot = X[top_features].copy()
    df_plot["Target"] = y.values

    n_cols = 3
    n_rows = (top_n + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4 * n_rows))
    axes = axes.flatten()

    for i, feat in enumerate(top_features):
        sns.boxplot(x="Target", y=feat, data=df_plot, ax=axes[i], palette=["steelblue", "tomato"])
        axes[i].set_title(feat, fontsize=9)
        axes[i].set_xlabel("Abandono")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Boxplots de top features vs Target", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "top_feature_boxplots.png", dpi=_DPI)
    plt.close(fig)


def plot_missing_and_dtypes(df: pd.DataFrame) -> None:
    """Genera y guarda un gráfico de análisis de nulos y tipos de datos.

    Args:
        df: DataFrame crudo (con todas las columnas, incluyendo Target).
    """
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).sort_values(ascending=False)
    missing_pct = missing_pct[missing_pct > 0]

    dtype_counts = df.dtypes.value_counts().rename(index=str)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    if missing_pct.empty:
        axes[0].text(0.5, 0.5, "Sin valores nulos", ha="center", va="center", fontsize=14)
        axes[0].set_title("Valores nulos por columna (%)")
    else:
        missing_pct.head(20).plot(kind="barh", ax=axes[0], color="tomato")
        axes[0].set_title("Valores nulos por columna (%)")
        axes[0].set_xlabel("% nulos")
        axes[0].invert_yaxis()

    dtype_counts.plot(kind="bar", ax=axes[1], color="steelblue", rot=0)
    axes[1].set_title("Distribución de tipos de datos")
    axes[1].set_xlabel("Tipo")
    axes[1].set_ylabel("Cantidad de columnas")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "missing_and_dtypes.png", dpi=_DPI)
    plt.close(fig)
