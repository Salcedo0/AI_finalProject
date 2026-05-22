"""Figuras de evaluación (confusión, ROC, AUC) y SHAP summary plot."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import ConfusionMatrixDisplay, auc, roc_curve
from sklearn.pipeline import Pipeline

FIGURES_DIR = Path(__file__).resolve().parents[2] / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

_DPI = 200


def plot_evaluation(
    pipelines: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Genera y guarda una figura combinada: matriz de confusión + curvas ROC + barras AUC.

    Args:
        pipelines: Diccionario de pipelines entrenados {nombre: Pipeline}.
        X_test: Features de prueba.
        y_test: Target de prueba.
    """
    n_models = len(pipelines)
    fig, axes = plt.subplots(n_models, 3, figsize=(15, 4 * n_models))

    auc_scores = {}
    for row, (name, pipeline) in enumerate(pipelines.items()):
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, "predict_proba") \
            else pipeline.decision_function(X_test)

        # Matriz de confusión
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=axes[row, 0], colorbar=False)
        axes[row, 0].set_title(f"{name} – Confusión")

        # Curva ROC
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        auc_scores[name] = roc_auc
        axes[row, 1].plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
        axes[row, 1].plot([0, 1], [0, 1], "k--")
        axes[row, 1].set_title(f"{name} – ROC")
        axes[row, 1].set_xlabel("FPR"); axes[row, 1].set_ylabel("TPR")
        axes[row, 1].legend(loc="lower right")

        # Ocultar tercer eje (se rellena abajo con barras AUC globales)
        axes[row, 2].set_visible(False)

    # Barras AUC comparativas en la última fila, tercera columna
    axes[-1, 2].set_visible(True)
    bars = axes[-1, 2].bar(auc_scores.keys(), auc_scores.values(), color=["gray", "steelblue", "tomato"])
    axes[-1, 2].set_ylim(0, 1)
    axes[-1, 2].set_title("AUC-ROC comparativo")
    axes[-1, 2].set_ylabel("AUC")
    for bar in bars:
        axes[-1, 2].annotate(
            f"{bar.get_height():.3f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center", va="bottom",
        )

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "evaluation.png", dpi=_DPI)
    plt.close(fig)


def plot_shap(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    max_display: int = 15,
) -> np.ndarray:
    """Genera el SHAP summary plot del mejor modelo y retorna los shap_values.

    Args:
        pipeline: Pipeline entrenado (se extrae el clasificador interno).
        X_test: Features de prueba (sin escalar; el pipeline escala internamente).
        max_display: Número máximo de features a mostrar.

    Returns:
        Array de shap_values con shape (n_samples, n_features).
    """
    clf = pipeline.named_steps["clf"]
    scaler = pipeline.named_steps["scaler"]
    X_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

    explainer = shap.Explainer(clf, X_scaled)
    shap_values = explainer(X_scaled)

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_values, X_scaled, max_display=max_display, show=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "shap_summary.png", dpi=_DPI, bbox_inches="tight")
    plt.close(fig)

    return shap_values.values
