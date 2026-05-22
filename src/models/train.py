"""Construcción de pipelines, entrenamiento y evaluación comparativa de modelos."""

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipelines() -> dict[str, Pipeline]:
    """Construye los pipelines de los tres modelos.

    El StandardScaler se ajusta únicamente en train dentro del Pipeline,
    evitando data leakage.

    Returns:
        Diccionario {nombre: Pipeline} con Baseline, Logistic Regression y Gradient Boosting.
    """
    return {
        "Baseline": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", DummyClassifier(strategy="most_frequent", random_state=42)),
        ]),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(n_estimators=200, random_state=42)),
        ]),
    }


def train_all(
    pipelines: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, Pipeline]:
    """Entrena todos los pipelines con los datos de entrenamiento.

    Args:
        pipelines: Diccionario de pipelines sin entrenar.
        X_train: Features de entrenamiento.
        y_train: Target de entrenamiento.

    Returns:
        El mismo diccionario con los pipelines ya entrenados.
    """
    for name, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
    return pipelines


def evaluate_all(
    pipelines: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Evalúa todos los pipelines sobre el conjunto de prueba.

    Args:
        pipelines: Diccionario de pipelines entrenados.
        X_test: Features de prueba.
        y_test: Target de prueba.

    Returns:
        DataFrame con columnas [Modelo, Accuracy, F1, AUC-ROC].
    """
    rows = []
    for name, pipeline in pipelines.items():
        y_pred = pipeline.predict(X_test)
        y_proba = _get_proba(pipeline, X_test)
        rows.append({
            "Modelo": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "F1": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "AUC-ROC": round(roc_auc_score(y_test, y_proba), 4),
        })
    return pd.DataFrame(rows)


def _get_proba(pipeline: Pipeline, X: pd.DataFrame) -> pd.Series:
    """Retorna probabilidad de clase positiva; usa decision_function si predict_proba no existe."""
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(X)[:, 1]
    return pipeline.decision_function(X)
