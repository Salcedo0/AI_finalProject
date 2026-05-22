"""Clase ExplainerLLM: genera explicaciones en español usando Groq."""

import numpy as np
import pandas as pd
from groq import Groq


class ExplainerLLM:
    """Genera explicaciones individuales de predicciones usando un LLM de Groq.

    Args:
        api_key: API key de Groq.
        model: ID del modelo de Groq a usar.
    """

    def __init__(self, api_key: str, model: str = "llama-3.1-8b-instant") -> None:
        self._client = Groq(api_key=api_key)
        self._model = model

    def explain(
        self,
        idx: int,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
        shap_values: np.ndarray,
        feature_names: list[str],
    ) -> str:
        """Genera una explicación en español para la predicción del estudiante en el índice idx.

        Args:
            idx: Índice (posición) del estudiante en X_test.
            X_test: Features de prueba.
            y_test: Etiquetas reales.
            y_pred: Predicciones del modelo.
            y_proba: Probabilidades de clase positiva.
            shap_values: Array (n_samples, n_features) de valores SHAP.
            feature_names: Lista de nombres de features.

        Returns:
            Explicación en texto en español.
        """
        student_shap = shap_values[idx]
        top_idx = np.argsort(np.abs(student_shap))[::-1][:5]
        top_features = [(feature_names[i], student_shap[i]) for i in top_idx]

        feature_summary = "\n".join(
            f"  - {name}: impacto SHAP = {val:.4f}" for name, val in top_features
        )
        real = int(y_test.iloc[idx])
        pred = int(y_pred[idx])
        prob = float(y_proba[idx])

        prompt = (
            f"Eres un experto en educación. Explica en español (máximo 150 palabras) "
            f"por qué el modelo predijo {'abandono' if pred == 1 else 'no abandono'} "
            f"para este estudiante (real: {'abandono' if real == 1 else 'no abandono'}, "
            f"probabilidad: {prob:.2%}).\n\n"
            f"Las variables más influyentes (valores SHAP) fueron:\n{feature_summary}\n\n"
            f"Basa tu explicación exclusivamente en estas variables."
        )

        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
        )
        return response.choices[0].message.content.strip()

    def evaluate(
        self,
        n: int,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
        shap_values: np.ndarray,
        feature_names: list[str],
    ) -> dict:
        """Evalúa en cuántas explicaciones el LLM menciona el top SHAP feature.

        Args:
            n: Número de estudiantes a evaluar.
            X_test, y_test, y_pred, y_proba, shap_values, feature_names: Igual que explain().

        Returns:
            Diccionario con keys: n_evaluated, n_mentioned, mention_rate, details.
        """
        indices = np.random.choice(len(X_test), size=min(n, len(X_test)), replace=False)
        details = []
        n_mentioned = 0

        for idx in indices:
            top_feature = feature_names[int(np.argmax(np.abs(shap_values[idx])))]
            explanation = self.explain(
                idx, X_test, y_test, y_pred, y_proba, shap_values, feature_names
            )
            mentioned = top_feature.lower() in explanation.lower()
            if mentioned:
                n_mentioned += 1
            details.append({
                "idx": int(idx),
                "top_feature": top_feature,
                "mentioned": mentioned,
                "explanation": explanation,
            })

        return {
            "n_evaluated": len(indices),
            "n_mentioned": n_mentioned,
            "mention_rate": round(n_mentioned / len(indices), 4),
            "details": details,
        }
