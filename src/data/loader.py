"""
src/data/loader.py
Carga y preprocesamiento del dataset de abandono estudiantil.
Dataset: Predict Students' Dropout and Academic Success - UCI (id=697)
"""

import pandas as pd
import numpy as np
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_raw() -> pd.DataFrame:
    """Descarga el dataset desde UCI ML Repository y lo retorna como DataFrame."""
    print("Descargando dataset de abandono estudiantil (UCI id=697)...")
    dataset = fetch_ucirepo(id=697)
    df = dataset.data.features.copy()
    df["Target"] = dataset.data.targets["Target"].values
    print(f"  >> {df.shape[0]:,} filas x {df.shape[1]} columnas")
    print(f"  >> Distribucion Target: {df['Target'].value_counts().to_dict()}")
    return df


def build_target(df: pd.DataFrame) -> tuple:
    """Convierte la variable objetivo a binario. Retorna (X, y) con Dropout=1, resto=0."""
    df = df.copy()
    print(f"  >> Valores unicos en Target: {df['Target'].unique().tolist()}")
    y = (df["Target"].astype(str).str.strip() == "Dropout").astype(int)
    y.name = "dropout"
    X = df.drop(columns=["Target"])
    rate = y.mean()
    print(f"  >> Tasa de abandono: {rate:.1%}  (Dropout=1: {y.sum():,})")
    return X, y


def split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"  >> Train: {len(X_train):,} | Test: {len(X_test):,}")
    return X_train, X_test, y_train, y_test


def get_data() -> tuple:
    """Pipeline completo: carga -> target -> split."""
    df = load_raw()
    X, y = build_target(df)
    return split(X, y)
