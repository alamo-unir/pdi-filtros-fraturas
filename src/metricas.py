"""As 6 métricas do PIBIC/CBMS, calculadas com sklearn sobre as predições salvas.

Limiar 0,5 para as métricas de classificação (main.py, linhas 39, 215). A AUC é a
exata (roc_auc_score); o main.py usava keras.metrics.AUC (200 limiares).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

LIMIAR = 0.5
NOMES = ["acc", "prec", "sens", "esp", "f1", "auc"]


def calcular(y_true, y_score, limiar: float = LIMIAR) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int).ravel()
    y_score = np.asarray(y_score, dtype=float).ravel()
    y_pred = (y_score > limiar).astype(int)   # main.py usa ">" (linhas 39, 215)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "prec": float(precision_score(y_true, y_pred, zero_division=0)),
        "sens": float(recall_score(y_true, y_pred, zero_division=0)),
        "esp": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, y_score)),
    }
