"""Treina e avalia um par (filtro, fold). Roda no Colab (GPU T4).

Reproduz o laço do main.py (linhas 181–258) para um fold:
dados do fold → modelo → fit com checkpoint/early stopping/ReduceLROnPlateau em
val_accuracy (fold de teste como validation_data) → melhor checkpoint → predição
do fold de teste inteiro → CSV de predições + métricas (sklearn).
"""

from __future__ import annotations

import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import dados, metricas, modelo

SEED_TREINO = 42  # a mesma para todos os filtros e folds


def fixar_seeds(seed: int = SEED_TREINO) -> None:
    import tensorflow as tf

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def treinar_fold(filtro: str, fold: int, dir_dados: Path, dir_saida: Path, dir_ckpt: Path,
                 particao: dict, corpos: dict) -> dict:
    import tensorflow as tf
    from tensorflow import keras

    raiz = dir_dados / "filtered" / filtro
    cam_tr, X_tr, y_tr = dados.carregar_conjunto(raiz, corpos, particao["corpos_treino"], particao["perm_treino"])
    cam_te, X_te, y_te = dados.carregar_conjunto(raiz, corpos, particao["corpos_teste"], particao["perm_teste"])

    keras.backend.clear_session()
    fixar_seeds()
    model, nome_modelo, n_congeladas = modelo.criar_modelo()

    dir_ckpt.mkdir(parents=True, exist_ok=True)
    (dir_saida / "logs").mkdir(parents=True, exist_ok=True)
    ckpt = dir_ckpt / f"{nome_modelo}_{filtro}_fold_{fold}.weights.h5"
    if ckpt.exists():
        ckpt.unlink()

    callbacks = [
        # linhas 190–192
        keras.callbacks.ModelCheckpoint(filepath=str(ckpt), monitor="val_accuracy", mode="max",
                                        save_best_only=True, save_weights_only=True),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, mode="max"),
        keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", factor=0.1, min_delta=1e-5, patience=3, verbose=0),
        # só registro (não altera o treino)
        keras.callbacks.CSVLogger(str(dir_saida / "logs" / f"{filtro}_fold{fold}.csv")),
    ]

    t0 = time.time()
    with tf.device("/device:GPU:0"):   # linha 194
        historico = model.fit(          # linhas 195–204
            X_tr, y_tr,
            steps_per_epoch=len(X_tr) // modelo.BATCH_SIZE,
            validation_steps=len(X_te) // modelo.BATCH_SIZE,
            batch_size=modelo.BATCH_SIZE,
            epochs=modelo.EPOCHS,
            validation_data=(X_te, y_te),
            callbacks=callbacks,
            verbose=2,
        )
    tempo = time.time() - t0

    # Melhor checkpoint → predição do fold de teste inteiro (linhas 207–208)
    model.load_weights(str(ckpt))
    y_score = model.predict(X_te, verbose=0).ravel()

    (dir_saida / "preds").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "id_imagem": [Path(c).name for c in cam_te],
        "id_vertebra": [Path(c).name[4:11] for c in cam_te],   # T02-E01-L01-S07.png → E01-L01
        "y_true": y_te.ravel().astype(int),
        "y_score": y_score,
    }).to_csv(dir_saida / "preds" / f"{filtro}_fold{fold}.csv", index=False)

    val_acc = historico.history["val_accuracy"]
    linha = {
        "filtro": filtro,
        "fold": fold,
        **metricas.calcular(y_te, y_score),
        "tempo_s": round(tempo, 1),
        "epocas": len(val_acc),
        "melhor_epoca": int(np.argmax(val_acc)) + 1,
        "val_acc_melhor": float(np.max(val_acc)),
        "n_treino": len(X_tr),
        "n_teste": len(X_te),
        "camadas_congeladas": n_congeladas,
    }
    ckpt.unlink(missing_ok=True)
    del model
    keras.backend.clear_session()
    return linha
