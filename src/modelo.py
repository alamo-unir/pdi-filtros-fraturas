"""MobileNet do PIBIC (seção 3.3 do plano; main.py, linhas 146–169, com o modelo base trocado)."""

from __future__ import annotations

FREEZE = 0.3            # main.py, linha 17
DENSE = 128             # linha 18
DROPOUT = 0.1           # linha 19
BATCH_SIZE = 64         # linha 20
EPOCHS = 60             # linha 21
INPUT_SHAPE = (128, 128, 3)  # linha 22
LR = 0.01               # linha 167
MOMENTUM = 0.9          # linha 167
MODELO_BASE = "MobileNet"


def criar_modelo():
    from tensorflow import keras

    base_model = keras.applications.MobileNet(include_top=False, input_shape=INPUT_SHAPE, weights="imagenet")

    # Congelar as primeiras 30% das camadas (linhas 152–154)
    num_layers = int(FREEZE * len(base_model.layers))
    for i in range(num_layers):
        base_model.layers[i].trainable = False

    # Cabeça (linhas 157–165)
    model = keras.models.Sequential([
        base_model,
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dense(DENSE, activation="relu"),
        keras.layers.BatchNormalization(),
        keras.layers.Flatten(),
        keras.layers.Dropout(DROPOUT),
        keras.layers.Dense(1, activation="sigmoid"),
    ])

    # Linha 167. As métricas customizadas com tf.bitwise saíram (não afetam o treino);
    # "accuracy" é a que os callbacks monitoram (val_accuracy).
    model.compile(
        optimizer=keras.optimizers.SGD(learning_rate=LR, momentum=MOMENTUM),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.5),
                 keras.metrics.AUC(name="auc", curve="ROC")],
    )
    return model, MODELO_BASE, num_layers
