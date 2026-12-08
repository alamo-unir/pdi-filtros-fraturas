"""Leitura da base T2, partição em folds e carregamento das imagens (igual ao main.py).

Referência: docs/pipeline_pibic.md e referencia/main.py (linhas citadas abaixo).

A partição e a ordem das imagens reproduzem a sequência de chamadas ao gerador
global do NumPy feita pelo main.py numa execução contínua:
    np.random.seed(42); np.random.shuffle(corpos)                  (linhas 33–34)
    para cada fold: shuffle(arange(n_treino)); shuffle(arange(n_teste))   (linhas 118–122, 184–185)
Aqui isso é feito com um RandomState(42) isolado e calculado para todos os folds de
uma vez, então o fold k recebe a mesma ordem mesmo quando os folds anteriores são
pulados (runner retomável) e mesmo que o TensorFlow mexa no estado global do NumPy.

O TensorFlow só é importado em `carregar_imagem` (o resto roda sem TF, nos testes locais).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

K_FOLDS = 5          # main.py, linha 16
SEED_FOLDS = 42      # main.py, linha 33
PONDERACAO = "T2"    # parâmetro `weight` de load_dataset (linha 95); aqui só T2
CROP_PAD = 80        # main.py, linha 91
ALTURA, LARGURA = 128, 128  # main.py, linha 22


def carregar_corpos(caminho_json: Path) -> dict:
    """Corpo vertebral → {Class, T1, T2}, na ordem do arquivo (main.py, linhas 25–30)."""
    with open(caminho_json, encoding="utf-8") as f:
        return json.load(f)


def listar_imagens(corpos: dict, selecao, weight: str = PONDERACAO) -> tuple[list[str], list[int]]:
    """Caminhos relativos e rótulos na ordem do main.py (linhas 100–112)."""
    caminhos, rotulos = [], []
    for corpo in selecao:
        info = corpos[corpo]
        if weight in ("T1T2", "T1"):
            for p in info["T1"]:
                caminhos.append(p)
                rotulos.append(info["Class"])
        if weight in ("T1T2", "T2"):
            for p in info["T2"]:
                caminhos.append(p)
                rotulos.append(info["Class"])
    return caminhos, rotulos


def particoes(corpos: dict, k: int = K_FOLDS, seed: int = SEED_FOLDS, weight: str = PONDERACAO) -> list[dict]:
    """Folds por corpo vertebral + permutação das imagens de treino e teste de cada fold."""
    rs = np.random.RandomState(seed)
    ordem = np.array(list(corpos.keys()))
    rs.shuffle(ordem)                                     # linhas 33–34

    folds = []
    for treino_idx, teste_idx in KFold(n_splits=k).split(ordem):   # linhas 179–183
        sel_treino, sel_teste = ordem[treino_idx], ordem[teste_idx]
        n_treino = len(listar_imagens(corpos, sel_treino, weight)[0])
        n_teste = len(listar_imagens(corpos, sel_teste, weight)[0])
        perm_treino = np.arange(n_treino)
        rs.shuffle(perm_treino)                           # load_dataset(treino), linhas 119–122
        perm_teste = np.arange(n_teste)
        rs.shuffle(perm_teste)                            # load_dataset(teste), linhas 119–122
        folds.append({
            "corpos_treino": sel_treino.tolist(),
            "corpos_teste": sel_teste.tolist(),
            "perm_treino": perm_treino,
            "perm_teste": perm_teste,
        })
    return folds


def carregar_imagem(caminho: Path) -> np.ndarray:
    """main.py, linhas 88–93: RGB → crop/pad 80×80 → resize 128×128 (bilinear). Valores 0–255 float32."""
    import tensorflow as tf
    from PIL import Image

    imagem = Image.open(caminho)
    imagem = imagem.convert("RGB")
    imagem = tf.image.resize_with_crop_or_pad(imagem, CROP_PAD, CROP_PAD)
    imagem = tf.image.resize(imagem, [ALTURA, LARGURA])
    return np.asarray(imagem)


def carregar_conjunto(raiz_filtro: Path, corpos: dict, selecao, perm: np.ndarray, weight: str = PONDERACAO):
    """Equivalente a load_dataset (linhas 95–128) lendo da base filtrada `raiz_filtro`.

    Devolve (caminhos, X, y), já na ordem embaralhada `perm`. X é float32 em [0, 1] (linha 115).
    """
    caminhos, rotulos = listar_imagens(corpos, selecao, weight)
    caminhos = np.array(caminhos)
    X = np.array([carregar_imagem(raiz_filtro / Path(c)) for c in caminhos]) / 255
    y = np.array(rotulos).reshape(-1, 1)
    return caminhos[perm], X[perm], y[perm]
