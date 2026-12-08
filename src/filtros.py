"""Filtros de processamento de imagens aplicados às ROIs T2 (seção 5 do plano).

Regras comuns (seção 4 do plano):
- entrada: ROI em escala de cinza, uint8, tamanho original, fundo = 0;
- todo o cálculo é feito em float64 (nenhum clip intermediário: as respostas
  negativas dos operadores de derivada são preservadas até a soma final);
- antes do filtro, cada pixel de fundo recebe o valor do pixel da ROI mais
  próximo, para que o contorno da máscara não crie bordas artificiais (ajuste 1);
- bordas da imagem: BORDER_REFLECT (OpenCV) / mode="reflect" (SciPy), que são a
  mesma reflexão "fedcba|abcdef", igual para todos os filtros;
- depois do filtro a máscara de fundo é reaplicada (pixels que eram 0 voltam a 0);
- operações de histograma usam só os pixels != 0;
- no fim: arredondamento (np.rint), clip em [0, 255] e conversão para uint8.

As definições seguem o `processamento.py` da disciplina (Gonzalez & Woods), com
implementação vetorizada em OpenCV/NumPy/SciPy.

Observação: cv2.filter2D calcula correlação, não convolução. Para os núcleos
simétricos (média, gaussiano, Laplaciano) é o mesmo; para Sobel e Roberts só
muda o sinal da resposta, e usamos a magnitude/valor absoluto; para Kirsch o
conjunto das 8 máscaras é fechado sob rotação de 180°, então o máximo é o mesmo.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import yaml
from scipy import ndimage

BORDA = cv2.BORDER_REFLECT
RAIZ = Path(__file__).resolve().parents[1]
CONFIG_PADRAO = RAIZ / "configs" / "filtros.yaml"


# --------------------------------------------------------------------------- #
# Auxiliares
# --------------------------------------------------------------------------- #
def _correlacao(f: np.ndarray, w) -> np.ndarray:
    """Correlação em float64, sem clip, com borda refletida."""
    return cv2.filter2D(f, cv2.CV_64F, np.asarray(w, dtype=np.float64), borderType=BORDA)


def _media_local(f: np.ndarray, n: int) -> np.ndarray:
    return cv2.boxFilter(f, cv2.CV_64F, (n, n), normalize=True, borderType=BORDA)


# --------------------------------------------------------------------------- #
# Filtros: recebem f (float64) e a máscara (bool, True = ROI) e devolvem float64
# sem clip. A máscara só é usada pelas operações de histograma/estatística global.
# --------------------------------------------------------------------------- #
def controle(f, mascara):
    return f.copy()


# ---- Suavização ---- #
def media(f, mascara, tamanho=3):
    return _media_local(f, tamanho)


def gaussiano(f, mascara, tamanho=5, sigma=1.0):
    return cv2.GaussianBlur(f, (tamanho, tamanho), sigmaX=sigma, sigmaY=sigma, borderType=BORDA)


def mediana(f, mascara, tamanho=3):
    # mode="reflect" do SciPy = BORDER_REFLECT do OpenCV
    return ndimage.median_filter(f, size=tamanho, mode="reflect")


# ---- Transformações de intensidade ---- #
def log(f, mascara):
    # s = c·log(1 + r), c = 255 / log(1 + max)
    maximo = f.max()
    if maximo == 0:
        return f.copy()
    c = 255.0 / np.log1p(maximo)
    return c * np.log1p(f)


def gamma(f, mascara, gama=1.5):
    # s = c·r^γ, c = 255 / max^γ
    maximo = f.max()
    if maximo == 0:
        return f.copy()
    c = 255.0 / np.power(maximo, gama)
    return c * np.power(f, gama)


def alargamento(f, mascara):
    # Função por partes do processamento.py: (3/8 → 1/8) e (5/8 → 7/8)
    r = f / 255.0
    s = np.empty_like(r)
    m1 = r < 3 / 8
    m2 = (r >= 3 / 8) & (r < 5 / 8)
    m3 = r >= 5 / 8
    s[m1] = (1 / 8) / (3 / 8) * r[m1]
    s[m2] = (7 / 8 - 1 / 8) / (5 / 8 - 3 / 8) * (r[m2] - 3 / 8) + 1 / 8
    s[m3] = (1 - 7 / 8) / (1 - 5 / 8) * (r[m3] - 5 / 8) + 7 / 8
    return s * 255.0


# ---- Histograma ---- #
def equalizacao(f, mascara):
    # T(r) = 255 · CDF(r), com o histograma só dos pixels da ROI (≠ 0)
    valores = f[mascara].astype(np.int64)
    if valores.size == 0:
        return f.copy()
    hist = np.bincount(valores, minlength=256).astype(np.float64)
    cdf = np.cumsum(hist) / valores.size
    T = 255.0 * cdf
    return T[f.astype(np.int64)]


def expansao(f, mascara):
    # Min–max linear para [0, 255], com mínimo e máximo só dos pixels ≠ 0
    valores = f[mascara]
    if valores.size == 0:
        return f.copy()
    vmin, vmax = valores.min(), valores.max()
    if vmax == vmin:
        return f.copy()
    return (f - vmin) / (vmax - vmin) * 255.0


def contraste_adapt(f, mascara, n=7):
    # g = μ_local + (c / σ_local)·(f − μ_local), c = desvio-padrão global da ROI (≠ 0)
    valores = f[mascara]
    if valores.size == 0:
        return f.copy()
    c = float(valores.std())
    mu = _media_local(f, n)
    var = _media_local(f * f, n) - mu * mu
    sigma = np.sqrt(np.clip(var, 0.0, None))
    g = f.copy()
    # Janela "plana": o menor σ real numa janela 7×7 de inteiros é ~0,14 (um pixel
    # diferindo em 1); abaixo de 1e-3 é só erro numérico de E[f²] − μ², e o pixel fica igual.
    ok = sigma > 1e-3
    g[ok] = mu[ok] + (c / sigma[ok]) * (f[ok] - mu[ok])
    return g


# ---- Aguçamento ---- #
LAPLACIANO = [[0, -1, 0], [-1, 4, -1], [0, -1, 0]]
SOBEL_X = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
SOBEL_Y = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
ROBERTS_1 = [[0, 0, 0], [0, -1, 0], [0, 0, 1]]
ROBERTS_2 = [[0, 0, 0], [0, 0, -1], [0, 1, 0]]
KIRSCH = [
    [[5, 5, 5], [-3, 0, -3], [-3, -3, -3]],
    [[5, 5, -3], [5, 0, -3], [-3, -3, -3]],
    [[5, -3, -3], [5, 0, -3], [5, -3, -3]],
    [[-3, -3, -3], [5, 0, -3], [5, 5, -3]],
    [[-3, -3, -3], [-3, 0, -3], [5, 5, 5]],
    [[-3, -3, -3], [-3, 0, 5], [-3, 5, 5]],
    [[-3, -3, 5], [-3, 0, 5], [-3, -3, 5]],
    [[-3, 5, 5], [-3, 0, 5], [-3, -3, -3]],
]


def laplaciano(f, mascara):
    # g = f + ∇²f (máscara com centro positivo)
    return f + _correlacao(f, LAPLACIANO)


def highboost(f, mascara, k=2.0):
    # g = f + k·(f − média 3×3)
    return f + k * (f - _media_local(f, 3))


def sobel(f, mascara, peso=0.5):
    # g = f + peso·‖∇f‖/4 (magnitude euclidiana; 4 = soma dos pesos positivos de cada
    # máscara de Sobel, a mesma normalização do Kirsch; ajuste 2, docs/ajustes_filtros.md)
    gx = _correlacao(f, SOBEL_X)
    gy = _correlacao(f, SOBEL_Y)
    return f + peso * np.hypot(gx, gy) / 4.0


def roberts(f, mascara, peso=0.5):
    # g = f + peso·(|G1| + |G2|)
    g1 = _correlacao(f, ROBERTS_1)
    g2 = _correlacao(f, ROBERTS_2)
    return f + peso * (np.abs(g1) + np.abs(g2))


def kirsch(f, mascara, peso=0.5):
    # g = f + peso·max_k(R_k)/15 (15 = soma dos pesos positivos de cada máscara)
    respostas = np.stack([_correlacao(f, w) for w in KIRSCH])
    return f + peso * respostas.max(axis=0) / 15.0


FILTROS: dict[str, Callable[..., np.ndarray]] = {
    "controle": controle,
    "media": media,
    "gaussiano": gaussiano,
    "mediana": mediana,
    "log": log,
    "gamma": gamma,
    "alargamento": alargamento,
    "equalizacao": equalizacao,
    "expansao": expansao,
    "contraste_adapt": contraste_adapt,
    "laplaciano": laplaciano,
    "highboost": highboost,
    "sobel": sobel,
    "roberts": roberts,
    "kirsch": kirsch,
}


# --------------------------------------------------------------------------- #
# Interface pública
# --------------------------------------------------------------------------- #
def carregar_config(caminho: Path = CONFIG_PADRAO) -> dict:
    with open(caminho, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ids = [e["id"] for e in cfg["experimentos"]]
    if sorted(ids) != sorted(FILTROS):
        raise ValueError(f"filtros.yaml ({ids}) não corresponde a FILTROS ({list(FILTROS)})")
    return cfg


def preencher_fundo(f: np.ndarray, mascara: np.ndarray) -> np.ndarray:
    """Substitui cada pixel de fundo pelo valor do pixel da ROI mais próximo (distância euclidiana).

    Assim a vizinhança dos pixels da vértebra junto ao contorno é estendida a partir
    da própria ROI (como um BORDER_REPLICATE no contorno da máscara), e não a partir
    dos zeros do fundo. Sem isso, o aguçamento cria um contorno claro e a suavização
    um contorno escuro na fronteira vértebra/fundo (ajuste 1, docs/ajustes_filtros.md).
    """
    if mascara.all() or not mascara.any():
        return f.copy()
    _, (iy, ix) = ndimage.distance_transform_edt(~mascara, return_indices=True)
    return f[iy, ix]


def aplicar_float(nome: str, img: np.ndarray, **params) -> np.ndarray:
    """Aplica o filtro e reaplica a máscara; devolve float64 SEM clip (para inspeção).

    Ordem: máscara = (img > 0) → fundo preenchido com o pixel da ROI mais próximo →
    filtro (float64) → pixels de fundo voltam a 0.
    """
    if img.dtype != np.uint8 or img.ndim != 2:
        raise ValueError(f"Esperava imagem uint8 2D, recebi {img.dtype} {img.shape}")
    mascara = img > 0
    f = preencher_fundo(img.astype(np.float64), mascara)
    g = FILTROS[nome](f, mascara, **params)
    g = np.where(mascara, g, 0.0)
    return g


def aplicar(nome: str, img: np.ndarray, **params) -> np.ndarray:
    """Aplica o filtro `nome` com `params` à ROI uint8; devolve uint8 com o fundo = 0."""
    g = aplicar_float(nome, img, **params)
    return np.clip(np.rint(g), 0, 255).astype(np.uint8)
