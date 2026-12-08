"""Testes de src/filtros.py: forma/tipo, fundo preservado, controle = identidade,
respostas negativas preservadas e histograma só da ROI.

Rodar: docker compose run --rm exp pytest
"""

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from src import filtros
from src.filtros import FILTROS, aplicar, aplicar_float, carregar_config

RAIZ = Path(__file__).resolve().parents[1]
ORIGINAL = RAIZ / "data" / "original"


def roi_sintetica(seed=0, h=60, w=68):
    """ROI parecida com as reais: elipse com textura, fundo = 0 fora dela."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    elipse = ((yy - h / 2) / (h * 0.42)) ** 2 + ((xx - w / 2) / (w * 0.42)) ** 2 <= 1
    img = np.clip(rng.normal(120, 40, (h, w)), 5, 255).astype(np.uint8)
    img[~elipse] = 0
    return img


def rois_reais(n=6):
    caminhos = sorted(ORIGINAL.glob("*/T02-*.png"))[:: max(1, 1200 // n)][:n]
    return [np.asarray(Image.open(p)) for p in caminhos]


CFG = carregar_config()
PARAMS = {e["id"]: e["params"] for e in CFG["experimentos"]}
IMAGENS = [roi_sintetica(0), roi_sintetica(1)] + (rois_reais() if ORIGINAL.exists() else [])


def test_config_bate_com_filtros():
    ids = [e["id"] for e in CFG["experimentos"]]
    assert len(ids) == 15
    assert ids[0] == "controle"
    assert set(ids) == set(FILTROS)


@pytest.mark.parametrize("nome", list(FILTROS))
@pytest.mark.parametrize("idx", range(len(IMAGENS)))
def test_forma_tipo_fundo(nome, idx):
    img = IMAGENS[idx]
    out = aplicar(nome, img, **PARAMS[nome])
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert np.all(out[img == 0] == 0), "o fundo deve continuar 0"
    assert np.isfinite(aplicar_float(nome, img, **PARAMS[nome])).all()


@pytest.mark.parametrize("nome", list(FILTROS))
def test_deterministico(nome):
    img = IMAGENS[0]
    assert np.array_equal(aplicar(nome, img, **PARAMS[nome]), aplicar(nome, img, **PARAMS[nome]))


@pytest.mark.parametrize("idx", range(len(IMAGENS)))
def test_controle_identidade(idx):
    assert np.array_equal(aplicar("controle", IMAGENS[idx]), IMAGENS[idx])


@pytest.mark.parametrize("nome", ["media", "gaussiano", "mediana", "laplaciano", "highboost",
                                  "sobel", "roberts", "kirsch"])
def test_imagem_constante_nao_muda(nome):
    # Sem fundo e sem textura: suavização e aguçamento não podem alterar nada.
    img = np.full((20, 24), 100, np.uint8)
    assert np.array_equal(aplicar(nome, img, **PARAMS[nome]), img)


@pytest.mark.parametrize("nome", ["media", "gaussiano", "mediana", "contraste_adapt", "laplaciano",
                                  "highboost", "sobel", "roberts", "kirsch"])
def test_contorno_da_mascara_nao_cria_borda(nome):
    # ROI constante (elipse = 100) sobre fundo 0: com o fundo preenchido pelo pixel da ROI
    # mais próximo, nenhum filtro espacial pode criar contorno claro/escuro na fronteira.
    yy, xx = np.mgrid[:40, :50]
    elipse = ((yy - 20) / 15) ** 2 + ((xx - 25) / 19) ** 2 <= 1
    img = np.where(elipse, 100, 0).astype(np.uint8)
    out = aplicar(nome, img, **PARAMS[nome])
    assert np.all(out[elipse] == 100)
    assert np.all(out[~elipse] == 0)


def test_preencher_fundo_vizinho_mais_proximo():
    f = np.zeros((5, 5))
    f[2, 2] = 7.0
    f[2, 3] = 9.0
    g = filtros.preencher_fundo(f, f > 0)
    assert g[2, 0] == 7.0 and g[2, 4] == 9.0
    assert (g > 0).all()


def test_sobel_normalizado_por_4():
    # Degrau vertical 100 | 200: |Gx| = 4·100 na coluna da borda → g = f + 0,5·400/4 = f + 50
    img = np.full((10, 10), 100, np.uint8)
    img[:, 5:] = 200
    g = aplicar_float("sobel", img, peso=0.5)
    assert g[5, 4] == pytest.approx(150.0)
    assert g[5, 5] == pytest.approx(250.0)


def test_laplaciano_preserva_resposta_negativa():
    # Degrau 100 | 200: no lado escuro, junto à borda, f + ∇²f = 100 + (100 - 200) = 0.
    # Com o clip antes da soma (processamento.py), esse pixel ficaria em 100.
    img = np.full((10, 10), 100, np.uint8)
    img[:, 5:] = 200
    g = aplicar_float("laplaciano", img)
    assert g[5, 4] == pytest.approx(0.0)
    assert g[5, 5] == pytest.approx(300.0)


def test_highboost_valor_conhecido():
    img = np.full((9, 9), 100, np.uint8)
    img[4, 4] = 190
    # média 3×3 no centro = 100 + 90/9 = 110 → g = 190 + 2·(190 − 110) = 350
    assert aplicar_float("highboost", img, k=2.0)[4, 4] == pytest.approx(350.0)


def test_equalizacao_ignora_fundo():
    # ROI com valores 100..104 uniformes + muito fundo: o fundo não pode puxar a CDF.
    img = np.zeros((40, 40), np.uint8)
    img[10:30, 10:30] = (np.arange(400) % 5 + 100).reshape(20, 20)
    out = aplicar("equalizacao", img)
    roi = out[img > 0]
    # 5 níveis equiprováveis → T = 51, 102, 153, 204, 255
    # (se o fundo entrasse no histograma, o menor nível iria para ~217)
    assert sorted(np.unique(roi).tolist()) == [51, 102, 153, 204, 255]


def test_expansao_usa_minimo_da_roi():
    img = np.zeros((10, 10), np.uint8)
    img[2:8, 2:8] = np.linspace(50, 150, 36).reshape(6, 6).astype(np.uint8)
    out = aplicar("expansao", img)
    roi = out[img > 0]
    assert roi.min() == 0 and roi.max() == 255


def test_log_e_gamma_extremos():
    img = roi_sintetica(3)
    for nome in ("log", "gamma"):
        out = aplicar(nome, img, **PARAMS[nome])
        assert out[img == img.max()].min() == 255


def test_contraste_adapt_c_global():
    img = roi_sintetica(4)
    # Em região plana (σ_local = 0) o pixel não muda
    plano = np.full((15, 15), 80, np.uint8)
    assert np.array_equal(aplicar("contraste_adapt", plano, n=7), plano)
    # c usado = desvio-padrão global da ROI
    c = img[img > 0].astype(float).std()
    assert c > 0
    out = aplicar_float("contraste_adapt", img, n=7)
    assert out.shape == img.shape


def test_borda_e_reflect():
    assert filtros.BORDA == cv2.BORDER_REFLECT
