"""Testes das funções estatísticas de src/analise.py."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src import analise as A


def _delong_lento(y, s1, s2):
    """DeLong pela definição (componentes estruturais, O(m·n)), para conferência."""
    y = np.asarray(y).astype(bool)
    aucs, v10, v01 = [], [], []
    for s in (s1, s2):
        x, z = s[y], s[~y]
        psi = (x[:, None] > z[None, :]) + 0.5 * (x[:, None] == z[None, :])
        aucs.append(psi.mean())
        v10.append(psi.mean(axis=1))
        v01.append(psi.mean(axis=0))
    m, n = y.sum(), (~y).sum()
    cov = np.cov(np.vstack(v10)) / m + np.cov(np.vstack(v01)) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    return aucs[0], aucs[1], (aucs[0] - aucs[1]) / np.sqrt(var)


def test_delong_confere_com_definicao_e_sklearn():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    s1 = np.round(y * 0.8 + rng.normal(0, 1, 300), 1)   # com empates
    s2 = np.round(y * 0.4 + rng.normal(0, 1, 300), 1)
    r = A.delong_pareado(y, s1, s2)
    a1, a2, z = _delong_lento(y, s1, s2)
    assert r["auc1"] == pytest.approx(roc_auc_score(y, s1))
    assert r["auc1"] == pytest.approx(a1) and r["auc2"] == pytest.approx(a2)
    assert r["z"] == pytest.approx(z)


def test_delong_scores_iguais_p_1():
    y = np.array([0, 0, 1, 1, 0, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8, 0.2, 0.9])
    assert A.delong_pareado(y, s, s)["p"] == 1.0


def test_mcnemar_contagens_discordantes():
    y = np.array([1, 1, 0, 0, 1, 0])
    s1 = np.array([0.9, 0.9, 0.1, 0.1, 0.9, 0.9])   # erra a última
    s2 = np.array([0.1, 0.1, 0.1, 0.1, 0.9, 0.1])   # erra as duas primeiras
    r = A.mcnemar_pareado(y, s1, s2)
    assert (r["b"], r["c"]) == (2, 1)
    assert r["p"] == pytest.approx(1.0)


def test_holm():
    assert A.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert A.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_diferenca_critica_tabela_demsar():
    # Demšar (2006), tabela 5(a): q_0,05 = 3,164 para k = 10
    assert A.diferenca_critica_nemenyi(10, 6) == pytest.approx(3.164 * np.sqrt(10 * 11 / 36), abs=0.01)


def test_postos_por_fold_melhor_eh_1():
    df = pd.DataFrame({"fold": [0, 0, 0], "filtro": ["a", "b", "c"], "auc": [0.7, 0.9, 0.7]})
    p = A.postos_por_fold(df, "auc").iloc[0]
    assert p["b"] == 1 and p["a"] == p["c"] == 2.5


def test_formatacao_br():
    assert A.br(73.649) == "73,6"
    assert A.br(-0.04) == "0,0"
    assert A.br_sinal(2.0) == "+2,0" and A.br_sinal(-1.25, 2) == "-1,25" and A.br_sinal(0.0) == "0,0"
    assert A.br_p(0.0004) == "< 0,001" and A.br_p(0.0625) == "0,062"
