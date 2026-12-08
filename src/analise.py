"""Funções de análise dos resultados (seção 9 do plano).

Tudo aqui é puro NumPy/SciPy/statsmodels e roda no container `exp`.
As figuras e tabelas são geradas por scripts/analisar.py.

Convenções
- Métricas no CSV estão em [0, 1]; nas tabelas, em % (p.p. para os Δ).
- "Fold degenerado": fold em que o melhor checkpoint classifica quase tudo como
  uma única classe, isto é, min(sensibilidade, especificidade) < LIMIAR_DEGENERADO.
  Acontece quando o early stopping (paciência 5 em val_accuracy) para logo no início.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

METRICAS = ["auc", "acc", "prec", "sens", "esp", "f1"]
NOMES_METRICAS = {
    "auc": "AUC", "acc": "Acurácia", "prec": "Precisão",
    "sens": "Sensibilidade", "esp": "Especificidade", "f1": "F1",
}
LIMIAR_DEGENERADO = 0.20
K_FOLDS = 5


# ----------------------------------------------------------------------------- leitura

def carregar_metricas(caminho: Path, ordem: list[str]) -> pd.DataFrame:
    """Lê metricas.csv e confere que está completo (todos os filtros × 5 folds, 1 versão)."""
    df = pd.read_csv(caminho)
    if df.duplicated(["filtro", "fold"]).any():
        raise ValueError("metricas.csv tem pares (filtro, fold) duplicados")
    faltando = {(f, k) for f in ordem for k in range(K_FOLDS)} - set(zip(df.filtro, df.fold))
    if faltando:
        raise ValueError(f"metricas.csv incompleto: faltam {sorted(faltando)}")
    if df.versao_codigo.nunique() != 1:
        raise ValueError(f"versões de código misturadas: {df.versao_codigo.unique()}")
    df = df[df.filtro.isin(ordem)].copy()
    df["filtro"] = pd.Categorical(df.filtro, categories=ordem, ordered=True)
    df["degenerado"] = df[["sens", "esp"]].min(axis=1) < LIMIAR_DEGENERADO
    return df.sort_values(["filtro", "fold"]).reset_index(drop=True)


def carregar_preds(dir_preds: Path, ordem: list[str]) -> pd.DataFrame:
    """Predições out-of-fold: uma linha por imagem por filtro (1200 por filtro)."""
    partes = []
    for f in ordem:
        for k in range(K_FOLDS):
            p = pd.read_csv(dir_preds / f"{f}_fold{k}.csv")
            p["filtro"], p["fold"] = f, k
            partes.append(p)
    df = pd.concat(partes, ignore_index=True)
    n = df.groupby("filtro").id_imagem.nunique()
    if (n != df.groupby("filtro").size()).any():
        raise ValueError("imagem repetida nas predições de algum filtro")
    if n.nunique() != 1:
        raise ValueError(f"nº de imagens difere entre filtros: {n.to_dict()}")
    return df


def matriz_oof(preds: pd.DataFrame, ordem: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    """(y_true por imagem, tabela imagem × filtro de scores), alinhadas por id_imagem."""
    scores = preds.pivot(index="id_imagem", columns="filtro", values="y_score")[ordem]
    y = preds.drop_duplicates("id_imagem").set_index("id_imagem").y_true
    if (preds.groupby("id_imagem").y_true.nunique() != 1).any():
        raise ValueError("rótulo diferente para a mesma imagem entre filtros")
    return y.loc[scores.index].to_numpy().astype(int), scores


# ----------------------------------------------------------------------------- resumo

def resumo(df: pd.DataFrame) -> pd.DataFrame:
    """Média e desvio-padrão amostral (ddof=1) dos 5 folds, em %."""
    g = df.groupby("filtro", observed=True)
    out = pd.DataFrame(index=g.size().index)
    for m in METRICAS:
        out[f"{m}_media"] = g[m].mean() * 100
        out[f"{m}_dp"] = g[m].std(ddof=1) * 100
        out[f"{m}_mediana"] = g[m].median() * 100
    out["tempo_s_media"] = g.tempo_s.mean()
    out["epocas_media"] = g.epocas.mean()
    out["melhor_epoca_media"] = g.melhor_epoca.mean()
    out["folds_degenerados"] = g.degenerado.sum().astype(int)
    return out


def deltas(res: pd.DataFrame, controle: str = "controle") -> pd.DataFrame:
    """Δ (p.p.) da média de cada filtro em relação ao controle."""
    d = pd.DataFrame(index=res.index)
    for m in METRICAS:
        d[m] = res[f"{m}_media"] - res.loc[controle, f"{m}_media"]
    return d.drop(index=controle)


# ----------------------------------------------------------------------------- Friedman

def postos_por_fold(df: pd.DataFrame, metrica: str) -> pd.DataFrame:
    """Postos (1 = melhor) de cada filtro dentro de cada fold; empates recebem a média."""
    tab = df.pivot(index="fold", columns="filtro", values=metrica)
    return tab.apply(lambda linha: pd.Series(stats.rankdata(-linha.to_numpy()), index=linha.index), axis=1)


def friedman(df: pd.DataFrame, metrica: str) -> dict:
    tab = df.pivot(index="fold", columns="filtro", values=metrica)
    chi2, p = stats.friedmanchisquare(*[tab[c].to_numpy() for c in tab.columns])
    k, n = tab.shape[1], tab.shape[0]
    return {"metrica": metrica, "chi2": float(chi2), "gl": k - 1, "p": float(p), "k": k, "n": n,
            "postos_medios": postos_por_fold(df, metrica).mean()}


def diferenca_critica_nemenyi(k: int, n: int, alfa: float = 0.05) -> float:
    """CD de Nemenyi (Demšar, 2006): q_alfa · sqrt(k(k+1) / (6n)), q_alfa = range studentizado / √2."""
    q = stats.studentized_range.ppf(1 - alfa, k, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6 * n)))


# ----------------------------------------------------------------------------- DeLong

def _postos_medios(x: np.ndarray) -> np.ndarray:
    """Postos (1..N) com empates resolvidos pela média — igual a scipy.stats.rankdata."""
    return stats.rankdata(x, method="average")


def delong_pareado(y: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> dict:
    """Teste de DeLong (1988) para duas AUCs correlacionadas (mesmas amostras).

    Implementação rápida de Sun & Xu (2014). Devolve AUC1, AUC2, diferença, z e p bilateral.
    """
    y = np.asarray(y).astype(bool)
    m, n = int(y.sum()), int((~y).sum())
    aucs, v10, v01 = [], [], []
    for s in (np.asarray(s1, float), np.asarray(s2, float)):
        x, z = s[y], s[~y]
        tx, tz = _postos_medios(x), _postos_medios(z)
        txz = _postos_medios(np.concatenate([x, z]))
        aucs.append((txz[:m].sum() - m * (m + 1) / 2) / (m * n))
        v10.append((txz[:m] - tx) / n)
        v01.append(1.0 - (txz[m:] - tz) / m)
    s10, s01 = np.cov(np.vstack(v10)), np.cov(np.vstack(v01))
    cov = s10 / m + s01 / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    dif = aucs[0] - aucs[1]
    if var <= 0:
        return {"auc1": aucs[0], "auc2": aucs[1], "dif": dif, "z": 0.0, "p": 1.0}
    zval = dif / np.sqrt(var)
    return {"auc1": aucs[0], "auc2": aucs[1], "dif": dif, "z": float(zval),
            "p": float(2 * stats.norm.sf(abs(zval)))}


# ----------------------------------------------------------------------------- McNemar

def mcnemar_pareado(y: np.ndarray, s1: np.ndarray, s2: np.ndarray, limiar: float = 0.5) -> dict:
    """McNemar exato (binomial) sobre os acertos de dois classificadores nas mesmas amostras.

    b = só o 1º acerta; c = só o 2º acerta. p = teste binomial bilateral com n = b + c.
    """
    y = np.asarray(y).astype(int)
    a1 = (np.asarray(s1) > limiar).astype(int) == y
    a2 = (np.asarray(s2) > limiar).astype(int) == y
    b, c = int((a1 & ~a2).sum()), int((~a1 & a2).sum())
    p = 1.0 if b + c == 0 else float(stats.binomtest(b, b + c, 0.5).pvalue)
    return {"acc1": float(a1.mean()), "acc2": float(a2.mean()), "b": b, "c": c, "p": p}


def holm(pvalores) -> np.ndarray:
    """Correção de Holm–Bonferroni (p ajustados, monotônicos, limitados a 1)."""
    p = np.asarray(pvalores, float)
    ordem = np.argsort(p)
    m = len(p)
    ajust = np.empty(m)
    acum = 0.0
    for i, idx in enumerate(ordem):
        acum = max(acum, (m - i) * p[idx])
        ajust[idx] = min(1.0, acum)
    return ajust


def por_vertebra(preds: pd.DataFrame, ordem: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    """Agrega as 6 fatias de cada corpo vertebral (score médio) → 200 amostras independentes.
    Análise de sensibilidade: as fatias de uma vértebra são correlacionadas, então os testes
    por imagem (n = 1200) tendem a dar p-valores otimistas."""
    g = preds.groupby(["filtro", "id_vertebra"])
    agg = g.agg(y_true=("y_true", "first"), y_score=("y_score", "mean")).reset_index()
    if (g.y_true.nunique() != 1).any():
        raise ValueError("fatias da mesma vértebra com rótulos diferentes")
    scores = agg.pivot(index="id_vertebra", columns="filtro", values="y_score")[ordem]
    y = agg.drop_duplicates("id_vertebra").set_index("id_vertebra").y_true
    return y.loc[scores.index].to_numpy().astype(int), scores


def comparacoes_vs_controle(y: np.ndarray, scores: pd.DataFrame, controle: str = "controle") -> pd.DataFrame:
    """DeLong (AUC) e McNemar (acurácia) de cada filtro vs controle, nas predições OOF agregadas,
    com correção de Holm para as k-1 comparações."""
    linhas = []
    for f in scores.columns:
        if f == controle:
            continue
        d = delong_pareado(y, scores[f].to_numpy(), scores[controle].to_numpy())
        mc = mcnemar_pareado(y, scores[f].to_numpy(), scores[controle].to_numpy())
        linhas.append({"filtro": f, "auc_oof": d["auc1"] * 100, "auc_oof_controle": d["auc2"] * 100,
                       "dif_auc_oof": d["dif"] * 100, "z_delong": d["z"], "p_delong": d["p"],
                       "acc_oof": mc["acc1"] * 100, "acc_oof_controle": mc["acc2"] * 100,
                       "dif_acc_oof": (mc["acc1"] - mc["acc2"]) * 100,
                       "mcnemar_b": mc["b"], "mcnemar_c": mc["c"], "p_mcnemar": mc["p"]})
    out = pd.DataFrame(linhas).set_index("filtro")
    out["p_delong_holm"] = holm(out.p_delong)
    out["p_mcnemar_holm"] = holm(out.p_mcnemar)
    return out


# ----------------------------------------------------------------------------- formatação

def br(v: float, casas: int = 1) -> str:
    """Número com vírgula decimal (pt-BR). Trata -0,0 como 0,0."""
    s = f"{v:.{casas}f}"
    if s.lstrip("-").strip("0,.") == "":
        s = s.lstrip("-")
    return s.replace(".", ",")


def br_sinal(v: float, casas: int = 1) -> str:
    s = br(v, casas)
    return s if s.startswith("-") or s.strip("0,") == "" else "+" + s


def br_p(p: float) -> str:
    """p-valor em pt-BR: 3 casas, ou '< 0,001'."""
    return "< 0,001" if p < 0.001 else br(p, 3)
