"""Análise dos 75 treinos (passo 7 do roteiro; seção 9 do plano).

Entradas (vindas do Colab, em results/):
    metricas.csv, preds/<filtro>_fold<k>.csv, logs/, ambiente.json
Saídas:
    results/tabelas/*.csv       tabelas completas (números com ponto, para conferência)
    results/tabelas/*.tex       fragmentos LaTeX (\\input no artigo/slides), vírgula decimal
    results/tabelas/numeros.tex macros \\res{filtro}{metrica} etc. para citar números no texto
    results/figs/*.pdf|png      figuras
    results/analise_resumo.txt  resumo legível de tudo

Uso:
    docker compose run --rm exp python scripts/analisar.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from src import analise as A  # noqa: E402
from src.filtros import carregar_config  # noqa: E402

# ---------------------------------------------------------------- estilo (paleta de referência)
TINTA, TINTA_SEC = "#191919", "#666666"
GRADE, EIXO = "#e7e7e7", "#c2c2c2"
CORES_CAT = {  # ordem categórica fixa: azul, laranja, água, amarelo; controle em cinza neutro
    "controle": "#666666",
    "suavizacao": "#257de0",
    "intensidade": "#f47230",
    "histograma": "#00b894",
    "agucamento": "#f2a600",
}
DIVERGENTE = LinearSegmentedColormap.from_list("azul_cinza_vermelho", ["#ec4647", "#efefef", "#2370cd"])
LARGURA = 6.3  # polegadas ≈ largura do texto no A4 com margens ABNT (16 cm)

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "text.color": TINTA, "axes.labelcolor": TINTA_SEC, "axes.edgecolor": EIXO,
    "xtick.color": TINTA_SEC, "ytick.color": TINTA, "xtick.labelsize": 7, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.formatter.use_locale": False, "pdf.fonttype": 42, "savefig.facecolor": "white",
})


def virgula(ax, eixo="x", casas=0):
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: A.br(v, casas))
    (ax.xaxis if eixo == "x" else ax.yaxis).set_major_formatter(fmt)


def salvar(fig, destino: Path) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(destino.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figuras

def fig_pontos(df, res, nomes, cats, nomes_cat, destino):
    """AUC e acurácia por filtro: média ± dp (barra de erro) + cada fold; linha tracejada = controle."""
    ordem = res.sort_values("auc_media").index.tolist()  # pior embaixo, melhor em cima
    ypos = {f: i for i, f in enumerate(ordem)}
    fig, eixos = plt.subplots(1, 2, figsize=(LARGURA, 3.7), sharey=True, gridspec_kw={"wspace": 0.08})
    rng = np.random.default_rng(0)
    for ax, m in zip(eixos, ["auc", "acc"]):
        ax.axvline(res.loc["controle", f"{m}_media"], color=TINTA_SEC, ls=(0, (4, 3)), lw=1, zorder=1)
        for f in ordem:
            y, cor = ypos[f], CORES_CAT[cats[f]]
            sub = df[df.filtro == f]
            jit = rng.uniform(-0.18, 0.18, len(sub))
            ok, deg = ~sub.degenerado.to_numpy(), sub.degenerado.to_numpy()
            ax.scatter(sub[m].to_numpy()[ok] * 100, y + jit[ok], s=10, facecolor="white", edgecolor=cor,
                       lw=0.9, zorder=2)
            ax.scatter(sub[m].to_numpy()[deg] * 100, y + jit[deg], s=16, marker="x", color=cor, lw=1.1, zorder=2)
            ax.errorbar(res.loc[f, f"{m}_media"], y, xerr=res.loc[f, f"{m}_dp"], fmt="o", ms=5.5,
                        color=cor, mec="white", mew=0.8, elinewidth=1.6, capsize=0, zorder=3)
        ax.set_title(A.NOMES_METRICAS[m] + " (%)", loc="left", color=TINTA)
        ax.grid(axis="x", color=GRADE, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        virgula(ax)
    eixos[0].set_yticks(range(len(ordem)))
    eixos[0].set_yticklabels([nomes[f] for f in ordem])
    for rot in eixos[0].get_yticklabels():
        if rot.get_text() == nomes["controle"]:
            rot.set_fontweight("bold")
    leg = [Line2D([], [], marker="o", ls="", ms=6, color=CORES_CAT[c], label=nomes_cat[c])
           for c in CORES_CAT]
    leg += [Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec=TINTA_SEC, label="fold"),
            Line2D([], [], marker="x", ls="", ms=5, color=TINTA_SEC, label="fold degenerado"),
            Line2D([], [], ls=(0, (4, 3)), color=TINTA_SEC, label="média do controle")]
    fig.legend(handles=leg, loc="lower center", ncol=4, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, -0.07), handletextpad=0.3, columnspacing=1.2)
    salvar(fig, destino)


def fig_heatmap(dl, nomes, destino):
    """Δ (p.p.) vs controle: filtros (ordenados por ΔAUC) × 6 métricas."""
    dl = dl.sort_values("auc", ascending=False)
    lim = float(np.ceil(np.abs(dl.to_numpy()).max() / 5) * 5)
    fig, ax = plt.subplots(figsize=(LARGURA, 4.2))
    im = ax.imshow(dl.to_numpy(), cmap=DIVERGENTE, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(dl.shape[0]):
        for j in range(dl.shape[1]):
            v = dl.iat[i, j]
            ax.text(j, i, A.br_sinal(v), ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v) > 0.6 * lim else TINTA)
    ax.set_xticks(range(dl.shape[1]), [A.NOMES_METRICAS[m] for m in dl.columns])
    ax.set_yticks(range(dl.shape[0]), [nomes[f] for f in dl.index])
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Δ em relação ao controle (p.p.)", color=TINTA_SEC)
    cb.outline.set_visible(False)
    virgula(cb.ax, "y")
    salvar(fig, destino)


def fig_roc(y, scores, res, comp, nomes, destino):
    """ROC out-of-fold agregada (1200 imagens): controle vs 3 melhores e vs 3 piores (por AUC média)."""
    filtros = res.drop(index="controle").sort_values("auc_media", ascending=False).index.tolist()
    grupos = [("3 maiores AUC médias", filtros[:3]), ("3 menores AUC médias", filtros[-3:][::-1])]
    cores = ["#257de0", "#f47230", "#00b894"]  # slots 1–3 (validam todos os pares)
    fig, eixos = plt.subplots(1, 2, figsize=(LARGURA, 3.0), sharey=True, gridspec_kw={"wspace": 0.08})

    def curva(ax, f, cor, ls="-"):
        fpr, tpr, _ = roc_curve(y, scores[f])
        auc = comp.loc[f, "auc_oof"] if f in comp.index else comp.auc_oof_controle.iloc[0]
        ax.plot(fpr * 100, tpr * 100, color=cor, lw=1.6, ls=ls, label=f"{nomes[f]} ({A.br(auc)})")

    for ax, (titulo, fs) in zip(eixos, grupos):
        ax.plot([0, 100], [0, 100], color=EIXO, lw=0.8)
        curva(ax, "controle", TINTA_SEC, (0, (4, 3)))
        for f, cor in zip(fs, cores):
            curva(ax, f, cor)
        ax.set_title(titulo, loc="left", color=TINTA)
        ax.set_xlabel("1 − especificidade (%)")
        ax.set_xlim(0, 100), ax.set_ylim(0, 100)
        ax.set_aspect("equal")
        ax.grid(color=GRADE, lw=0.6)
        ax.legend(loc="lower right", frameon=False, fontsize=6.5, title="AUC OOF (%)", title_fontsize=6.5)
    eixos[0].set_ylabel("Sensibilidade (%)")
    salvar(fig, destino)


def fig_cd(fr, nemenyi_p, nomes, destino, tamanho=(LARGURA, 2.6), fonte=7, titulo=True):
    """Diagrama de diferença crítica (postos médios de Friedman; barras ligam filtros
    sem diferença significativa pelo Nemenyi)."""
    import scikit_posthocs as sp
    # o posto vai dentro do rótulo para sair com vírgula decimal
    rotulo = {f: f"{nomes[f]} ({A.br(r)})" for f, r in fr["postos_medios"].items()}
    postos = fr["postos_medios"].rename(index=rotulo)
    sig = nemenyi_p.rename(index=rotulo, columns=rotulo)
    fig, ax = plt.subplots(figsize=tamanho)
    sp.critical_difference_diagram(postos, sig, ax=ax, label_fmt_left="{label}  ",
                                   label_fmt_right="  {label}",
                                   label_props={"fontsize": fonte, "color": TINTA},
                                   color_palette=[TINTA_SEC] * len(postos))
    if titulo:
        ax.set_title(f"{A.NOMES_METRICAS[fr['metrica']]}: Friedman χ²({fr['gl']}) = {A.br(fr['chi2'], 2)}, "
                     f"p = {A.br_p(fr['p'])}", fontsize=8, color=TINTA, loc="left", pad=22)
    salvar(fig, destino)


# ---------------------------------------------------------------- tabelas LaTeX

def tex_sinal(v: float, casas: int = 1) -> str:
    """Δ com sinal para LaTeX: sinal de menos tipográfico (não quebra linha como o hífen)."""
    s = A.br_sinal(v, casas)
    return r"\textminus{}" + s[1:] if s.startswith("-") else s


def pgf_slides(df, res, cats, nomes, destino):
    """Macros pgfplots para os gráficos nativos dos slides (nada digitado à mão nos .tex):
    \\pdirotulosauc, \\pdiplotsauc (média ± dp por filtro, cada partição, partições degeneradas),
    \\pdimediacontroleauc, \\pdiplotscontrole (AUC das 5 partições do controle)."""
    ordem = res.sort_values("auc_media").index.tolist()          # y = 0 é a menor AUC média
    ypos = {f: i for i, f in enumerate(ordem)}
    rot = ",".join("{" + (rf"\textbf{{{nomes[f]}}}" if f == "controle" else nomes[f]) + "}" for f in ordem)
    cor = {"controle": "ctrl", "suavizacao": "suav", "intensidade": "intens",
           "histograma": "hist", "agucamento": "agu"}
    medias = []
    for c in cor:
        pts = " ".join(f"({res.loc[f, 'auc_media']:.2f},{ypos[f]}) +- ({res.loc[f, 'auc_dp']:.2f},0)"
                       for f in ordem if cats[f] == c)
        medias.append(rf"\addplot[only marks, mark=*, mark size=2.2pt, color={cor[c]}, "
                      rf"error bars/.cd, x dir=both, x explicit, error bar style={{line width=1.1pt, color={cor[c]}}}] "
                      rf"coordinates {{{pts}}};")
    ok = df[~df.degenerado]
    deg = df[df.degenerado]
    folds_ok = " ".join(f"({r.auc * 100:.2f},{ypos[r.filtro]})" for r in ok.itertuples())
    folds_deg = " ".join(f"({r.auc * 100:.2f},{ypos[r.filtro]})" for r in deg.itertuples())
    corpo_auc = [
        rf"\addplot[only marks, mark=o, mark size=1.2pt, color=black!45] coordinates {{{folds_ok}}};",
        rf"\addplot[only marks, mark=x, mark size=2.2pt, thick, color=verm] coordinates {{{folds_deg}}};",
        *medias,
    ]

    ctrl = df[df.filtro == "controle"].sort_values("fold")
    pts_ok = " ".join(f"({r.fold + 1},{r.auc * 100:.2f})" for r in ctrl.itertuples() if not r.degenerado)
    pts_deg = " ".join(f"({r.fold + 1},{r.auc * 100:.2f})" for r in ctrl.itertuples() if r.degenerado)
    rotulos_ep = " ".join(
        rf"\node[above=3pt, font=\tiny, color=black!70] at (axis cs:{r.fold + 1},{r.auc * 100:.2f}) "
        rf"{{ép. {r.melhor_epoca}}};" for r in ctrl.itertuples())
    corpo_ctrl = [
        rf"\addplot[ycomb, thick, color=ctrl!60] coordinates {{{pts_ok} {pts_deg}}};",
        rf"\addplot[only marks, mark=*, mark size=2.6pt, color=ctrl] coordinates {{{pts_ok}}};",
        rf"\addplot[only marks, mark=x, mark size=3.4pt, very thick, color=verm] coordinates {{{pts_deg}}};",
        rotulos_ep,
    ]
    # pgfplots não aceita "coordinates {}" vazio
    corpo_auc = [l for l in corpo_auc if "coordinates {}" not in l]
    corpo_ctrl = [l for l in corpo_ctrl if "coordinates {}" not in l]
    linhas = [
        "% Gerado por scripts/analisar.py — não editar à mão.",
        rf"\def\pdirotulosauc{{{rot}}}",
        rf"\def\pdiymaxauc{{{len(ordem) - 1 + 0.7}}}",
        rf"\def\pdimediacontroleauc{{{res.loc['controle', 'auc_media']:.2f}}}",
        r"\def\pdiplotsauc{" + "\n".join(corpo_auc) + "}",
        r"\def\pdiplotscontrole{" + "\n".join(corpo_ctrl) + "}",
    ]
    destino.write_text("\n".join(linhas) + "\n", encoding="utf-8")


def tex_slides(res, dl, comp, nomes, destino):
    """Tabela resumida para os slides: ordenada por AUC média, com Δ e p (Holm, por corpo vertebral)."""
    ordem = res.sort_values("auc_media", ascending=False).index.tolist()
    linhas = [r"\begin{tabular}{lccccc}", r"\toprule",
              r"Filtro & AUC (\%) & Acurácia (\%) & $\Delta$AUC (p.p.) & $p$ DeLong$^{*}$ & Deg.\\",
              r"\midrule"]
    for f in ordem:
        r = res.loc[f]
        auc = f"{A.br(r.auc_media)} $\\pm$ {A.br(r.auc_dp)}"
        acc = f"{A.br(r.acc_media)} $\\pm$ {A.br(r.acc_dp)}"
        if f == "controle":
            nome, delta, p = rf"\textbf{{{nomes[f]}}}", "---", "---"
        else:
            nome, delta = nomes[f], tex_sinal(dl.loc[f, "auc"])
            pv = comp.loc[f, "p_delong_holm_vert"]
            p = rf"\textbf{{{A.br_p(pv)}}}" if pv < 0.05 else A.br_p(pv)
        linhas.append(f"{nome} & {auc} & {acc} & {delta} & {p} & {int(r.folds_degenerados)}" + r"\\")
    linhas += [r"\bottomrule", r"\end{tabular}"]
    destino.write_text("\n".join(linhas) + "\n", encoding="utf-8")


def tex_resultados(res, nomes, cats, nomes_cat, ordem, destino):
    """Tabela principal: 15 linhas × 6 métricas (média ± dp) + folds degenerados.
    Negrito = maior média da coluna. Agrupada por categoria, controle no topo."""
    melhores = {m: res[f"{m}_media"].round(1).max() for m in A.METRICAS}
    linhas = [r"\begin{tabular}{l" + "c" * len(A.METRICAS) + "c}", r"\toprule",
              "Filtro & " + " & ".join(A.NOMES_METRICAS[m] for m in A.METRICAS) + r" & Deg.\\",
              r"\midrule"]
    cat_ant = None
    for f in ordem:
        if cat_ant is not None and cats[f] != cat_ant:
            linhas.append(r"\midrule")
        if cats[f] != cat_ant and cats[f] != "controle":
            linhas.append(rf"\multicolumn{{{len(A.METRICAS) + 2}}}{{l}}{{\textit{{{nomes_cat[cats[f]]}}}}}\\")
        cat_ant = cats[f]
        cels = []
        for m in A.METRICAS:
            media, dp = res.loc[f, f"{m}_media"], res.loc[f, f"{m}_dp"]
            txt = A.br(media)
            if round(media, 1) == melhores[m]:
                txt = rf"\textbf{{{txt}}}"
            cels.append(rf"{txt} $\pm$ {A.br(dp)}")
        nome = rf"\textbf{{{nomes[f]}}}" if f == "controle" else rf"\quad {nomes[f]}"
        linhas.append(f"{nome} & " + " & ".join(cels) + f" & {res.loc[f, 'folds_degenerados']}" + r"\\")
    linhas += [r"\bottomrule", r"\end{tabular}"]
    destino.write_text("\n".join(linhas) + "\n", encoding="utf-8")


def tex_delta(dl, comp, res, nomes, destino):
    """Δ vs controle (p.p.) ordenado por ΔAUC, com AUC/acurácia OOF e p-valores (Holm)."""
    dl = dl.sort_values("auc", ascending=False)
    linhas = [r"\begin{tabular}{lcccccc}", r"\toprule",
              r"Filtro & $\Delta$AUC & $\Delta$Acur. & AUC OOF & $p$ DeLong & Acur. OOF & $p$ McNemar\\",
              r"\midrule",
              rf"\textit{{{nomes['controle']}}} & --- & --- & {A.br(comp.auc_oof_controle.iloc[0])} & --- & "
              rf"{A.br(comp.acc_oof_controle.iloc[0])} & ---\\", r"\midrule"]
    for f in dl.index:
        c = comp.loc[f]
        linhas.append(f"{nomes[f]} & {tex_sinal(dl.loc[f, 'auc'])} & {tex_sinal(dl.loc[f, 'acc'])} & "
                      f"{A.br(c.auc_oof)} & {A.br_p(c.p_delong_holm)} & {A.br(c.acc_oof)} & "
                      f"{A.br_p(c.p_mcnemar_holm)}" + r"\\")
    linhas += [r"\bottomrule", r"\end{tabular}"]
    destino.write_text("\n".join(linhas) + "\n", encoding="utf-8")


def tex_tempo(res, nomes, ordem, destino):
    linhas = [r"\begin{tabular}{lcccc}", r"\toprule",
              r"Filtro & Tempo (s) & Épocas & Melhor época & Folds degenerados\\", r"\midrule"]
    for f in ordem:
        r = res.loc[f]
        linhas.append(f"{nomes[f]} & {A.br(r.tempo_s_media)} & {A.br(r.epocas_media)} & "
                      f"{A.br(r.melhor_epoca_media)} & {r.folds_degenerados}" + r"\\")
    linhas += [r"\bottomrule", r"\end{tabular}"]
    destino.write_text("\n".join(linhas) + "\n", encoding="utf-8")


def tex_numeros(res, dl, comp, frs, cd, amb, df, destino):
    """Macros para citar números no texto sem digitá-los à mão.
    \\res{filtro}{metrica} → média (%), \\dpres{...} → dp, \\delta{...} → Δ (p.p., com sinal),
    \\stat{chave} → demais valores."""
    defs = []

    def d(chave, valor):
        defs.append(rf"\expandafter\def\csname pdi@{chave}\endcsname{{{valor}}}")

    for f in res.index:
        for m in A.METRICAS:
            d(f"res-{f}-{m}", A.br(res.loc[f, f"{m}_media"]))
            d(f"dp-{f}-{m}", A.br(res.loc[f, f"{m}_dp"]))
            d(f"med-{f}-{m}", A.br(res.loc[f, f"{m}_mediana"]))
            if f in dl.index:
                d(f"delta-{f}-{m}", tex_sinal(dl.loc[f, m]))
        d(f"deg-{f}", int(res.loc[f, "folds_degenerados"]))
        d(f"tempo-{f}", A.br(res.loc[f, "tempo_s_media"]))
        d(f"epocas-{f}", A.br(res.loc[f, "epocas_media"]))
        if f in comp.index:
            c = comp.loc[f]
            d(f"aucoof-{f}", A.br(c.auc_oof))
            d(f"accoof-{f}", A.br(c.acc_oof))
            d(f"pdelong-{f}", A.br_p(c.p_delong))
            d(f"pdelongholm-{f}", A.br_p(c.p_delong_holm))
            d(f"pmcnemar-{f}", A.br_p(c.p_mcnemar))
            d(f"pmcnemarholm-{f}", A.br_p(c.p_mcnemar_holm))
            d(f"aucvert-{f}", A.br(c.auc_oof_vert))
            d(f"pdelongholmvert-{f}", A.br_p(c.p_delong_holm_vert))
            d(f"pmcnemarholmvert-{f}", A.br_p(c.p_mcnemar_holm_vert))
    d("aucoof-controle", A.br(comp.auc_oof_controle.iloc[0]))
    d("accoof-controle", A.br(comp.acc_oof_controle.iloc[0]))
    d("aucvert-controle", A.br(comp.auc_oof_controle_vert.iloc[0]))
    for fr in frs:
        d(f"friedmanchi-{fr['metrica']}", A.br(fr["chi2"], 2))
        d(f"friedmanp-{fr['metrica']}", A.br_p(fr["p"]))
    d("friedmangl", frs[0]["gl"])
    d("cdnemenyi", A.br(cd, 2))
    d("ntreinos", len(df))
    d("ndegenerados", int(df.degenerado.sum()))
    d("limiardeg", A.br(A.LIMIAR_DEGENERADO * 100, 0))
    d("tempototalmin", A.br(df.tempo_s.sum() / 60, 0))
    est = RAIZ / "results" / "estatisticas_filtros.csv"  # alteração das imagens (gerar_bases.py)
    if est.exists():
        for _, r in pd.read_csv(est).iterrows():
            d(f"dabs-{r.filtro}", A.br(r.delta_abs_medio))
            d(f"corte-{r.filtro}", A.br(r.pct_cortado_acima_255 + r.pct_cortado_abaixo_0))
    d("tf", amb["tensorflow"])
    d("keras", amb["keras"])
    d("gpu", amb["gpu"])
    d("pythoncolab", amb["python"])
    corpo = "\n".join([
        "% Gerado por scripts/analisar.py — não editar à mão.",
        r"\makeatletter",
        *defs,
        r"\newcommand{\res}[2]{\csname pdi@res-#1-#2\endcsname}",
        r"\newcommand{\dpres}[2]{\csname pdi@dp-#1-#2\endcsname}",
        r"\newcommand{\medres}[2]{\csname pdi@med-#1-#2\endcsname}",
        r"\newcommand{\dres}[2]{\csname pdi@delta-#1-#2\endcsname}",
        r"\newcommand{\stat}[1]{\csname pdi@#1\endcsname}",
        r"\makeatother",
    ])
    destino.write_text(corpo + "\n", encoding="utf-8")


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=RAIZ / "results")
    args = ap.parse_args()
    R = args.results
    dir_tab, dir_fig = R / "tabelas", R / "figs"
    dir_tab.mkdir(parents=True, exist_ok=True)
    dir_fig.mkdir(parents=True, exist_ok=True)

    cfg = carregar_config()
    ordem = [e["id"] for e in cfg["experimentos"]]
    nomes = {e["id"]: e["nome"] for e in cfg["experimentos"]}
    cats = {e["id"]: e["categoria"] for e in cfg["experimentos"]}
    nomes_cat = cfg["categorias"]
    amb_lista = json.loads((R / "ambiente.json").read_text(encoding="utf-8"))
    chaves_amb = {(a["tensorflow"], a["keras"], a["gpu"], a["versao_codigo"]) for a in amb_lista}
    amb = amb_lista[-1]

    df = A.carregar_metricas(R / "metricas.csv", ordem)
    preds = A.carregar_preds(R / "preds", ordem)
    y, scores = A.matriz_oof(preds, ordem)

    # confere: métricas do CSV = recalculadas a partir das predições (auditoria)
    # (os scores no CSV de predições têm ~7 algarismos; tolera-se diferença mínima de arredondamento)
    from src.metricas import calcular
    dif_max = 0.0
    for (f, k), p in preds.groupby(["filtro", "fold"]):
        rec = calcular(p.y_true.to_numpy(), p.y_score.to_numpy())
        lin = df[(df.filtro == f) & (df.fold == k)].iloc[0]
        for m in A.METRICAS:
            dif_max = max(dif_max, abs(rec[m] - lin[m]))
            if abs(rec[m] - lin[m]) > 1e-3:
                raise ValueError(f"{f} fold {k}: {m} do CSV ({lin[m]}) ≠ recalculado ({rec[m]})")

    res = A.resumo(df)
    dl = A.deltas(res)
    comp = A.comparacoes_vs_controle(y, scores)
    y_v, scores_v = A.por_vertebra(preds, ordem)
    comp_v = A.comparacoes_vs_controle(y_v, scores_v)
    for c in ("auc_oof", "dif_auc_oof", "p_delong", "p_delong_holm", "acc_oof", "p_mcnemar", "p_mcnemar_holm"):
        comp[f"{c}_vert"] = comp_v[c]
    comp["auc_oof_controle_vert"] = comp_v.auc_oof_controle
    frs = [A.friedman(df, m) for m in A.METRICAS]
    cd = A.diferenca_critica_nemenyi(len(ordem), A.K_FOLDS)

    import scikit_posthocs as sp
    nemenyi = {}
    for fr in frs:
        tab = df.pivot(index="fold", columns="filtro", values=fr["metrica"])
        nemenyi[fr["metrica"]] = sp.posthoc_nemenyi_friedman(tab.to_numpy())
        nemenyi[fr["metrica"]].index = nemenyi[fr["metrica"]].columns = list(tab.columns)

    # ---- CSVs
    res.round(4).to_csv(dir_tab / "resumo_por_filtro.csv")
    dl.round(4).to_csv(dir_tab / "delta_vs_controle.csv")
    comp.round(6).to_csv(dir_tab / "comparacoes_vs_controle.csv")
    pd.DataFrame([{k: v for k, v in fr.items() if k != "postos_medios"} for fr in frs]).to_csv(
        dir_tab / "friedman.csv", index=False)
    pd.DataFrame({fr["metrica"]: fr["postos_medios"] for fr in frs}).round(3).to_csv(dir_tab / "postos_medios.csv")
    nemenyi["auc"].round(4).to_csv(dir_tab / "nemenyi_auc.csv")
    df[df.degenerado][["filtro", "fold", "sens", "esp", "auc", "epocas", "melhor_epoca"]].to_csv(
        dir_tab / "folds_degenerados.csv", index=False)

    # ---- LaTeX
    tex_resultados(res, nomes, cats, nomes_cat, ordem, dir_tab / "tab_resultados.tex")
    tex_delta(dl, comp, res, nomes, dir_tab / "tab_delta.tex")
    tex_tempo(res, nomes, ordem, dir_tab / "tab_tempo.tex")
    tex_slides(res, dl, comp, nomes, dir_tab / "tab_slides.tex")
    pgf_slides(df, res, cats, nomes, dir_tab / "pgf_slides.tex")
    tex_numeros(res, dl, comp, frs, cd, amb, df, dir_tab / "numeros.tex")

    # ---- figuras
    fig_pontos(df, res, nomes, cats, nomes_cat, dir_fig / "auc_acuracia_por_filtro")
    fig_heatmap(dl, nomes, dir_fig / "heatmap_delta")
    fig_roc(y, scores, res, comp, nomes, dir_fig / "roc_melhores_piores")
    for m in ("auc", "acc"):
        fr = next(x for x in frs if x["metrica"] == m)
        fig_cd(fr, nemenyi[m], nomes, dir_fig / f"diferenca_critica_{m}")
        # versão para os slides: figura menor (texto proporcionalmente maior), sem título
        fig_cd(fr, nemenyi[m], nomes, dir_fig / f"diferenca_critica_{m}_slides",
               tamanho=(4.4, 2.7), fonte=7, titulo=False)

    # ---- resumo legível
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    txt = []
    txt.append(f"Treinos: {len(df)} | versão {df.versao_codigo.iloc[0]} | ambientes: {sorted(chaves_amb)}")
    txt.append(f"GPU por treino: {df.ambiente.value_counts().to_dict()} | determinismo: "
               f"{df.determinismo.value_counts().to_dict()}")
    txt.append(f"Imagens OOF por filtro: {len(y)} (positivas {int(y.sum())})")
    txt.append(f"Métricas do CSV conferidas contra as predições: OK (maior diferença {dif_max:.2e})")
    txt.append("\n== Média ± dp (%) por filtro ==")
    cols = []
    for m in A.METRICAS:
        res[f"{m}"] = res[f"{m}_media"].map(lambda v: f"{v:5.1f}") + " ± " + res[f"{m}_dp"].map(lambda v: f"{v:4.1f}")
        cols.append(m)
    txt.append(res[cols + ["folds_degenerados", "tempo_s_media", "epocas_media"]].to_string())
    txt.append("\n== Δ vs controle (p.p.), ordenado por ΔAUC ==")
    txt.append(dl.sort_values("auc", ascending=False).round(1).to_string())
    txt.append("\n== AUC mediana dos folds (%) — robusta a folds degenerados ==")
    txt.append(res.auc_mediana.sort_values(ascending=False).round(1).to_string())
    txt.append("\n== Filtro vs controle nas predições OOF agregadas (DeLong p/ AUC, McNemar exato p/ acurácia; Holm) ==")
    txt.append(comp[["auc_oof", "dif_auc_oof", "p_delong", "p_delong_holm", "acc_oof", "dif_acc_oof",
                     "mcnemar_b", "mcnemar_c", "p_mcnemar", "p_mcnemar_holm"]].round(4).to_string())
    txt.append(f"Controle OOF: AUC {comp.auc_oof_controle.iloc[0]:.2f} | acc {comp.acc_oof_controle.iloc[0]:.2f}")
    txt.append(f"\n== Sensibilidade: mesmos testes por VÉRTEBRA (score médio das 6 fatias; n = {len(y_v)}) ==")
    txt.append(comp[["auc_oof_vert", "dif_auc_oof_vert", "p_delong_vert", "p_delong_holm_vert", "acc_oof_vert",
                     "p_mcnemar_vert", "p_mcnemar_holm_vert"]].round(4).to_string())
    txt.append(f"Controle por vértebra: AUC {comp.auc_oof_controle_vert.iloc[0]:.2f}")
    txt.append("\n== Friedman (15 filtros × 5 folds) ==")
    for fr in frs:
        txt.append(f"{fr['metrica']:>5}: chi2({fr['gl']}) = {fr['chi2']:.2f}, p = {fr['p']:.4f}")
    txt.append(f"Diferença crítica de Nemenyi (k=15, n=5, α=0,05): {cd:.2f} postos")
    txt.append("Postos médios de AUC (1 = melhor):")
    txt.append(frs[0]["postos_medios"].sort_values().round(2).to_string())
    pares = [(a, b, nemenyi["auc"].loc[a, b]) for i, a in enumerate(ordem) for b in ordem[i + 1:]
             if nemenyi["auc"].loc[a, b] < 0.05]
    txt.append(f"Pares com Nemenyi p < 0,05 (AUC): {pares if pares else 'nenhum'}")
    txt.append(f"\n== Folds degenerados (min(sens, esp) < {A.LIMIAR_DEGENERADO}) : {int(df.degenerado.sum())} de 75 ==")
    txt.append(df[df.degenerado][["filtro", "fold", "sens", "esp", "auc", "epocas", "melhor_epoca"]]
               .round(3).to_string(index=False))
    saida = "\n".join(txt)
    (R / "analise_resumo.txt").write_text(saida + "\n", encoding="utf-8")
    print(saida)
    print(f"\nTabelas em {dir_tab.relative_to(RAIZ)}, figuras em {dir_fig.relative_to(RAIZ)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
