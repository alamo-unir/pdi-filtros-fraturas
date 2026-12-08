"""Grade visual dos 15 experimentos (passo 3 do roteiro).

Linhas: os 15 experimentos (ordem do configs/filtros.yaml).
Colunas: 2 ROIs fraturadas + 2 não fraturadas, cada uma com o histograma ao lado
(histograma só dos pixels da ROI, isto é, onde a original é ≠ 0).

As imagens são lidas do cache data/filtered/<id>/ (exatamente o que vai para o
treino), em tamanho original, sem interpolação.

Uso:
    docker compose run --rm exp python scripts/grade_visual.py
    docker compose run --rm exp python scripts/grade_visual.py --rois E01-L01 E06-L04 ...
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
from PIL import Image  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from src.filtros import carregar_config  # noqa: E402

TINTA = "#2b2f36"        # texto principal
TINTA_SEC = "#6b7280"    # texto secundário
COR_HIST = "#4b5563"     # histograma (série única, cor neutra)
FATIA = 2                # 3ª das 6 fatias T2 do corpo vertebral (região central)


def escolher_rois(corpos: dict, seed: int = 7) -> list[str]:
    rng = np.random.default_rng(seed)
    escolha = []
    for classe in (1, 0):
        ids = sorted(k for k, v in corpos.items() if v["Class"] == classe)
        escolha += sorted(rng.choice(ids, size=2, replace=False).tolist())
    return escolha


def grade_compacta(experimentos, rel, rotulo, filtradas: Path, destino: Path) -> None:
    """Versão reduzida para o artigo: 1 ROI × 15 experimentos, em 3 linhas × 5 colunas."""
    import textwrap
    n_col = 5
    n_lin = int(np.ceil(len(experimentos) / n_col))
    fig, eixos = plt.subplots(n_lin, n_col, figsize=(6.3, 1.5 * n_lin),
                              gridspec_kw={"wspace": 0.04, "hspace": 0.42})
    for ax, exp in zip(eixos.flat, experimentos):
        img = np.asarray(Image.open(filtradas / exp["id"] / rel))
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(textwrap.fill(exp["nome"], 15), fontsize=7.5, color=TINTA, pad=3,
                     linespacing=1.0)
        ax.set_axis_off()
    for ax in list(eixos.flat)[len(experimentos):]:
        ax.set_axis_off()
    destino.parent.mkdir(parents=True, exist_ok=True)
    for ext, kw in ((".pdf", {}), (".png", {"dpi": 200})):
        fig.savefig(destino.with_suffix(ext), bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    print(f"Grade compacta ({rotulo}) salva em {destino.with_suffix('.pdf')}")


def exemplos_base(corpos: dict, rois: list[str], original: Path, destino: Path) -> None:
    """Para os slides: as 6 fatias T2 de um corpo de cada classe, imagens originais."""
    escolha = [next(c for c in rois if corpos[c]["Class"] == k) for k in (1, 0)]
    fig, eixos = plt.subplots(2, 6, figsize=(6.3, 2.5), gridspec_kw={"wspace": 0.05, "hspace": 0.25})
    for lin, corpo in enumerate(escolha):
        rotulo = "Paciente com fratura" if corpos[corpo]["Class"] == 1 else "Paciente sem fratura"
        for col, rel in enumerate(corpos[corpo]["T2"]):
            ax = eixos[lin, col]
            ax.imshow(np.asarray(Image.open(original / Path(rel).as_posix())), cmap="gray", vmin=0, vmax=255,
                      interpolation="nearest")
            ax.set_axis_off()
            if col == 0:
                ax.set_title(f"{rotulo} ({corpo})", loc="left", fontsize=8, color=TINTA)
    for ext, kw in ((".pdf", {}), (".png", {"dpi": 200})):
        fig.savefig(destino.with_suffix(ext), bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    print(f"Exemplos da base salvos em {destino.with_suffix('.pdf')}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--original", type=Path, default=RAIZ / "data" / "original")
    ap.add_argument("--filtradas", type=Path, default=RAIZ / "data" / "filtered")
    ap.add_argument("--saida", type=Path, default=RAIZ / "results" / "figs" / "grade_filtros.png")
    ap.add_argument("--rois", nargs=4, metavar="CORPO", help="4 corpos vertebrais (2 fraturados + 2 não)")
    args = ap.parse_args()

    cfg = carregar_config()
    experimentos = cfg["experimentos"]
    with open(args.original / "vertebral_images.json", encoding="utf-8") as f:
        corpos = json.load(f)

    rois = args.rois or escolher_rois(corpos)
    fatias = [Path(corpos[c]["T2"][FATIA]).as_posix() for c in rois]
    rotulos = [("Fraturada" if corpos[c]["Class"] == 1 else "Não fraturada") + f"\n{Path(p).stem}"
               for c, p in zip(rois, fatias)]
    originais = [np.asarray(Image.open(args.original / p)) for p in fatias]
    mascaras = [o > 0 for o in originais]

    plt.rcParams.update({"font.size": 8, "text.color": TINTA})
    n_lin, n_col = len(experimentos), 2 * len(rois)
    larguras = [1.0, 1.15] * len(rois)
    fig, eixos = plt.subplots(
        n_lin, n_col, figsize=(13.5, 1.25 * n_lin + 0.9),
        gridspec_kw={"width_ratios": larguras, "wspace": 0.12, "hspace": 0.18},
    )
    bins = np.arange(0, 257, 8)

    for i, exp in enumerate(experimentos):
        hist_max = 0
        eixos_hist = []
        for j, (rel, masc) in enumerate(zip(fatias, mascaras)):
            img = np.asarray(Image.open(args.filtradas / exp["id"] / rel))
            ax_img, ax_hist = eixos[i, 2 * j], eixos[i, 2 * j + 1]

            ax_img.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax_img.set_xticks([]), ax_img.set_yticks([])
            for s in ax_img.spines.values():
                s.set_visible(False)

            cont, _, _ = ax_hist.hist(img[masc], bins=bins, color=COR_HIST, edgecolor="white", linewidth=0.4)
            hist_max = max(hist_max, cont.max())
            eixos_hist.append(ax_hist)
            ax_hist.set_xlim(0, 255)
            ax_hist.set_yticks([])
            ax_hist.set_xticks([0, 128, 255])
            ax_hist.tick_params(axis="x", length=2, labelsize=6, colors=TINTA_SEC,
                                labelbottom=(i == n_lin - 1))
            for lado in ("top", "right", "left"):
                ax_hist.spines[lado].set_visible(False)
            ax_hist.spines["bottom"].set_color("#c4c8ce")

            if i == 0:
                ax_img.set_title(rotulos[j], fontsize=8, color=TINTA, loc="left")
        for ax in eixos_hist:
            ax.set_ylim(0, hist_max * 1.05)

        eixos[i, 0].set_ylabel(exp["nome"], rotation=0, ha="right", va="center", fontsize=9, color=TINTA,
                               labelpad=8)

    fig.subplots_adjust(top=0.955, bottom=0.03, left=0.14, right=0.99)
    fig.suptitle("Efeito de cada filtro em 4 ROIs T2 (imagem no tamanho original + histograma dos pixels da ROI)",
                 x=0.5, y=0.985, fontsize=10, color=TINTA)
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.saida, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"ROIs: {', '.join(rois)} (fatia índice {FATIA})")
    print(f"Grade salva em {args.saida}")
    grade_compacta(experimentos, fatias[0], rotulos[0].replace("\n", " "), args.filtradas,
                   args.saida.parent / "grade_compacta")
    exemplos_base(corpos, rois, args.original, args.saida.parent / "exemplos_base")
    return 0


if __name__ == "__main__":
    sys.exit(main())
