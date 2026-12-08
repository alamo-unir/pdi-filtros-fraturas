"""Demonstração da biblioteca de filtros: efeito de um parâmetro numa ROI T2.

Aplica um filtro de src/filtros.py a uma ROI da base, variando um parâmetro, e gera
uma figura com a ROI original, as versões filtradas e o histograma de cada uma
(histograma só dos pixels da ROI). No terminal, imprime a diferença absoluta média
(em níveis de cinza) entre cada versão e a original.

Não treina nada: serve para a demonstração prática na apresentação e como exemplo de
uso da biblioteca no README.

Uso (na raiz do projeto):
    docker compose run --rm exp python scripts/demo_parametros.py
    docker compose run --rm exp python scripts/demo_parametros.py --filtro gamma --param gama --valores 0.5 1.0 1.5 2.5
    docker compose run --rm exp python scripts/demo_parametros.py --filtro highboost --param k --valores 0.5 1 2 4 --roi E01-L01

Filtros e parâmetros disponíveis: ver configs/filtros.yaml e as assinaturas em src/filtros.py
(ex.: gaussiano: tamanho, sigma; media/mediana: tamanho; gamma: gama; contraste_adapt: n;
highboost: k; sobel/roberts/kirsch: peso).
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

from src.filtros import FILTROS, aplicar  # noqa: E402

TINTA = "#2b2f36"        # texto principal (mesmo da grade visual)
TINTA_SEC = "#6b7280"    # texto secundário
COR_HIST = "#4b5563"     # histograma: série única, cor neutra
FATIA = 2                # 3ª das 6 fatias T2 do corpo vertebral (a mesma da grade visual)


def _numero(txt: str):
    v = float(txt)
    return int(v) if v.is_integer() and "." not in txt else v


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--filtro", default="gaussiano", choices=sorted(FILTROS))
    ap.add_argument("--param", default="sigma", help="nome do parâmetro a variar")
    ap.add_argument("--valores", nargs="+", default=["0.5", "1.0", "2.0", "3.0"])
    ap.add_argument("--fixos", nargs="*", default=[], metavar="NOME=VALOR",
                    help="outros parâmetros fixos (ex.: tamanho=7)")
    ap.add_argument("--roi", default="E44-L03", help="corpo vertebral (chave do vertebral_images.json)")
    ap.add_argument("--original", type=Path, default=RAIZ / "data" / "original")
    ap.add_argument("--saida", type=Path, default=None,
                    help="arquivo de saída (padrão: results/figs/demo_<filtro>_<param>.png e .pdf)")
    args = ap.parse_args()

    fixos = {}
    for item in args.fixos:
        nome, _, valor = item.partition("=")
        fixos[nome] = _numero(valor)
    valores = [_numero(v) for v in args.valores]

    with open(args.original / "vertebral_images.json", encoding="utf-8") as f:
        corpos = json.load(f)
    rel = Path(corpos[args.roi]["T2"][FATIA]).as_posix()
    original = np.asarray(Image.open(args.original / rel).convert("L"))
    mascara = original > 0

    versoes = [("Original", original)]
    print(f"ROI {Path(rel).stem}  ({original.shape[1]}×{original.shape[0]} pixels)")
    print(f"Filtro: {args.filtro}  |  parâmetro variado: {args.param}  |  fixos: {fixos or '-'}")
    for v in valores:
        params = {**fixos, args.param: v}
        # no gaussiano, o núcleo acompanha σ (~2σ de cada lado; σ = 1 dá o 5×5 do experimento) se o tamanho não foi fixado
        if args.filtro == "gaussiano" and "tamanho" not in fixos:
            params["tamanho"] = max(5, 2 * int(np.ceil(2 * float(v))) + 1)
        g = aplicar(args.filtro, original, **params)
        dabs = np.abs(g[mascara].astype(float) - original[mascara]).mean()
        print(f"  {args.param} = {v:<6}  |Δ| médio na ROI = {dabs:6.2f} níveis de cinza")
        simbolo = {"sigma": "σ", "gama": "γ"}.get(args.param, args.param)
        rotulo = f"{simbolo} = {str(v).replace('.', ',')}"
        if args.filtro == "gaussiano" and "tamanho" not in fixos:
            rotulo += f"\n(núcleo {params['tamanho']}×{params['tamanho']})"
        versoes.append((rotulo, g))

    plt.rcParams.update({"font.size": 8, "text.color": TINTA, "axes.edgecolor": "#c4c8cf",
                         "xtick.color": TINTA_SEC, "ytick.color": TINTA_SEC})
    n = len(versoes)
    fig, eixos = plt.subplots(2, n, figsize=(1.55 * n, 2.6),
                              gridspec_kw={"height_ratios": [1.3, 0.75], "hspace": 0.08, "wspace": 0.12})
    bins = np.arange(0, 257, 8)
    alturas = [np.histogram(img[mascara], bins=bins)[0].max() for _, img in versoes]
    for j, (rotulo, img) in enumerate(versoes):
        ax = eixos[0, j]
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(rotulo, fontsize=7.5, color=TINTA, pad=3, linespacing=1.0)
        ax.set_axis_off()
        axh = eixos[1, j]
        axh.hist(img[mascara], bins=bins, color=COR_HIST, edgecolor="white", linewidth=0.4)
        axh.set_xlim(0, 255)
        axh.set_ylim(0, max(alturas) * 1.05)
        axh.set_xticks([0, 128, 255])
        axh.tick_params(labelsize=6, length=2)
        axh.set_yticks([])
        for lado in ("top", "right", "left"):
            axh.spines[lado].set_visible(False)
    eixos[1, 0].set_ylabel("pixels da ROI", fontsize=6.5, color=TINTA_SEC)

    destino = args.saida or RAIZ / "results" / "figs" / f"demo_{args.filtro}_{args.param}.png"
    destino.parent.mkdir(parents=True, exist_ok=True)
    for ext, kw in ((".pdf", {}), (".png", {"dpi": 200})):
        fig.savefig(destino.with_suffix(ext), bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    print(f"Figura salva em {destino.with_suffix('.png').relative_to(RAIZ) if destino.is_relative_to(RAIZ) else destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
