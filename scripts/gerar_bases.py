"""Gera as 15 bases T2 filtradas (cache) + manifesto SHA-256 + estatísticas dos filtros.

Para cada experimento de configs/filtros.yaml e cada imagem T2 listada no
vertebral_images.json:
    data/original/<pasta>/<nome>.png  →  data/filtered/<id>/<pasta>/<nome>.png
(mesma estrutura de pastas e mesmos nomes da base original).

Saídas extras:
    data/filtered/manifest.csv          filtro, arquivo, sha256
    results/estatisticas_filtros.csv    quanto cada filtro altera as ROIs (média nas 1200)

Uso:
    docker compose run --rm exp python scripts/gerar_bases.py [--forcar]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from src.filtros import aplicar_float, carregar_config  # noqa: E402


def lista_t2(original: Path) -> list[str]:
    """Caminhos relativos (ex.: 'fractured/T02-E01-L01-S07.png') das 1200 fatias T2, na ordem do JSON."""
    with open(original / "vertebral_images.json", encoding="utf-8") as f:
        corpos = json.load(f)
    return [Path(p).as_posix() for info in corpos.values() for p in info["T2"]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--original", type=Path, default=RAIZ / "data" / "original")
    ap.add_argument("--saida", type=Path, default=RAIZ / "data" / "filtered")
    ap.add_argument("--estatisticas", type=Path, default=RAIZ / "results" / "estatisticas_filtros.csv")
    ap.add_argument("--forcar", action="store_true", help="regrava as bases mesmo se já existirem")
    args = ap.parse_args()

    cfg = carregar_config()
    relativos = lista_t2(args.original)
    assert len(relativos) == 1200, len(relativos)

    originais = {r: np.asarray(Image.open(args.original / r)) for r in relativos}
    for r, img in originais.items():
        if img.dtype != np.uint8 or img.ndim != 2:
            raise ValueError(f"{r}: esperava cinza uint8, achei {img.dtype} {img.shape}")

    manifesto = []
    linhas_est = []
    for exp in cfg["experimentos"]:
        fid, params = exp["id"], exp["params"]
        destino = args.saida / fid
        existentes = len(list(destino.glob("*/*.png"))) if destino.exists() else 0
        gravar = args.forcar or existentes != len(relativos)

        delta_abs, delta_max, satur_hi, satur_lo, clip_hi, clip_lo, inalterados, n_roi = [], 0.0, 0, 0, 0, 0, 0, 0
        for r in relativos:
            f = originais[r]
            mascara = f > 0
            g_float = aplicar_float(fid, f, **params)
            g = np.clip(np.rint(g_float), 0, 255).astype(np.uint8)

            caminho = destino / r
            if gravar:
                caminho.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(g, mode="L").save(caminho, optimize=False)
            dados = caminho.read_bytes()
            manifesto.append((fid, r, hashlib.sha256(dados).hexdigest()))

            # Confere que o PNG salvo é exatamente o que o filtro produz
            if gravar is False and not np.array_equal(np.asarray(Image.open(caminho)), g):
                raise RuntimeError(f"{caminho} difere do filtro atual: rode com --forcar")

            d = np.abs(g[mascara].astype(np.int16) - f[mascara].astype(np.int16))
            delta_abs.append(d.mean())
            delta_max = max(delta_max, float(d.max()))
            roi_g, roi_float = g[mascara], g_float[mascara]
            n_roi += roi_g.size
            satur_hi += int((roi_g == 255).sum())
            satur_lo += int((roi_g == 0).sum())
            clip_hi += int((roi_float > 255.5).sum())
            clip_lo += int((roi_float < -0.5).sum())
            inalterados += int((d == 0).sum())

        n_orig_255 = sum(int((originais[r][originais[r] > 0] == 255).sum()) for r in relativos)
        linhas_est.append({
            "filtro": fid,
            "delta_abs_medio": round(float(np.mean(delta_abs)), 3),
            "delta_abs_max": int(delta_max),
            "pct_pixels_inalterados": round(100 * inalterados / n_roi, 2),
            "pct_roi_em_255": round(100 * satur_hi / n_roi, 3),
            "pct_roi_em_0": round(100 * satur_lo / n_roi, 3),
            "pct_cortado_acima_255": round(100 * clip_hi / n_roi, 3),
            "pct_cortado_abaixo_0": round(100 * clip_lo / n_roi, 3),
            "pct_roi_em_255_original": round(100 * n_orig_255 / n_roi, 3),
        })
        acao = "gerada" if gravar else "já existia (conferida)"
        print(f"{fid:<16} {acao:<24} |Δ| médio = {linhas_est[-1]['delta_abs_medio']:6.2f}"
              f"  cortado >255: {linhas_est[-1]['pct_cortado_acima_255']:6.2f}%"
              f"  <0: {linhas_est[-1]['pct_cortado_abaixo_0']:6.2f}%")

    args.saida.mkdir(parents=True, exist_ok=True)
    with open(args.saida / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["filtro", "arquivo", "sha256"])
        w.writerows(manifesto)

    args.estatisticas.parent.mkdir(parents=True, exist_ok=True)
    with open(args.estatisticas, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas_est[0]))
        w.writeheader()
        w.writerows(linhas_est)

    print(f"\nManifesto: {len(manifesto)} arquivos → {args.saida / 'manifest.csv'}")
    print(f"Estatísticas → {args.estatisticas}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
