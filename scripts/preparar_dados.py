"""Extrai a base de imagens do repositório fraturas-pibic para data/original/.

Entrada: fraturas-pibic-main.zip (baixado pelo autor), que contém source.zip,
que por sua vez contém a pasta colab/. O source.zip é lido em memória: nada além
dos arquivos esperados é gravado em disco.

Saída:
    data/original/fractured/*.png        (600 T01 + 600 T02)
    data/original/non-fractured/*.png    (600 T01 + 600 T02)
    data/original/vertebral_images.json
    data/original/vertebral_bodies.csv
    data/original/72.csv
    referencia/main.py                   (script CNN do PIBIC, só para consulta)

O colab/colab.zip (cópia das mesmas imagens) é ignorado.

Uso (dentro do container):
    docker compose run --rm exp python scripts/preparar_dados.py
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]

# Apenas estes nomes são extraídos (lista branca; protege contra caminhos inesperados).
RE_PNG = re.compile(r"^colab/(fractured|non-fractured)/T0[12]-E\d{2}-L\d{2}-S\d{2}\.png$")
ARQUIVOS_DADOS = {
    "colab/vertebral_images.json": "vertebral_images.json",
    "colab/vertebral_bodies.csv": "vertebral_bodies.csv",
    "colab/72.csv": "72.csv",
}
ARQUIVO_REFERENCIA = "colab/main.py"

N_PNG_ESPERADO = 2400  # 2 classes x 2 ponderações x 600


def sha256(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def gravar(destino_base: Path, relativo: str, conteudo: bytes) -> None:
    alvo = (destino_base / relativo).resolve()
    if destino_base.resolve() not in alvo.parents:
        raise RuntimeError(f"Caminho fora do destino: {relativo}")
    alvo.parent.mkdir(parents=True, exist_ok=True)
    alvo.write_bytes(conteudo)


def abrir_source_zip(zip_repo: Path) -> zipfile.ZipFile:
    externo = zipfile.ZipFile(zip_repo)
    candidatos = [n for n in externo.namelist() if n.endswith("source.zip")]
    if len(candidatos) != 1:
        raise RuntimeError(f"Esperava exatamente um source.zip em {zip_repo}, achei: {candidatos}")
    dados = externo.read(candidatos[0])
    externo.close()
    return zipfile.ZipFile(io.BytesIO(dados))


def extrair(zip_repo: Path, destino: Path, referencia: Path) -> None:
    with abrir_source_zip(zip_repo) as interno:
        n_png = 0
        for nome in interno.namelist():
            if RE_PNG.match(nome):
                gravar(destino, nome.removeprefix("colab/"), interno.read(nome))
                n_png += 1
            elif nome in ARQUIVOS_DADOS:
                gravar(destino, ARQUIVOS_DADOS[nome], interno.read(nome))
            elif nome == ARQUIVO_REFERENCIA:
                gravar(referencia, "main.py", interno.read(nome))
        print(f"Extraídos {n_png} PNGs + {len(ARQUIVOS_DADOS)} arquivos de dados + main.py")


def ja_extraido(destino: Path) -> bool:
    pngs = list(destino.glob("*/*.png"))
    return len(pngs) == N_PNG_ESPERADO and all((destino / d).exists() for d in ARQUIVOS_DADOS.values())


def verificar(destino: Path) -> list[str]:
    """Confere contagens, consistência JSON/CSV/pastas e resume as imagens T2."""
    erros: list[str] = []

    # 1. Contagem por classe e ponderação
    contagem = Counter()
    for p in destino.glob("*/*.png"):
        contagem[(p.parent.name, p.name[:3])] += 1
    print("\nContagem de PNGs (pasta, ponderação):")
    for chave in sorted(contagem):
        print(f"  {chave[0]:<14} {chave[1]}: {contagem[chave]}")
        if contagem[chave] != 600:
            erros.append(f"{chave}: {contagem[chave]} imagens (esperado 600)")

    # 2. JSON: 200 corpos, 100/100, 6 fatias T2 existentes na pasta da classe
    with open(destino / "vertebral_images.json", encoding="utf-8") as f:
        corpos = json.load(f)
    classes = Counter(v["Class"] for v in corpos.values())
    print(f"\nJSON: {len(corpos)} corpos vertebrais, classes = {dict(classes)}")
    if len(corpos) != 200 or classes != Counter({1: 100, 0: 100}):
        erros.append("JSON não tem 200 corpos com 100/100")
    pasta_da_classe = {1: "fractured", 0: "non-fractured"}
    t2_json = set()
    for corpo, info in corpos.items():
        fatias = info["T2"]
        if len(fatias) != 6:
            erros.append(f"{corpo}: {len(fatias)} fatias T2 (esperado 6)")
        for rel in fatias:
            caminho = (destino / rel).resolve()
            t2_json.add(caminho)
            if not caminho.exists():
                erros.append(f"{corpo}: arquivo ausente {rel}")
            elif caminho.parent.name != pasta_da_classe[info["Class"]]:
                erros.append(f"{corpo}: {rel} está na pasta errada para Class={info['Class']}")
            elif not caminho.name.startswith("T02-" + corpo):
                erros.append(f"{corpo}: nome inesperado {rel}")
    t2_pasta = {p.resolve() for p in destino.glob("*/T02-*.png")}
    if t2_json != t2_pasta:
        erros.append(f"T2 do JSON ({len(t2_json)}) difere das T2 nas pastas ({len(t2_pasta)})")

    # 3. CSV de corpos vertebrais confere com o JSON
    linhas = (destino / "vertebral_bodies.csv").read_text(encoding="utf-8").split()[1:]
    csv = {l.split(",")[0]: int(l.split(",")[1]) for l in linhas}
    if csv != {k: v["Class"] for k, v in corpos.items()}:
        erros.append("vertebral_bodies.csv não confere com o JSON")
    else:
        print("vertebral_bodies.csv confere com o JSON")

    # 4. Resumo das imagens T2 (modo, tamanho, fundo, faixa de intensidades)
    modos, larguras, alturas, frac_zero, min_nz, maxs = Counter(), [], [], [], [], []
    for p in sorted(t2_pasta):
        img = Image.open(p)
        modos[img.mode] += 1
        a = np.asarray(img)
        alturas.append(a.shape[0])
        larguras.append(a.shape[1])
        frac_zero.append(float((a == 0).mean()))
        nz = a[a > 0]
        min_nz.append(int(nz.min()) if nz.size else 0)
        maxs.append(int(a.max()))
    print(f"\nImagens T2: {len(t2_pasta)} | modos = {dict(modos)}")
    print(f"  largura x altura: de {min(larguras)}x{min(alturas)} a {max(larguras)}x{max(alturas)}"
          f" (média {np.mean(larguras):.1f}x{np.mean(alturas):.1f})")
    print(f"  fração de pixels de fundo (=0): média {np.mean(frac_zero):.1%}")
    print(f"  menor valor != 0: mediana {np.median(min_nz):.0f} (máx. {max(min_nz)})")
    print(f"  maior valor: mediana {np.median(maxs):.0f} (mín. {min(maxs)});"
          f" {np.mean(np.array(maxs) == 255):.0%} chegam a 255")
    n_maior_80 = sum(1 for w, h in zip(larguras, alturas) if w > 80 or h > 80)
    print(f"  imagens com algum lado > 80 px (serão recortadas no crop/pad 80x80): {n_maior_80}")

    return erros


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, default=RAIZ / "fraturas-pibic-main.zip")
    ap.add_argument("--destino", type=Path, default=RAIZ / "data" / "original")
    ap.add_argument("--referencia", type=Path, default=RAIZ / "referencia")
    ap.add_argument("--forcar", action="store_true", help="extrai de novo mesmo se já existir")
    args = ap.parse_args()

    if not args.zip.exists():
        print(f"ERRO: não encontrei {args.zip}", file=sys.stderr)
        return 1
    print(f"Zip do repositório: {args.zip.name} | SHA-256 {sha256(args.zip)}")

    if ja_extraido(args.destino) and not args.forcar:
        print(f"{args.destino} já está completo; pulando a extração (use --forcar para refazer).")
    else:
        extrair(args.zip, args.destino, args.referencia)

    erros = verificar(args.destino)
    if erros:
        print("\nPROBLEMAS ENCONTRADOS:")
        for e in erros:
            print("  -", e)
        return 1
    print("\nOK: base original extraída e consistente.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
