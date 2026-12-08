"""Gera dist/pacote_colab.zip (seção 7 do plano) e copia o notebook para dist/.

Passos:
1. scripts/gerar_bases.py: gera as bases que faltarem e confere que as existentes são
   exatamente o que os filtros atuais produzem (falha se não forem); reescreve o manifesto;
2. pytest;
3. monta o zip com o código de treino, as 15 bases T2 filtradas, o manifesto e o JSON.

Uso:
    docker compose run --rm exp python scripts/empacotar_colab.py            # v1 → pacote_colab.zip
    docker compose run --rm exp python scripts/empacotar_colab.py --versao v2  # → pacote_colab_v2.zip
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DIST = RAIZ / "dist"

CODIGO = sorted((RAIZ / "src").glob("*.py")) + [
    RAIZ / "scripts" / "run_all.py",
    RAIZ / "configs" / "filtros.yaml",
]
N_FILTROS, N_IMAGENS = 15, 1200


def rodar(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=RAIZ)
    if r.returncode != 0:
        sys.exit(f"ERRO: comando falhou ({r.returncode}); pacote NÃO gerado.")


def hash_codigo() -> str:
    h = hashlib.sha256()
    for p in CODIGO:
        h.update(p.relative_to(RAIZ).as_posix().encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--versao", default="v1")
    args = ap.parse_args()

    rodar([sys.executable, "scripts/gerar_bases.py"])
    rodar([sys.executable, "-m", "pytest"])

    filtradas = RAIZ / "data" / "filtered"
    pngs = sorted(filtradas.glob("*/*/*.png"))
    if len(pngs) != N_FILTROS * N_IMAGENS:
        sys.exit(f"ERRO: esperava {N_FILTROS * N_IMAGENS} PNGs em data/filtered, achei {len(pngs)}")

    versao = f"{args.versao}-{hash_codigo()}"
    nome_zip = "pacote_colab.zip" if args.versao == "v1" else f"pacote_colab_{args.versao}.zip"
    DIST.mkdir(exist_ok=True)
    destino = DIST / nome_zip

    leia_me = "\n".join([
        "Pacote para o Colab — Filtros de PDI × MobileNet (T2)",
        f"Gerado em: {datetime.now().isoformat(timespec='seconds')}",
        f"Versão do código: {versao}",
        f"Imagens: {len(pngs)} PNGs ({N_FILTROS} bases × {N_IMAGENS} fatias T2), conferidas pelo manifest.csv",
        "Código: src/, scripts/run_all.py, configs/filtros.yaml",
        "Treino: notebooks/colab_runner.ipynb (aberto à parte no Colab, GPU T4)",
        "Resultados de versões diferentes do código não se misturam (o run_all.py recusa).",
        "",
    ])

    raiz_zip = Path("pacote_colab")
    with zipfile.ZipFile(destino, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in CODIGO:
            z.write(p, raiz_zip / p.relative_to(RAIZ))
        z.write(RAIZ / "requirements-colab.txt", raiz_zip / "requirements-colab.txt")
        z.write(RAIZ / "data" / "original" / "vertebral_images.json", raiz_zip / "data" / "vertebral_images.json")
        z.write(filtradas / "manifest.csv", raiz_zip / "data" / "filtered" / "manifest.csv")
        for p in pngs:
            z.write(p, raiz_zip / p.relative_to(RAIZ))
        z.writestr(str(raiz_zip / "LEIA-ME.txt"), leia_me)
        z.writestr(str(raiz_zip / "VERSAO.txt"), versao + "\n")

    with zipfile.ZipFile(destino) as z:
        ruins = z.testzip()
        n = len(z.namelist())
    if ruins:
        sys.exit(f"ERRO: arquivo corrompido no zip: {ruins}")

    shutil.copy(RAIZ / "notebooks" / "colab_runner.ipynb", DIST / "colab_runner.ipynb")

    print("\n" + leia_me)
    print(f"Pacote: {destino.relative_to(RAIZ)} | {n} entradas | {destino.stat().st_size / 2**20:.1f} MB")
    print(f"Notebook: {(DIST / 'colab_runner.ipynb').relative_to(RAIZ)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
