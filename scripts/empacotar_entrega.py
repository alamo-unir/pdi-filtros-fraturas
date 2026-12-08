"""Monta a pasta de entrega ao professor e o zip correspondente.

Copia para entrega/projeto_final_filtros_pdi/ tudo o que é necessário para replicar o experimento
(código, testes, configuração, ambiente Docker, notebook do Colab, documentação, base de imagens de
origem, resultados dos 75 treinos, artigo e slides) e cria entrega/projeto_final_filtros_pdi.zip.

Ficam de fora o que é regenerável ou não é do autor: data/ (gerada por preparar_dados.py e
gerar_bases.py), dist/ (gerada por empacotar_colab.py), arquivos auxiliares do LaTeX, caches e os
PDFs de artigos de terceiros.

Uso:
    docker compose run --rm exp python scripts/empacotar_entrega.py
"""

from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
NOME = "projeto_final_filtros_pdi"
DESTINO = RAIZ / "entrega" / NOME
ZIP = RAIZ / "entrega" / f"{NOME}.zip"

PASTAS = ["configs", "src", "scripts", "tests", "notebooks", "docs", "referencia", "docker", "results"]
ARQUIVOS = [
    "README.md", "docker-compose.yml", "latexmkrc", "pytest.ini", "requirements-colab.txt",
    "fraturas-pibic-main.zip",
    "paper_sbc/artigo.tex", "paper_sbc/refs_sbc.bib", "paper_sbc/artigo.pdf",
    "paper_sbc/sbc-template.sty", "paper_sbc/sbc.bst",
    "slides/slides.tex", "slides/refs.bib", "slides/slides.pdf",
    "slides/slides_completo.tex", "slides/slides_completo.pdf",
]
IGNORAR = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", "*.tmp")

# conferências mínimas antes de empacotar
OBRIGATORIOS = ["paper_sbc/artigo.pdf", "slides/slides.pdf", "results/metricas.csv", "results/ambiente.json",
                "results/tabelas/numeros.tex", "fraturas-pibic-main.zip"]


def main() -> int:
    faltando = [p for p in OBRIGATORIOS if not (RAIZ / p).exists()]
    if faltando:
        sys.exit(f"ERRO: faltam arquivos: {faltando}")
    n_linhas = sum(1 for _ in open(RAIZ / "results" / "metricas.csv", encoding="utf-8")) - 1
    if n_linhas != 75:
        sys.exit(f"ERRO: results/metricas.csv tem {n_linhas} treinos (esperado: 75)")

    if DESTINO.exists():
        shutil.rmtree(DESTINO)  # pasta gerada por este próprio script
    DESTINO.mkdir(parents=True)
    for pasta in PASTAS:
        shutil.copytree(RAIZ / pasta, DESTINO / pasta, ignore=IGNORAR)
    for arq in ARQUIVOS:
        (DESTINO / arq).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(RAIZ / arq, DESTINO / arq)

    if ZIP.exists():
        ZIP.unlink()
    arquivos = sorted(p for p in DESTINO.rglob("*") if p.is_file())
    with zipfile.ZipFile(ZIP, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in arquivos:
            z.write(p, Path(NOME) / p.relative_to(DESTINO))
    with zipfile.ZipFile(ZIP) as z:
        ruim = z.testzip()
    if ruim:
        sys.exit(f"ERRO: arquivo corrompido no zip: {ruim}")

    print(f"Pasta: {DESTINO.relative_to(RAIZ)} ({len(arquivos)} arquivos)")
    print(f"Zip:   {ZIP.relative_to(RAIZ)} ({ZIP.stat().st_size / 2**20:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
