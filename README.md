# Impacto de filtros de processamento de imagens na classificação de fraturas vertebrais em RM

Projeto final da disciplina de **Processamento de Imagens**, do Bacharelado em Ciência da Computação
da Fundação Universidade Federal de Rondônia (UNIR), em 2026.
Professor: Prof. Dr. Lucas Marques da Cunha.

## Integrantes

| Nome | Papel |
|---|---|
| Álamo Dantas Azevedo Nunes | Único integrante: implementação, experimentos, artigo e apresentação |

## Descrição

O projeto parte do artigo **Ramos et al. (2022)**, que organizou uma base de fatias de ressonância
magnética (RM) lombar de corpos vertebrais *sem* fratura de mulheres com e sem fratura por
fragilidade. O artigo comparou classificadores tradicionais sobre atributos de textura com redes
neurais convolucionais (CNN). As CNN venceram, mas receberam as imagens apenas normalizadas.

Este trabalho **estende a via das CNN** daquele artigo. Ele repete sem alterações o pipeline da
MobileNet usado no projeto de iniciação científica do autor (imagens ponderadas em T2, validação
cruzada de 5 partições por corpo vertebral) e insere, antes da rede, **um filtro clássico de
processamento de imagens por vez**. São 14 filtros e um controle sem filtro: 15 configurações × 5
partições, 75 treinos.

A solução é um **framework em Python** com estas partes:

- uma biblioteca com os 14 filtros, adaptados a regiões segmentadas, em [src/filtros.py](src/filtros.py);
- o pipeline de dados, modelo e treino;
- os scripts que geram as bases filtradas, treinam no Google Colab e analisam os resultados.

Os parâmetros de cada filtro ficam em [configs/filtros.yaml](configs/filtros.yaml) e podem ser
alterados.

**Resultado principal:** nenhum filtro melhorou a classificação de forma significativa. Os filtros
gaussiano e da mediana pioraram a AUC de forma significativa, inclusive na análise por corpo
vertebral, o que indica que a rede depende da textura fina que a suavização remove.

- Artigo (modelo SBC, 6 páginas): [paper_sbc/artigo.pdf](paper_sbc/artigo.pdf)
- Apresentação: [slides/slides.pdf](slides/slides.pdf) (versão mais técnica: [slides/slides_completo.pdf](slides/slides_completo.pdf))
- Repositório: https://github.com/alamo-unir/pdi-filtros-fraturas

## Técnicas de processamento de imagens implementadas

As definições seguem Gonzalez e Woods (*Processamento digital de imagens*, 3ª ed.). Os filtros foram
implementados à mão na disciplina e reescritos aqui de forma vetorizada, com OpenCV, NumPy e SciPy.
Cada filtro é uma função de [src/filtros.py](src/filtros.py) com parâmetros nomeados.

| Família | Filtro (`id`) | Configuração usada nos treinos | Parâmetros ajustáveis |
|---|---|---|---|
| — | Sem filtro (`controle`) | imagem original | — |
| Suavização | Média (`media`) | janela 3×3 | `tamanho` |
| | Gaussiano (`gaussiano`) | núcleo 5×5, σ = 1 | `tamanho`, `sigma` |
| | Mediana (`mediana`) | janela 3×3 | `tamanho` |
| Transformação de intensidade | Logarítmica (`log`) | s = c·log(1+r), c = 255/log(1+r_max) | — |
| | Potência (`gamma`) | s = c·r^γ, γ = 1,5, c = 255/r_max^γ | `gama` |
| | Alargamento de contraste (`alargamento`) | linear por partes: (3L/8→L/8), (5L/8→7L/8) | — |
| Histograma / contraste local | Equalização (`equalizacao`) | global, só pixels da ROI | — |
| | Expansão (`expansao`) | mín.–máx. para [0, 255], só pixels da ROI | — |
| | Contraste adaptativo (`contraste_adapt`) | g = μ + (c/σ)(f − μ), janela 7×7, c = desvio-padrão da ROI | `n` |
| Aguçamento | Laplaciano (`laplaciano`) | g = f + ∇²f, máscara [0,−1,0; −1,4,−1; 0,−1,0] | — |
| | High-boost (`highboost`) | g = f + k·(f − média 3×3), k = 2 | `k` |
| | Sobel (`sobel`) | g = f + 0,5·‖∇f‖/4 | `peso` |
| | Roberts (`roberts`) | g = f + 0,5·(\|G1\| + \|G2\|) | `peso` |
| | Kirsch (`kirsch`) | g = f + 0,5·max das 8 máscaras/15 | `peso` |

**Como os filtros são aplicados às ROIs** (ver também [docs/ajustes_filtros.md](docs/ajustes_filtros.md)):

1. O filtro é aplicado à ROI no tamanho original, em ponto flutuante e com borda refletida. O corte
   em [0, 255] só acontece no final, o que preserva as respostas negativas das derivadas.
2. Antes do filtro, cada pixel de fundo recebe o valor do pixel da vértebra mais próximo. Depois, o
   fundo volta a 0. Isso evita bordas artificiais no contorno da segmentação.
3. As operações de histograma usam apenas os pixels da vértebra, porque o fundo ocupa cerca de 45%
   da imagem.
4. Nos operadores de borda, a rede recebe a imagem aguçada (original + realce), e não o mapa de bordas.

## Dependências

- **Docker Desktop** (no Windows, com backend WSL2). Nada mais é instalado na máquina: Python,
  bibliotecas e LaTeX rodam em contêineres definidos em [docker-compose.yml](docker-compose.yml).
  - Imagem `exp` (Python 3.11, [docker/requirements.txt](docker/requirements.txt), versões fixadas):
    NumPy, OpenCV, Pillow, pandas, SciPy, scikit-learn, scikit-image, matplotlib, seaborn,
    scikit-posthocs, statsmodels, PyYAML e pytest. Não inclui TensorFlow, porque o treino roda só no Colab.
  - Imagem `latex`: `texlive/texlive` (artigo e slides).
- **Conta Google** com Google Drive, apenas para retreinar a rede no **Google Colab com GPU T4**.
  Os treinos originais usaram TensorFlow 2.21.0 e Keras 3.13.2 ([results/ambiente.json](results/ambiente.json))
  e levaram cerca de 50 minutos no total.
- **Base de imagens:** [fraturas-pibic-main.zip](fraturas-pibic-main.zip) (repositório do projeto de
  iniciação científica, com a base de Ramos et al.), extraída por `scripts/preparar_dados.py`.

## Instalação e execução

Todos os comandos são executados na raiz do projeto. Na primeira execução, o Docker constrói a
imagem `exp`, o que leva alguns minutos.

### Opção A: refazer as bases, a análise, o artigo e os slides (sem retreinar)

Os resultados dos 75 treinos já estão em `results/`, então esta opção não precisa de GPU.

```powershell
docker compose run --rm exp pytest
docker compose run --rm exp python scripts/preparar_dados.py
docker compose run --rm exp python scripts/gerar_bases.py
docker compose run --rm exp python scripts/grade_visual.py
docker compose run --rm exp python scripts/analisar.py
docker compose run --rm latex latexmk -pdf -cd paper_sbc/artigo.tex
docker compose run --rm latex latexmk -pdf -cd slides/slides.tex
docker compose run --rm latex latexmk -pdf -cd slides/slides_completo.tex
```

1. `pytest` roda os testes dos filtros, das partições, das métricas e da estatística.
2. `preparar_dados.py` extrai a base de `fraturas-pibic-main.zip` para `data/original/`.
3. `gerar_bases.py` gera as 15 bases T2 filtradas em `data/filtered/<filtro>/` e o manifesto SHA-256.
4. `grade_visual.py` gera as figuras dos filtros (`results/figs/grade_*.png|pdf`).
5. `analisar.py` confere `metricas.csv` contra as predições salvas e gera tabelas, figuras, testes
   estatísticos e as macros de números usadas no artigo e nos slides (`results/tabelas/numeros.tex`).
6. Os dois últimos comandos compilam o artigo (modelo SBC) e os slides.

### Opção B: refazer o experimento completo (com retreino)

1. Execute os passos 1 a 3 da opção A.
2. Monte o pacote para o Colab:
   ```powershell
   docker compose run --rm exp python scripts/empacotar_colab.py
   ```
   O comando gera `dist/pacote_colab.zip` (código + 15 bases filtradas + manifesto) e copia o
   notebook para `dist/colab_runner.ipynb`.
3. Envie `dist/pacote_colab.zip` para o Google Drive, na pasta `MyDrive/pdi-filtros/`.
4. Abra `dist/colab_runner.ipynb` no Google Colab e escolha *Ambiente de execução → Alterar o tipo
   de ambiente de execução → GPU T4*.
5. Execute as células 1 a 4 (GPU, Drive, pacote e dependências), depois a 6 (controle) e a 8 (os 14
   filtros), e por fim a 9, que zipa os resultados em `MyDrive/pdi-filtros/resultados_colab.zip`.
   O runner é retomável: se a sessão cair, basta executar as células de novo, e os pares
   (filtro, partição) já concluídos são pulados.
6. Baixe `resultados_colab.zip`, troque a pasta `results/` deste projeto pela que está dentro do zip
   e execute os passos 4 a 6 da opção A.

As sementes são fixas e as operações determinísticas do TensorFlow ficam ativadas. Com outra versão
do TensorFlow, os números podem variar um pouco.

## Exemplos de uso

### Variar um parâmetro de um filtro

O script [scripts/demo_parametros.py](scripts/demo_parametros.py) aplica um filtro a uma ROI da base,
variando um parâmetro. Ele imprime no terminal quanto cada versão difere da original e salva uma
figura com as imagens e os histogramas.

```powershell
docker compose run --rm exp python scripts/demo_parametros.py --filtro gaussiano --param sigma --valores 0.5 1 2 3
```

```text
ROI T02-E44-L03-S09  (73×60 pixels)
Filtro: gaussiano  |  parâmetro variado: sigma  |  fixos: -
  sigma = 0.5     |Δ| médio na ROI =   1.53 níveis de cinza
  sigma = 1.0     |Δ| médio na ROI =   4.96 níveis de cinza
  sigma = 2.0     |Δ| médio na ROI =  10.71 níveis de cinza
  sigma = 3.0     |Δ| médio na ROI =  14.48 níveis de cinza
Figura salva em results/figs/demo_gaussiano_sigma.png
```

![Filtro gaussiano com quatro valores de sigma](results/figs/demo_gaussiano_sigma.png)

Outros exemplos:

```powershell
docker compose run --rm exp python scripts/demo_parametros.py --filtro gamma --param gama --valores 0.5 1.0 1.5 2.5
```

```powershell
docker compose run --rm exp python scripts/demo_parametros.py --filtro highboost --param k --valores 0.5 1 2 4 --roi E01-L01
```

```powershell
docker compose run --rm exp python scripts/demo_parametros.py --filtro contraste_adapt --param n --valores 3 7 15
```

### Usar a biblioteca em código Python

```python
import numpy as np
from PIL import Image
from src.filtros import aplicar

roi = np.asarray(Image.open("data/original/fractured/T02-E44-L03-S09.png").convert("L"))
realcada = aplicar("highboost", roi, k=3.0)   # uint8, mesmo tamanho, fundo = 0
Image.fromarray(realcada).save("highboost_k3.png")
```

Para testar outra configuração no experimento completo, altere os `params` do filtro em
[configs/filtros.yaml](configs/filtros.yaml) e refaça as etapas da opção B.

## Resultados obtidos

Os 15 experimentos aplicados a uma mesma ROI:

![Grade dos 15 experimentos](results/figs/grade_compacta.png)

AUC e acurácia por filtro, com a média, o desvio-padrão e cada partição. A linha tracejada marca a
média do controle:

![AUC e acurácia por filtro](results/figs/auc_acuracia_por_filtro.png)

| Configuração | AUC (%) | Acurácia (%) |
|---|---|---|
| Sem filtro (controle) | 73,6 ± 9,2 | 68,2 ± 7,6 |
| Aguçamento Laplaciano (maior AUC média) | 77,3 ± 2,3 | 70,6 ± 3,8 |
| Gaussiano (maior queda) | 66,0 ± 7,0 | 59,8 ± 10,0 |

- A tabela completa, com as 6 métricas, está em [results/tabelas/resumo_por_filtro.csv](results/tabelas/resumo_por_filtro.csv).
- Os resultados de cada treino estão em [results/metricas.csv](results/metricas.csv), e as predições
  por partição, em `results/preds/`.
- Os testes estatísticos (Friedman + Nemenyi; DeLong e McNemar com correção de Holm, por fatia e
  por corpo vertebral) estão em [results/analise_resumo.txt](results/analise_resumo.txt).

## Estrutura do repositório

| Caminho | Conteúdo |
|---|---|
| `paper_sbc/` | Artigo final no modelo SBC (`artigo.tex`, `refs_sbc.bib`, `artigo.pdf` e os arquivos de estilo da SBC) |
| `slides/` | Apresentação em Beamer: `slides.pdf` (versão apresentada) e `slides_completo.pdf` (versão mais técnica) |
| `fraturas-pibic-main.zip` | Repositório do projeto de iniciação científica, com a base de imagens de Ramos et al. (2022) |
| `src/` | Código: filtros (`filtros.py`), dados e partições (`dados.py`), modelo (`modelo.py`), treino (`treino.py`), métricas (`metricas.py`), estatística (`analise.py`) |
| `scripts/` | Etapas do experimento e a demonstração (`demo_parametros.py`) |
| `configs/filtros.yaml` | Os 15 experimentos e seus parâmetros |
| `tests/` | Testes automatizados |
| `notebooks/colab_runner.ipynb` | Notebook que executa os treinos no Google Colab (GPU T4) |
| `docs/pipeline_pibic.md` | Especificação do pipeline do PIBIC, com as linhas do script original |
| `docs/ajustes_filtros.md` | Ajustes feitos nos filtros após a inspeção visual, antes de qualquer treino |
| `referencia/main.py` | Script CNN original do PIBIC (só para consulta) |
| `results/` | Resultados dos 75 treinos, tabelas e figuras |
| `docker/`, `docker-compose.yml` | Ambiente local (Python e LaTeX em contêineres) |

## Referências principais

- RAMOS, J. S. et al. Analysis of vertebrae without fracture on spine MRI to assess bone fragility:
  a comparison of traditional machine learning and deep learning. In: IEEE 35th International
  Symposium on Computer-Based Medical Systems (CBMS), 2022. p. 78–83.
  DOI: 10.1109/CBMS55023.2022.00021. **(artigo selecionado)**
- GONZALEZ, R. C.; WOODS, R. E. *Processamento digital de imagens*. 3. ed. São Paulo: Pearson
  Prentice Hall, 2010.
- HOWARD, A. G. et al. MobileNets: efficient convolutional neural networks for mobile vision
  applications. arXiv:1704.04861, 2017.
- NUNES, Á. D. A.; RAMOS, J. S. *Auxílio ao diagnóstico de fraturas por fragilidade óssea lombar
  usando aprendizado de máquina*. Relatório final de Iniciação Científica (PIBIC), UNIR, 2025.
