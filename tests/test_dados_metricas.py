"""Testes da partição (src/dados.py) e das métricas (src/metricas.py). Rodam sem TensorFlow."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.model_selection import KFold

from src import dados, metricas

RAIZ = Path(__file__).resolve().parents[1]
JSON = RAIZ / "data" / "original" / "vertebral_images.json"

pytestmark_dados = pytest.mark.skipif(not JSON.exists(), reason="data/original não extraído")


@pytest.fixture(scope="module")
def corpos():
    return dados.carregar_corpos(JSON)


@pytestmark_dados
def test_folds_agrupados_e_completos(corpos):
    folds = dados.particoes(corpos)
    assert len(folds) == 5
    todos_teste = []
    for f in folds:
        assert len(f["corpos_treino"]) == 160 and len(f["corpos_teste"]) == 40
        assert not set(f["corpos_treino"]) & set(f["corpos_teste"]), "vazamento de corpo vertebral"
        assert len(f["perm_treino"]) == 960 and len(f["perm_teste"]) == 240
        assert sorted(f["perm_treino"]) == list(range(960))
        todos_teste += f["corpos_teste"]
    assert sorted(todos_teste) == sorted(corpos)


@pytest.mark.parametrize("fold", range(5))
@pytestmark_dados
def test_imagens_do_fold_sao_t2_dos_corpos(corpos, fold):
    f = dados.particoes(corpos)[fold]
    caminhos, rotulos = dados.listar_imagens(corpos, f["corpos_teste"])
    assert all(Path(c).name.startswith("T02-") for c in caminhos)
    assert {Path(c).name[4:11] for c in caminhos} == set(f["corpos_teste"])
    assert all(r == corpos[Path(c).name[4:11]]["Class"] for c, r in zip(caminhos, rotulos))


@pytestmark_dados
def test_reproduz_sequencia_global_do_main_py(corpos):
    """Mesma sequência que o main.py geraria com np.random global numa execução contínua."""
    np.random.seed(42)
    ordem = np.array(list(corpos.keys()))
    np.random.shuffle(ordem)
    esperado = []
    for tr, te in KFold(n_splits=5).split(ordem):
        idx_tr = np.arange(len(dados.listar_imagens(corpos, ordem[tr])[0]))
        np.random.shuffle(idx_tr)
        idx_te = np.arange(len(dados.listar_imagens(corpos, ordem[te])[0]))
        np.random.shuffle(idx_te)
        esperado.append((ordem[tr].tolist(), ordem[te].tolist(), idx_tr, idx_te))

    np.random.seed(123)  # o estado global não pode influenciar
    obtido = dados.particoes(corpos)
    for (tr, te, ptr, pte), f in zip(esperado, obtido):
        assert f["corpos_treino"] == tr and f["corpos_teste"] == te
        assert np.array_equal(f["perm_treino"], ptr) and np.array_equal(f["perm_teste"], pte)


def test_metricas_valores_conhecidos():
    y = [1, 1, 1, 1, 0, 0, 0, 0]
    s = [0.9, 0.8, 0.6, 0.2, 0.7, 0.3, 0.1, 0.4]
    m = metricas.calcular(y, s)
    # TP=3 FN=1 FP=1 TN=3
    assert m["acc"] == pytest.approx(0.75)
    assert m["prec"] == pytest.approx(0.75)
    assert m["sens"] == pytest.approx(0.75)
    assert m["esp"] == pytest.approx(0.75)
    assert m["f1"] == pytest.approx(0.75)
    # pares (pos, neg) corretamente ordenados: 4 + 4 + 3 + 1 = 12 de 16
    assert m["auc"] == pytest.approx(12 / 16)


def test_metricas_limiar_estrito():
    # main.py usa y_pred > 0.5: score exatamente 0,5 conta como negativo
    m = metricas.calcular([1, 0], [0.5, 0.1])
    assert m["sens"] == 0.0 and m["esp"] == 1.0
