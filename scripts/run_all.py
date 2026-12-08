"""Roda os treinos (filtro × fold) no Colab, de forma retomável.

- Pula os pares (filtro, fold) que já estão em <saida>/metricas.csv.
- Grava as predições e acrescenta a linha de métricas logo após cada fold, direto
  na pasta de saída (no Drive), então uma queda de sessão perde no máximo o fold atual.
- Recusa misturar versões do código: se o metricas.csv tiver outra `versao_codigo`,
  para com erro (use outra pasta de saída).
- Registra o ambiente (TF, Keras, GPU, determinismo) em <saida>/ambiente.json.

Uso (no Colab, a partir da pasta do pacote):
    PYTHONHASHSEED=0 python scripts/run_all.py --dados data --saida /content/drive/MyDrive/pdi-filtros/results
    ... --filtros controle            # só o controle (passo 5)
    ... --filtros todos               # o padrão: os 15, na ordem do configs/filtros.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src import dados  # noqa: E402

COLUNAS = ["filtro", "fold", "ambiente", "acc", "prec", "sens", "esp", "f1", "auc", "tempo_s", "epocas",
           "melhor_epoca", "val_acc_melhor", "n_treino", "n_teste", "camadas_congeladas", "versao_codigo",
           "determinismo", "data_hora"]


def versao_codigo() -> str:
    arq = RAIZ / "VERSAO.txt"
    return arq.read_text(encoding="utf-8").split()[0] if arq.exists() else "dev"


def preparar_ambiente(saida: Path) -> tuple[str, bool]:
    import tensorflow as tf
    from tensorflow import keras

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        sys.exit("ERRO: nenhuma GPU visível. No Colab: Ambiente de execução → Alterar tipo → GPU T4.")
    nome_gpu = tf.config.experimental.get_device_details(gpus[0]).get("device_name", "GPU")

    determinismo = os.environ.get("PDI_DETERMINISMO", "1") == "1"
    if determinismo:
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception as e:  # noqa: BLE001
            print(f"AVISO: enable_op_determinism falhou ({e}); seguindo sem determinismo.")
            determinismo = False

    info = {
        "data_hora": datetime.now().isoformat(timespec="seconds"),
        "versao_codigo": versao_codigo(),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "python": platform.python_version(),
        "gpu": nome_gpu,
        "determinismo_tf": determinismo,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }
    saida.mkdir(parents=True, exist_ok=True)
    arq = saida / "ambiente.json"
    historico = json.loads(arq.read_text(encoding="utf-8")) if arq.exists() else []
    historico = historico if isinstance(historico, list) else [historico]
    historico.append(info)
    arq.write_text(json.dumps(historico, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return nome_gpu, determinismo


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dados", type=Path, required=True, help="pasta com filtered/ e vertebral_images.json")
    ap.add_argument("--saida", type=Path, required=True)
    ap.add_argument("--filtros", nargs="+", default=["todos"])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--checkpoints", type=Path, default=Path("/content/checkpoints"))
    args = ap.parse_args()

    cfg = yaml.safe_load((RAIZ / "configs" / "filtros.yaml").read_text(encoding="utf-8"))
    ordem = [e["id"] for e in cfg["experimentos"]]
    filtros = ordem if args.filtros == ["todos"] else args.filtros
    desconhecidos = set(filtros) - set(ordem)
    if desconhecidos:
        sys.exit(f"ERRO: filtros desconhecidos: {sorted(desconhecidos)}")

    versao = versao_codigo()
    arq_metricas = args.saida / "metricas.csv"
    feitos = set()
    if arq_metricas.exists():
        df = pd.read_csv(arq_metricas)
        outras = set(df["versao_codigo"].astype(str)) - {versao}
        if outras:
            sys.exit(f"ERRO: {arq_metricas} tem resultados de outra versão do código ({outras}); "
                     f"esta é {versao}. Use outra pasta de saída.")
        feitos = set(zip(df["filtro"], df["fold"].astype(int)))

    pendentes = [(f, k) for f in filtros for k in args.folds if (f, k) not in feitos]
    print(f"Versão do código: {versao} | concluídos: {len(feitos)} | pendentes nesta rodada: {len(pendentes)}")
    if not pendentes:
        return 0

    from src import treino  # importa TF só agora

    nome_gpu, determinismo = preparar_ambiente(args.saida)
    corpos = dados.carregar_corpos(args.dados / "vertebral_images.json")
    folds = dados.particoes(corpos)

    for i, (filtro, k) in enumerate(pendentes, 1):
        print(f"\n===== [{i}/{len(pendentes)}] filtro={filtro} fold={k} =====", flush=True)
        linha = treino.treinar_fold(filtro, k, args.dados, args.saida, args.checkpoints, folds[k], corpos)
        linha.update({"ambiente": nome_gpu, "versao_codigo": versao, "determinismo": determinismo,
                      "data_hora": datetime.now().isoformat(timespec="seconds")})

        df_novo = pd.DataFrame([linha])[COLUNAS]
        if arq_metricas.exists():
            df_novo = pd.concat([pd.read_csv(arq_metricas), df_novo], ignore_index=True)
        tmp = arq_metricas.with_suffix(".tmp")
        df_novo.to_csv(tmp, index=False)
        os.replace(tmp, arq_metricas)
        print(f"-> AUC {linha['auc']:.4f} | acc {linha['acc']:.4f} | {linha['epocas']} épocas | "
              f"{linha['tempo_s']:.0f} s", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
