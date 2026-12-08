# Pipeline da MobileNet do PIBIC — especificação a partir do `main.py`

Fonte: `referencia/main.py`, extraído de `fraturas-pibic-main.zip → source.zip → colab/main.py`
(SHA-256 do zip do repositório: `d3178af3832090eba3ba38b61090a20bb713f59007ad08c2445637766f06f8af`).

O autor confirmou que a MobileNet do PIBIC foi treinada com este mesmo script; depois ele trocou
o modelo base para a ResNet152V2 em testes manuais. Neste trabalho a única mudança de comportamento
é voltar o modelo base para a MobileNet e fixar `weight="T2"`.
As linhas citadas abaixo são do `referencia/main.py`.

## 1. Hiperparâmetros e comportamento

| Item | Valor | Linhas do `main.py` |
|---|---|---|
| Nº de folds | `k = 5` | 16, 179 |
| Congelamento | `freeze = 0.3` → primeiras `int(0.3 * len(base_model.layers))` camadas com `trainable = False` | 17, 152–154 |
| Cabeça densa | `Dense(128, relu)` | 18, 160 |
| Dropout | `0.1` | 19, 163 |
| Batch | `64` | 20, 200 |
| Épocas (máx.) | `60` | 21, 201 |
| Entrada | `128 × 128 × 3` | 22, 92, 149 |
| Lista de corpos vertebrais | chaves do `vertebral_images.json`, na ordem do arquivo | 25–30 |
| Embaralhamento dos corpos | `np.random.seed(42)` + `np.random.shuffle` | 33–34 |
| Leitura da imagem | `Image.open` → `convert("RGB")` → `tf.image.resize_with_crop_or_pad(80, 80)` → `tf.image.resize([128, 128])` (bilinear) | 88–93 |
| Normalização | `/ 255` (sem `preprocess_input`) | 115 |
| Ponderação | parâmetro `weight` de `load_dataset` (padrão `"T1T2"`); **aqui `weight="T2"`** | 95, 104–112, 184–185 |
| Embaralhamento das imagens | `np.random.shuffle(indices)` com o estado **global** do NumPy (`seed=None`) a cada chamada de `load_dataset` | 118–126 |
| Modelo base | `ResNet152V2(include_top=False, weights="imagenet")`; **aqui `MobileNet(include_top=False, input_shape=(128,128,3), weights="imagenet")`** | 148–149 |
| Arquitetura | `Sequential([base, GAP2D, Dense(128, relu), BatchNormalization, Flatten, Dropout(0.1), Dense(1, sigmoid)])` | 157–165 |
| Otimizador | `SGD(learning_rate=0.01, momentum=0.9)` | 167 |
| Perda | `BinaryCrossentropy()` | 167 |
| Métrica monitorada | `BinaryAccuracy(name="accuracy", threshold=0.5)` → `val_accuracy` | 167 |
| Folds | `KFold(n_splits=5)` **sem** shuffle sobre os corpos já embaralhados; agrupado por corpo vertebral | 179–185 |
| Checkpoint | `ModelCheckpoint(monitor="val_accuracy", mode="max", save_best_only=True)` | 190 |
| Early stopping | `EarlyStopping(monitor="val_accuracy", patience=5, mode="max")` | 191 |
| Redução do LR | `ReduceLROnPlateau(monitor="val_accuracy", factor=0.1, min_delta=1e-5, patience=3)` | 192 |
| `fit` | `steps_per_epoch = len(X_train) // 64`, `validation_steps = len(X_val) // 64`, `validation_data = (X_val, y_val)` = o próprio fold de teste | 195–204 |
| Avaliação | carrega o melhor checkpoint e prediz o fold de teste inteiro | 207–208 |
| Predições | CSV por fold: imagem, classe, score, classe predita (limiar 0,5) | 210–219 |
| Métricas | AUC (`keras.metrics.AUC`), acurácia, precisão, sensibilidade, especificidade, F1, limiar 0,5 | 222–258 |
| `load_from_file()` / `72.csv` | função incompleta e não usada | 130–143 |

### Números que saem disso para T2
- 200 corpos vertebrais → 40 por fold → **160 corpos (960 imagens) de treino e 40 (240 imagens) de teste** em cada fold.
- `steps_per_epoch = 960 // 64 = 15` (todas as imagens de treino em cada época).
- `validation_steps = 240 // 64 = 3` → **o `val_accuracy` usado no checkpoint, early stopping e LR é
  calculado sobre 192 das 240 imagens do fold** (as 3 primeiras levas, na ordem embaralhada).
  A avaliação final (linha 208) usa as 240. Esse comportamento é mantido (a mesma chamada ao
  `fit`; se o subconjunto de 192 é sempre o mesmo ou se alterna entre épocas depende da versão do
  Keras, que fica registrada em `results/ambiente.json`).
- Os folds são numerados de 0 a 4, como no `main.py` (`enumerate`, linha 181).
- 44 das 1200 imagens T2 têm algum lado > 80 px e são **recortadas** (centralizado) pelo
  `resize_with_crop_or_pad` (linha 91). Mantido.

## 2. Diferenças da reimplementação (`src/`)

Nenhuma delas altera o treino, exceto as duas primeiras, que são o objetivo do trabalho.

| # | Diferença | Motivo |
|---|---|---|
| 1 | Modelo base MobileNet (linhas 148–149) | Modelo do PIBIC (seção 3.3 do plano) |
| 2 | `weight="T2"` | Só T2 neste trabalho |
| 3 | As imagens são lidas de `data/filtered/<filtro>/` (mesmos nomes de arquivo) | O filtro é aplicado antes, uma vez, e salvo em cache. O `controle` é a cópia da original |
| 4 | Métricas customizadas com `tf.bitwise` (linhas 37–85) saem do `compile` | Não influenciam o treino (o monitor é `val_accuracy`) e podem falhar no Keras 3. O log mantém `accuracy` e `auc` |
| 5 | Métricas finais calculadas com `sklearn.metrics` sobre as predições salvas | Mais simples e auditável. A AUC do sklearn é exata; a do Keras usa 200 limiares (diferença pequena) |
| 6 | Checkpoint salva só os pesos (`.weights.h5`) | Mesmos pesos; dispensa `custom_objects` ao recarregar |
| 7 | Sequência do NumPy reproduzida explicitamente | Para o runner ser retomável (pular folds prontos) e ainda assim gerar a **mesma** ordem de corpos e de imagens que o `main.py` geraria em uma execução contínua |
| 8 | Seed do TensorFlow fixada (`tf.keras.utils.set_random_seed(42)` antes de criar cada modelo) e tentativa de `enable_op_determinism()` | O `main.py` não fixava seed do TF. Mesma seed para todos os filtros |

### Sobre a diferença 7
No `main.py`, depois de `np.random.seed(42)` e do embaralhamento dos 200 corpos, cada fold chama
`load_dataset` duas vezes (treino, depois teste), e cada chamada faz um `np.random.shuffle` sobre
`np.arange(n_imagens)` com o estado global. O `src/dados.py` reproduz exatamente essa sequência de
chamadas (seed 42 → shuffle dos corpos → para cada fold: shuffle(960), shuffle(240)) num gerador
isolado, de modo que o fold *k* recebe a mesma ordem mesmo quando os folds anteriores são pulados.
Supõe-se que nada mais consome o estado global do NumPy entre os folds no `main.py`
(o Keras/TF usa os próprios geradores).

## 3. Referência do PIBIC (MobileNet, T2, média dos 5 folds)
AUC 77,6% · Acurácia 71,6% · Precisão 74,3% · Sensibilidade 66,2% · Especificidade 76,9% · F1 69,9%.
