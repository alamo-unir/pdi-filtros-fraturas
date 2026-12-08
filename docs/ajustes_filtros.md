# Ajustes nos filtros após a inspeção visual (antes de qualquer treino)

Data: 2026-12-06. Aprovados pelo autor na checagem do passo 3 do roteiro, com base apenas na
grade visual (`results/figs/grade_filtros.png`) e nas estatísticas de alteração das imagens
(`results/estatisticas_filtros.csv`). **Nenhum treino tinha sido executado.** Ajuste único,
conforme a nota 4 da seção 5 do plano.

## Ajuste 1 — Fundo preenchido pelo pixel da ROI mais próximo antes de filtrar

**Problema observado.** As ROIs vêm segmentadas, com o fundo zerado (~45% dos pixels).
Reaplicar a máscara depois do filtro elimina o halo do lado do fundo, mas os pixels da
vértebra junto ao contorno ainda tinham zeros na vizinhança. O resultado foi um contorno
claro nos filtros de aguçamento (bem visível no Laplaciano e no Sobel; mais fraco no Roberts
e no high-boost) e um contorno escuro nos de suavização. Isso arriscava que a rede aprendesse
o formato da máscara em vez da textura do corpo vertebral.

**Mudança.** Antes de aplicar o filtro, cada pixel de fundo recebe o valor do pixel da ROI
mais próximo (transformada de distância euclidiana, `scipy.ndimage.distance_transform_edt`).
Depois do filtro, os pixels de fundo voltam a 0, como antes. Efeito: a vizinhança é
estendida a partir da própria ROI, o equivalente a um `BORDER_REPLICATE` no contorno da
máscara.

**Alcance.** O ajuste muda os filtros espaciais (média, gaussiano, mediana, contraste
adaptativo, Laplaciano, high-boost, Sobel, Roberts, Kirsch). Ele não altera as
transformações pixel a pixel (log, gama, alargamento) nem as operações de histograma
(equalização, expansão): essas já usavam só os pixels da ROI. No contraste adaptativo,
μ e σ locais também passam a ser calculados sem os zeros do fundo.

**Teste.** `test_contorno_da_mascara_nao_cria_borda`: uma ROI constante sobre fundo zero
sai inalterada em todos os filtros espaciais.

## Ajuste 2 — Sobel normalizado por 4

**Problema observado.** Com g = f + 0,5·‖∇f‖, 15,3% dos pixels da ROI passavam de 255 e
eram cortados, contra 0,8% no Kirsch e 2,1% no Roberts.

**Causa.** O Kirsch já era dividido por 15, a soma dos pesos positivos de cada máscara.
O Sobel não era normalizado, e a soma dos seus pesos positivos é 4.

**Mudança.** g = f + 0,5·‖∇f‖/4. Os três operadores de gradiente ficam na mesma escala
(Roberts: soma dos pesos positivos = 1, sem normalização necessária).

**Teste.** `test_sobel_normalizado_por_4`.

## Outro detalhe

No contraste adaptativo, o limiar que considera uma janela "plana" (σ local ≈ 0, pixel
mantido) passou de 1e-6 para 1e-3. Num 7×7 de inteiros, o menor σ real é ~0,14, então isso
só elimina erro numérico de E[f²] − μ² sem mudar janelas reais.

## Para o artigo (Métodos)
Uma frase: "Para evitar que o contorno da segmentação gerasse bordas artificiais, o fundo
foi preenchido com o valor do pixel da ROI mais próximo antes de cada filtro e zerado
novamente após a filtragem; a magnitude do gradiente de Sobel foi normalizada pela soma dos
pesos positivos da máscara (4), como no operador de Kirsch (15)."
