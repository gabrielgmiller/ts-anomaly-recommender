# Registro de execução — pós-processamento em alarmes, janela e probation do UCR

**Data:** 07/10/2026
**Escopo:** Etapa A (código, com testes) e Etapa B (piloto). A Etapa 1
completa **não** foi re-rodada.
**Commits:** Etapa A, `dcc007c`; Etapa B, ver `git log` (commit seguinte).

Este documento descreve, em ordem cronológica, tudo o que foi feito, por que
foi feito, o que foi medido e o que ficou de fora. Ele também serve de
entrada para `Texto/diario_execucao_tcc2.md`, que não existe nesta máquina
(está no outro computador, como diz o `CLAUDE.md`). O texto pronto para colar
no diário está na seção 7.

---

## 1. Ponto de partida (problema relatado)

- Em `results/etapa1_ucr/`, 221 das 247 séries válidas tinham como vencedor
  o detector "não detectar nada" (nenhum método com `score_normalizado > 0`).
  Conferido em `results/etapa1_ucr/vencedores.csv`: 26 de 247 séries têm algum método > 0 em alguma forma.
- Hipótese de diagnóstico: os métodos emitem uma decisão **por ponto**, e o
  NAB Score pune cada ponto marcado fora da janela como falso positivo
  (≈ −0,11 no perfil `standard`). Com 1 janela por série, nulo = −1 e
  perfeito = +1, então mais de 9 FPs já deixam o score abaixo de zero.
  Na série mediana do UCR (30 mil pontos, anomalia de 101 pontos) o rígido
  marcava ~280 pontos, e o adaptativo e o fuzzy, mais de 3.000.
- Restrição metodológica: **não** reduzir `contamination`, porque o valor
  "certo" dependeria do rótulo (vazamento).
- Regra do projeto (`CLAUDE.md`): apresentar o plano e esperar confirmação
  antes de alterar `src/`. O plano foi apresentado e aprovado ("sim").

## 2. Investigação antes do plano (somente leitura)

Arquivos lidos: `CLAUDE.md`, `src/nab_score.py`, `src/ucr_loader.py`,
`src/vendor/nab_sweeper.py`, `src/particao_ajuste.py`, `run_etapa1.py`,
`run_etapa1_ucr.py`, `pontuar_limiarizacao.py`, os testes existentes,
`results/etapa1_ucr/resumo_execucao.json` e
`data/processed_ucr/dataset_manifest_ucr.csv`.

Constatações:

1. **Probation do UCR (A3): o problema existia e era maior que o esperado.**
   `run_etapa1_ucr.py` já passava `probation_percent = fim_treino / n`, mas
   `Sweeper._getProbationaryLength` (código do NAB) calcula
   `min(floor(f·n), f·5000)`. Como a menor série do UCR tem 6.684 pontos,
   o teto `f·5000` vale em **250 de 250 séries**. Na série mediana
   (f ≈ 0,30) o probation ficava em ~1.500 pontos em vez de ~9.000. O
   rígido não era afetado, porque já zera as flags até `n_ajuste`. O
   adaptativo e o fuzzy marcavam pontos dentro do segmento de ajuste, e
   esses pontos viravam FP.
2. **O NAB não tem esse problema.** Lá
   `n_ajuste = comprimento_ajuste(n, 0.15) = min(floor(0,15·n), 0,15·5000)`,
   a mesma fórmula do probation do `Sweeper`. Os dois coincidem
   exatamente.
3. **Causa dos 171 `ZeroDivisionError` (A4).** As 171 falhas vêm de 3
   séries × 19 métodos × 3 formas: `079_DISTORTEDresperation2`,
   `108_NOISEresperation2` e `187_resperation2`. Nas três, a região
   rotulada tem **1 ponto** (`inicio == fim`). Para cada ponto depois de uma
   janela, o `Sweeper` calcula
   `abs(prevWindowRightIndex - i) / (prevWindowWidth - 1)`, e com largura 1
   o denominador é 0. Isso explica as "247 séries válidas" de 250.
4. Distribuição das larguras rotuladas no UCR: mín 1, mediana 101, máx
   1.701. 20 séries têm largura ≤ 2.
5. Estratos pelo nome do arquivo: original 142, DISTORTED 92, NOISE 16.
6. `_linha_nab` (em `run_etapa1.py`) é a função compartilhada pelos três
   scripts que pontuam: `run_etapa1.py`, `run_etapa1_ucr.py` e
   `pontuar_limiarizacao.py`, que pontua o fuzzy do NAB. Ela é o ponto
   único para aplicar o pós-processamento às 3 formas, no NAB e no UCR.
7. As detecções por ponto já estavam gravadas em
   `results/etapa1/deteccoes/` (24 séries) e
   `results/etapa1_ucr/deteccoes/` (250 séries). O piloto podia, então,
   repontuar sem re-rodar os detectores.
8. Os rótulos do NAB estão em `data/raw/combined_windows.json`.

## 3. Decisões tomadas e confirmadas no plano

- **Evento que começa dentro do refratário:** é descartado inteiro, mesmo
  que se estenda além do fim do refratário.
- **Evento que começa no probation:** o alarme cai no probation e é
  ignorado, como no NAB original.
- **Controle `sem_pos` no piloto:** nova janela e novo probation, sem
  alarmes. Serve para separar o efeito de A2/A3 do efeito de A1.
- **`anomalia_real` do UCR não muda.** Só a janela de *pontuação* muda.
- **O código vendorizado do NAB continua sem modificações.** A mudança de
  probation é feita por uma subclasse.

## 4. Etapa A — código (passo a passo)

### A1. `src/alarmes.py` (novo)

- `periodo_refratario(n, frac)` → `r = round(frac · n)`. Valida
  `0 ≤ frac < 1`.
- `pontos_para_alarmes(flags, frac_refratario=0.01)`:
  1. converte a entrada (array, lista ou `pd.Series`) em vetor booleano;
  2. acha o início de cada evento: ponto marcado cujo anterior não é
     marcado;
  3. percorre os inícios em ordem e emite alarme se for o primeiro ou se
     `i − último_alarme > r`; caso contrário descarta. Eventos descartados
     não reiniciam o refratário;
  4. devolve um vetor booleano com `True` só nos alarmes.
- `r` depende só de `n`, nunca do rótulo. A docstring registra que isso
  imita a saída esparsa dos detectores do NAB original.

Integração (`run_etapa1.py`, `_linha_nab`):
- novos parâmetros `frac_refratario` (default 0.01; `None` desliga o
  pós-processamento e reproduz a pontuação antiga) e `n_probation`;
- `n_anomalias_detectadas` continua contando **pontos**; a nova coluna
  `n_alarmes` conta os alarmes pontuados; a nova coluna `frac_refratario`
  registra o parâmetro;
- `COLUNAS_NAB` ganhou `n_alarmes` e `frac_refratario`;
- `resumo_execucao.json` ganhou `frac_refratario` e `pos_processamento`;
- CLI `--frac-refratario` em `run_etapa1.py`, `run_etapa1_ucr.py` e
  `pontuar_limiarizacao.py`. Este último foi incluído para que o fuzzy do
  NAB passe pelo mesmo pós-processamento.

### A2. Janela UCR no padrão NAB (`src/ucr_loader.janela_nab_ucr`)

- Entradas: `n`, `inicio_anomalia`, `fim_anomalia` (1-based, inclusivos,
  convenção do nome do arquivo).
- Largura = `min(n, max(round(0,10·n), largura_rotulada))`.
- Centro = meio da região rotulada; início = `floor(centro − (largura−1)/2)`.
- Se a janela encosta numa borda, ela é **deslocada** (não encolhida) para
  caber em `[1, n]`.
- Um ajuste final garante que a região rotulada fique inteira dentro,
  absorvendo erros de arredondamento.
- `run_etapa1_ucr._janela_serie` passou a usar essa função.

### A3. Probation do UCR = `fim_treino`

- `src/nab_score.py`: classe `_SweeperProbationFixo(Sweeper)`, que
  sobrescreve só `_getProbationaryLength` para devolver
  `min(n_probation, n)`.
- `calcular_nab_score(..., n_probation=None)`: se informado, usa essa
  subclasse e ignora `probation_percent`.
- `run_etapa1_ucr._pontuar_resultado` passa `n_probation = fim_treino`.
- NAB: nada muda (constatação 2).

### A4. ZeroDivisionError

- A causa foi eliminada por A2: a janela tem largura ≥ 10% de n, nunca 1.
- Defesa adicional: `calcular_nab_score` chama `_validar_janelas`, que
  levanta `ValueError` com mensagem clara se uma janela tiver menos de 2
  pontos. Isso substitui o erro obscuro dentro do vendor. Se os limites da
  janela não existirem na série, a validação não interfere, e o
  comportamento do `Sweeper` fica como antes.

### Testes adicionados

| Arquivo | O que verifica |
|---|---|
| `tests/test_alarmes.py` (11) | evento → 1 alarme no 1º ponto; `frac=0` só deduplica; refratário descarta evento que começa dentro e mantém o que começa depois (limite exato `i − último = r` descartado); eventos descartados não reiniciam o refratário; série toda marcada → 1 alarme; vazio/sem flags; alarmes ⊆ pontos marcados; aceita `pd.Series`; `r = round(frac·n)`; `frac` inválido → erro |
| `tests/test_ucr_loader.py` (+6) | janela de 10% centrada; deslocamento nas bordas esquerda e direita; região maior que 10% fica contida; região de 1 ponto vira janela larga; região fora da série → erro |
| `tests/test_nab_score.py` (+2) | janela de 1 ponto → `ValueError` claro; `n_probation=8000` ignora FP no ponto 3000, que com o teto (`0,4·5000 = 2000`) seria penalizado |
| `tests/test_run_etapa1_ucr.py` (+3) | `n_alarmes ≤ n_anomalias_detectadas` e `frac_refratario` registrado; flag dentro de `fim_treino` (acima do teto do NAB) não penaliza nenhuma das 57 colunas; região rotulada de 1 ponto sem erro |
| `tests/test_etapa1.py` (+2) | colunas novas no NAB; um evento de 100 pontos fora da janela: score < 0 por ponto e > 0 com alarmes (101 pontos → 2 alarmes) |
| `tests/test_piloto_alarmes.py` (4) | estrato pelo nome; alocação proporcional 12/7/1; amostra determinística com seed; tabela conta informativas e troca de vencedor |

Resultado: `pytest`, **212 testes passando** ao final (eram 182 antes).

README: seção "Pós-processamento em alarmes e pontuação do UCR", colunas
novas de `nab_scores.csv`, opções de CLI e nota de correção do
`ZeroDivisionError` na seção UCR.

## 5. Etapa B — piloto (`piloto_alarmes.py`)

### Desenho

- **Amostra UCR:** 20 séries, estratificadas pelo tipo no nome do arquivo,
  com alocação proporcional por maiores restos e mínimo de 1 por estrato:
  original 12, DISTORTED 7, NOISE 1. Seed 42. As séries estão em
  `results/piloto_alarmes/amostra.csv`; vão de 7.501 a 900.000 pontos.
- **Amostra NAB:** 5 das 6 categorias, sorteadas com seed 42, e 1 série
  por categoria: `art_daily_jumpsup`, `exchange-2_cpc_results`,
  `rogue_agent_key_updown`, `occupancy_6005` e `Twitter_volume_KO`.
- **Fonte das decisões:** `results/etapa1*/deteccoes/*.csv.gz`, sem
  re-rodar detector. No NAB, o fuzzy é recalculado como em
  `pontuar_limiarizacao.py`, porque não fica gravado em `deteccoes/`.
- **Configurações:** `atual` (scores já gravados), `sem_pos`, `frac=0`,
  `frac=0.005`, `frac=0.01` e `frac=0.02`.
- **Vencedor efetivo:** método de maior score se ele for > 0; senão,
  `nulo`. "Vencedor mudou" compara com `atual`.
- **Saídas:** apenas em `results/piloto_alarmes/`; nada foi escrito em
  `results/etapa1*/`.
- **Tempo:** ~9 min por configuração, ~45 min no total (Sweeper em Python
  puro; 1,87 milhão de pontos × 57 colunas).

### Checagens de sanidade

- 0 falhas e 0 linhas com erro em todas as configurações novas. As 3 séries
  com região de 1 ponto não estavam na amostra; o caso é coberto por teste.
- NAB `sem_pos` × `atual`: 285 linhas, diferença máxima de 1,8·10⁻¹²,
  ou seja, a pontuação nova sem alarmes reproduz exatamente a antiga
  (como esperado, porque no NAB nada além dos alarmes muda).

### Resultados

Tabela completa em `results/piloto_alarmes/comparacao.md` (copiada no
README). Resumo do UCR:

| forma | config | melhor > 0 | mediana score | mediana vencedor | mínimo | mediana alarmes |
|---|---|---|---|---|---|---|
| rígido | atual | 0/20 | −1.042 | 0,0 | −4,9·10⁶ | 202 |
| rígido | sem_pos | 2/20 | −762 | 0,0 | −3,1·10⁶ | 202 |
| rígido | frac=0 | 11/20 | −245 | 43,7 | −2,3·10⁴ | 80 |
| rígido | frac=0.01 | 16/20 | −40 | 60,8 | −300 | 30 |
| rígido | frac=0.02 | 18/20 | 0,0 | 66,3 | −107 | 21 |
| adaptativo | atual | 0/20 | −13.926 | −22,0 | −3,0·10⁵ | 2.727 |
| adaptativo | frac=0.01 | 10/20 | −104 | 2,4 | −330 | 91 |
| adaptativo | frac=0.02 | 13/20 | −15 | 29,3 | −121 | 47 |
| fuzzy | atual | 0/20 | −17.630 | −22,0 | −1,1·10⁶ | 3.486 |
| fuzzy | frac=0.01 | 6/20 | −118 | 0,0 | −333 | 92 |
| fuzzy | frac=0.02 | 12/20 | −19 | 12,2 | −122 | 48 |

Vencedores no UCR com `frac=0.01`:
- rígido: mahalanobis 5, cusum 4, nulo 4, autoencoder 3, pca 2, kmeans 1,
  média móvel 1;
- adaptativo: nulo 10, cusum 7, média móvel 1, pca 1, svm 1;
- fuzzy: nulo 14, cusum 3, kde 1, knn 1, zscore 1.

### Avaliação contra o critério combinado

Critério: "as informativas do UCR sobem de forma clara e os scores param de
chegar a −10⁴".

- **Informativas:** sobem de forma clara. Com `frac ≥ 0.005`: rígido 0 → 16,
  adaptativo 0 → 10 e fuzzy 0 → 4–6; com `0.02`, 18, 13 e 12. Os vencedores
  são variados, não um único método se aproveitando da regra.
- **Piso:** com `frac ≥ 0.005`, o mínimo fica em −755 ou mais (não chega a
  −10⁴). Com `frac = 0` (só dedup) **não** atende: o mínimo ainda é
  −2,3·10⁴ (rígido) e −5,3·10⁴ (fuzzy).
- **Ressalva importante:** a melhora do piso é em parte **mecânica**. O
  refratário limita os alarmes a ≈ 1/frac por série, qualquer que seja n.
  Os máximos observados foram 199 (0,005), 100 (0,01) e 50 (0,02). Isso
  limita, por construção, o pior score possível. A evidência que não é
  mecânica é o aumento de informativas e a diversidade de vencedores.
- **Decomposição:** `sem_pos` (só janela e probation) muda pouco
  (rígido 0 → 2, adaptativo 0 → 1). O efeito vem principalmente dos
  alarmes (A1).
- **NAB:** mesma direção, efeito menor (já eram 5/5, 4/5 e 3/5
  informativas; com 0,01 vão a 5/5, 5/5 e 5/5).

Nenhum parâmetro foi ajustado depois de ver os resultados. As 4 frações
foram fixadas antes da execução.

## 6. O que NÃO foi feito / pendências

- A Etapa 1 completa (NAB 24, NAB extra 28, UCR 250) **não** foi
  re-rodada. `results/etapa1*/` continuam com a pontuação antiga; as Fases
  C/D (Friedman/Nemenyi, finalistas, recomendador, meta-aprendiz) ainda
  usam esses números.
- A escolha final de `frac_refratario` (0,01 é o default; 0,02 dá mais
  informativas) é uma decisão metodológica sua. Ela deve ser fixada antes
  de re-rodar e justificada sem olhar o rótulo. Lembrete: o teto de
  ≈ 1/frac alarmes por série é uma propriedade do método e deve ser citado
  na monografia.
- O piloto tem 20 + 5 séries; os números são indicativos, não definitivos.

## 7. Entrada para `Texto/diario_execucao_tcc2.md`

> **07/10/2026 — Alarmes esparsos, janela e probation do UCR (Etapas A e B).**
> Diagnóstico: no UCR, 221/247 séries tinham "nulo" como vencedor porque o
> NAB Score pune cada ponto marcado fora da janela (≈ −0,11) e os métodos
> marcam centenas a milhares de pontos. Mudanças (commit `dcc007c`):
> (A1) `src/alarmes.py` converte a decisão por ponto em alarmes
> (1 por evento + refratário de round(frac·n), sem rótulo), aplicado às 3
> formas no NAB e no UCR, com `n_alarmes` registrado ao lado de
> `n_anomalias_detectadas`; (A2) janela UCR no padrão NAB, 10% de n
> centrada na região rotulada; (A3) probation UCR = `fim_treino`. O teto
> f·5000 do Sweeper cortava o probation nas 250 séries (mediana ~1.500 em
> vez de ~9.000 pontos). No NAB não há o problema, porque `n_ajuste` e o
> probation usam a mesma fórmula; (A4) os 171 `ZeroDivisionError` vinham
> de 3 séries *resperation2* com região rotulada de 1 ponto (divisão por
> largura−1 no Sweeper), e A2 elimina a causa. 212 testes verdes.
> Piloto (20 UCR estratificadas + 5 NAB, seed 42, repontuação das
> detecções salvas): com frac=0,01, as informativas do UCR vão de 0/20 a
> 16/20 (rígido), 10/20 (adaptativo) e 6/20 (fuzzy); o mínimo vai de
> −4,9·10⁶ a −300; os vencedores são variados (mahalanobis, cusum,
> autoencoder, pca...). Ressalva: o refratário limita os alarmes a
> ≈ 1/frac por série, então parte da melhora do piso é mecânica. Com
> frac=0 (só dedup) o piso ainda chega a −5·10⁴. Etapa 1 completa ainda
> não re-rodada; falta fixar frac_refratario.

---

## 8. Escolha de `frac_refratario` (08/10/2026)

Pergunta: qual fração usar? Decisão: **0,01**. Motivos:

1. **Foi fixado antes do piloto.** Escolher 0,02 porque "deu mais
   informativas" seria ajustar com base nos rótulos (o piloto é pontuado
   com eles).
2. **Justificativa que não depende dos scores.** Nas 24 séries do NAB, há
   de 1 a 5 anomalias e as janelas ocupam de 2% a 10% de n (mediana de
   5%). Com 0,02, o refratário fica do tamanho da janela mais estreita: um
   FP logo antes dela pode apagar o acerto e o método é punido duas vezes
   (FP + FN). Com 0,01, ele cobre no máximo metade dessa janela.
3. **Estabilidade do ranking.** Correlação de Spearman entre a ordem média
   dos 19 métodos em 0,01 e nas outras frações (piloto): com 0,005,
   0,89–0,99; com 0,02, 0,75–0,95; com 0 (só dedup), 0,80–0,94. O ranking
   é estável até 0,01 e começa a mudar em 0,02.

0,005 e 0,02 ficam como análise de sensibilidade.

## 9. Mais séries? (08/10/2026)

Recomendação: **não buscar novas séries agora**. Verificação feita: as 250
séries do UCR vêm de só **100 séries-base** (46 famílias; ex.:
InternalBleeding 28, ECG 17, resperation 17). O LOSO atual retira uma série
por vez, então variantes quase idênticas (DISTORTED/NOISE/original) ficam
no treino e inflam o resultado do recomendador. A correção prioritária é
validar retirando o grupo inteiro (leave-one-group-out). Bases candidatas
óbvias (Yahoo, NASA) são as criticadas por Wu & Keogh, e o prazo de
novembro é curto.

## 10. Re-rodada da Etapa 1 com alarmes (08/10/2026)

Comando autorizado: "pode rerodar a etapa 1 com alarmes".

### Passo a passo

1. Criei um diretório temporário com `labels/combined_windows.json`
   (cópia de `data/raw/`), porque `run_etapa1.py` espera
   `<nab-source>/labels/`.
2. Rodei em sequência, em segundo plano: `run_etapa1.py` (NAB-24),
   `pontuar_limiarizacao.py` (fuzzy NAB-24), os mesmos dois para o NAB
   extra e `run_etapa1_ucr.py`, todos com `--frac-refratario 0.01`.
3. **Problema encontrado:** `run_etapa1.py` re-roda os detectores. Ao
   comparar as novas `deteccoes/` do NAB-24 com as versionadas no git, 23
   de 24 séries tinham colunas diferentes (ARIMA, LOF, SVM, PCA). Trocas
   de decisão: SVM 5.074, LOF 301 e, no adaptativo, LOF 677 e SVM 445.
4. **Causa:** ambiente diferente. `resumo_execucao.json` original do NAB-24
   registra Python 3.14.0, numpy 2.4.6, scipy 1.17.1 e scikit-learn 1.9.0
   (outro computador); esta máquina tem 3.13.0, 2.5.3, 1.18.1 e 1.9.1. Os
   detectores não mudaram no código para o NAB: `svm_max_treino` fica
   desligado e `n_ajuste` não é usado. Confirmação: o NAB extra, gerado
   originalmente nesta máquina, foi re-detectado com **0 decisões
   trocadas** (só diferenças numéricas mínimas em kmeans e cblof).
5. **Decisão:** não misturar mudança de detecção com mudança de
   pontuação. Restaurei pelo git as `deteccoes/` e os
   `resumo_execucao.json`/`resumo_limiarizacao.json` originais do NAB e do
   NAB extra.
6. Criei `repontuar_etapa1_nab.py`, que pontua as 3 formas a partir de
   `deteccoes/` sem re-rodar detector. É o equivalente, no NAB, à retomada
   do `run_etapa1_ucr.py`. A função `pontuar_serie_de_deteccoes` passou a
   ser usada também pelo `piloto_alarmes.py`. Teste novo
   (`test_repontuar_sem_alarmes_reproduz_run_etapa1`): repontuar sem
   alarmes reproduz exatamente os scores do `run_etapa1.py`.
7. Repontuei o NAB-24 (1.368 linhas, 0 erros, 45 s) e o NAB extra (1.596
   linhas, 0 erros, 57 s). A checagem de consistência do rígido
   recalibrado deu NAB 0/336 e NAB extra 24/392 divergências, idênticas
   aos registros originais.
8. UCR: `run_etapa1_ucr.py` usou o caminho de retomada nas 250 séries
   (nenhum detector re-rodado). Resultado: 250/250 séries, 14.250 linhas,
   **0 falhas** (os 171 ZeroDivisionError sumiram), 87 min.
9. Regenerei `results/etapa1_ucr/nab_scores_validas.csv`; como não há mais
   série com erro, ele é igual à tabela completa (250 séries).
10. `pytest`: 213 testes passando.

### Resultado (antes → depois)

| base | forma | informativas | mediana score | mínimo | mediana alarmes (antes: pontos) |
|---|---|---|---|---|---|
| NAB | rígido | 21 → 24/24 | −55,7 → 35,8 | −2,3·10⁴ → −166 | 83 → 17 |
| NAB | adaptativo | 12 → 23/24 | −451 → 13,2 | −6,3·10³ → −253 | 284 → 38 |
| NAB | fuzzy | 10 → 23/24 | −1.031 → −1,9 | −2,5·10⁴ → −254 | 486 → 49 |
| NAB extra | rígido | 21 → 26/28 | −220 → 23,6 | −4,1·10⁴ → −357 | 150 → 25 |
| NAB extra | adaptativo | 9 → 22/28 | −774 → −11,6 | −2,6·10⁴ → −368 | 446 → 52 |
| NAB extra | fuzzy | 6 → 24/28 | −1.725 → −15,5 | −5,9·10⁴ → −373 | 827 → 56 |
| UCR | rígido | 24/247 → 187/250 | −1.381 → −55,2 | −4,9·10⁶ → −350 | 283 → 34 |
| UCR | adaptativo | 9/247 → 97/250 | −15.595 → −152 | −4,4·10⁵ → −360 | 3.102 → 89 |
| UCR | fuzzy | 4/247 → 78/250 | −19.126 → −163 | −1,4·10⁶ → −364 | 3.761 → 90 |

Séries informativas em qualquer forma: NAB 21 → 24/24, NAB extra
21 → 26/28 e UCR 26/247 → 191/250. No total, **68/299 → 241/302**.

Vencedores efetivos no UCR: no rígido, nulo 63, mahalanobis 46,
autoencoder 35, pca 27, cusum 15, grubbs 9, isolation_forest 9. No
adaptativo, nulo 153, cusum 34, svm 20, iqr 10. No fuzzy, nulo 172,
cusum 48, iqr 13.

### Pendências depois da re-rodada

- As Fases C e D (`comparacao_estatistica/`, `selecao_finalistas/`, base de
  conhecimento, `recomendador/`, `meta_aprendiz/`) **ainda usam os scores
  antigos** e precisam ser refeitas.
- Antes de refazer a Fase D: trocar o LOSO por leave-one-group-out
  (seção 9).
- Para a monografia: registrar que as detecções do NAB-24 não são
  reprodutíveis bit a bit em outro ambiente, e que por isso se repontuou
  sobre as detecções versionadas.
