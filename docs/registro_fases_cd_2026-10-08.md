# Registro de execução — Fases C e D refeitas com a nova pontuação

**Data de início:** 08/10/2026
**Antecedente:** `docs/registro_alarmes_2026-10-07.md` (alarmes, janela e
probation do UCR; Etapa 1 repontuada no commit `b2fd605`).

Documento escrito à medida que o trabalho avança. Cada seção registra o que
foi feito, por quê e o que saiu.

---

## 1. Ponto de partida

- A Etapa 1 foi repontuada com alarmes (`frac_refratario = 0,01`). As
  séries informativas foram de 68/299 para 241/302.
- As Fases C (comparação estatística, seleção de finalistas) e D (base de
  conhecimento, recomendador por similaridade, meta-aprendiz) **ainda usam
  os scores antigos**.
- Problema de validação levantado em 08/10: as 250 séries do UCR vêm de só
  100 séries-base (46 famílias). O LOSO atual retira uma série por vez, e
  as variantes quase idênticas (DISTORTED/NOISE/original) ficam no treino,
  o que infla os resultados.

## 2. Investigação (somente leitura)

Scripts lidos: `comparar_metodos.py`, `selecionar_finalistas.py`,
`construir_base_conhecimento.py`, `validar_recomendador.py`,
`treinar_meta_aprendiz.py`, `src/recomendador.py`.

Constatações:

1. **Ordem de dependência:** `nab_scores.csv` alimenta `comparar_metodos.py`
   (Friedman e Nemenyi, NAB e UCR separados) e `selecionar_finalistas.py`
   (NAB-24). Depois vem `construir_base_conhecimento.py`, que gera
   `data/base_conhecimento/` (NAB-24 + NAB extra + UCR válidas). Ela
   alimenta `validar_recomendador.py` e `recomendar.py`.
   `treinar_meta_aprendiz.py` lê `vencedores.csv` e `meta_features*.csv`.
2. **Onde está o LOSO:**
   - `validar_recomendador.avaliar`: laço externo
     (`treino = todas exceto t`) e laço interno (vizinhos de `a` excluem só
     o próprio `a`);
   - `validar_recomendador.config_final`: o mesmo laço interno, sobre a
     base inteira;
   - `treinar_meta_aprendiz.validar_loso`: `sklearn.LeaveOneOut`.
   Os baselines (ranking global, vencedor frequente, pool da Fase C e
   classificador HGB) usam só `treino`; corrigindo `treino`, eles se
   corrigem automaticamente.
3. **Grupos no UCR:** o nome sem índice e sem prefixo DISTORTED/NOISE dá
   100 séries-base. Tirando também o sufixo numérico, ficam 46 famílias
   (InternalBleeding 28, ECG 17, resperation 17, Lab2Cmac011215EPG 14,
   CIMIS44AirTemperature 13...).
4. **Grupos no NAB (52 séries):** há pares que medem a mesma entidade:
   `exchange-{2,3,4}_{cpc,cpm}_results` (mesma bolsa),
   `speed_6005`/`occupancy_6005` e `speed_t4013`/`occupancy_t4013`
   (mesmo sensor de tráfego), `rogue_agent_key_hold`/`_updown` (mesmo
   experimento). As demais são de máquinas, sensores ou empresas
   diferentes.
5. **Meta-aprendiz:**
   - usa `taxa_anomalia_rotulada` como feature. Ela vem dos rótulos, então
     é vazamento (pendência 2 do README);
   - combina NAB-24 + UCR (não usa o NAB extra).
6. Os arquivos `RESULTADOS.md` de `comparacao_estatistica/` e
   `meta_aprendiz/` são escritos à mão (nenhum script os gera), então
   precisam ser reescritos com os números novos.
7. `validar_recomendador.py` trunca a utilidade em [−100, 100]. Isso
   continua valendo: o pior score novo é ≈ −370.

## 3. Plano proposto (aguardando confirmação)

Ver a resposta ao Gabriel em 08/10/2026. Resumo:

- **P1.** `src/grupos_series.py`: `grupo_da_serie(slug, origem, nivel)`
  com níveis `serie`, `base` e `familia`, mais testes.
- **P2.** `validar_recomendador.py`: validação por grupo nos laços
  externo e interno e em `config_final`; CLI `--agrupamento`.
- **P3.** `treinar_meta_aprendiz.py`: `LeaveOneGroupOut` e remoção de
  `taxa_anomalia_rotulada`.
- **P4.** Re-execução na ordem de dependência, mais um diagnóstico
  LOSO × LOGO sobre os mesmos dados.
- **P5.** Reescrever os `RESULTADOS.md`, o README e este registro.

## 4. Decisões confirmadas (08/10/2026: "pode fazer o que você recomenda")

1. **Agrupamento principal: `base`** (variantes DISTORTED/NOISE/original
   da mesma série juntas). `familia` entra como análise de sensibilidade e
   `serie` (o LOSO antigo) como diagnóstico de inflação.
2. **Remover `taxa_anomalia_rotulada`** do meta-aprendiz (vazamento).
3. **Meta-aprendiz treinado e avaliado só nas séries informativas** de
   cada forma (melhor método com score > 0). O NAB extra continua fora do
   meta-aprendiz, porque não tem meta-características calculadas.

## 5. Código (P1 a P3)

### P1. `src/grupos_series.py` (novo)

- `grupo_da_serie(slug, origem, nivel)` com os níveis `serie`, `base` e
  `familia`. O identificador é prefixado pela origem, então NAB e UCR
  nunca colidem.
- **UCR `base`:** remove `^\d+_` e o prefixo `DISTORTED`/`NOISE`, o que dá
  100 grupos. Ex.: `001_DISTORTED1sddb40`, `093_NOISE1sddb40` e
  `1sddb40` → `UCR:1sddb40`.
- **UCR `familia`:** aplica primeiro uma lista explícita de prefixos
  (`PREFIXOS_FAMILIA_UCR`: Tkeep*MARS, CHARIS*, ltstdbs30791*,
  mit1*longtermecg, s20101m*, qtdbSel*, tilt*, gait*), conferida contra os
  100 nomes-base. Senão, remove os dígitos das pontas. Resultado: **28
  famílias**. As maiores são InternalBleeding 28, ECG 17, mitlongtermecg
  17, resperation 17, gait 14, tilt 14 e Lab2Cmac011215EPG 14.
- **NAB `base`:** agrupa `exchange-N` cpc/cpm, `speed_X`/`occupancy_X` e
  `rogue_agent_key_hold`/`updown`. As 52 séries viram **46 grupos**. No
  NAB, `familia` é igual a `base`.
- 9 testes em `tests/test_grupos_series.py`, incluindo a contagem nas
  bases reais (100 grupos UCR, 46 NAB).

### P2. `validar_recomendador.py`

- Novas funções `grupos_da_base` e
  `vizinhos_fora_do_grupo(ordem, indices, g, grupo)`.
- Laço externo: `treino = elegíveis & (g != g[t])`, ou seja, sai o grupo
  inteiro da série avaliada.
- Laço interno (escolha de k e peso) e `config_final`: os vizinhos de cada
  série excluem o grupo dela.
- Os baselines usam o mesmo `treino`, então foram corrigidos junto.
- CLI `--agrupamento {base,familia,serie}`, com padrão `base`. A saída vai
  para `results/recomendador/base_<b>/` (`base`) ou
  `base_<b>_grupo_<a>/` (outros níveis).
- `config_por_fold.csv` ganhou `grupo` e `n_treino`; `config_final.json`
  ganhou `agrupamento` e `n_grupos_base`.
- 4 testes novos em `tests/test_validar_recomendador.py`, com uma base
  sintética de séries "gêmeas". Um deles mostra o mecanismo do vazamento:
  com `serie`, o Spearman do kNN sai maior que com `base`.

### P3. `treinar_meta_aprendiz.py`

- Feature `taxa_anomalia_rotulada` removida.
- `montar_dataset(..., so_informativas=True)`: só séries com
  `score_vencedor > 0` na forma.
- `validar_loso` foi substituída por `validar_por_grupo` (sklearn
  `LeaveOneGroupOut`). Ela também devolve a previsão "classe majoritária
  do treino do fold" para dar escala.
- `resumo.json` ganhou `validacao`, `n_grupos`, `n_series_nab/ucr`,
  `acuracia`, `acuracia_maioria` e `classe_mais_frequente`. Novo arquivo
  `previsoes.csv`. CLI `--agrupamento` e `--saida`.
- Testes atualizados, mais 2 novos: descarte de séries não informativas e
  gêmeas nunca juntas entre treino e teste.

`pytest`: **228 testes passando**.

## 6. Execução

### Passo 1. Comparação estatística (Friedman + Nemenyi)

Comandos:
```
python comparar_metodos.py
python comparar_metodos.py --nab-scores results/etapa1_ucr/nab_scores_validas.csv \
    --saida results/etapa1_ucr/comparacao_estatistica
```

O Friedman é significativo nas 6 combinações (base × forma). Estatística
χ²: NAB 157 → 73 (rígido), 201 → 172 (adaptativo), 128 → 149 (fuzzy);
UCR (agora 250 séries) 1.547 → 1.368, 2.090 → 1.324, 1.510 → 1.576.

Cinco primeiros por rank médio (antes → depois):

| base | forma | antes | depois |
|---|---|---|---|
| NAB | rígido | grubbs, zscore, gmm, arima, knn | zscore, grubbs, mahalanobis, knn, autoencoder |
| NAB | adaptativo | svm, grubbs, zscore, regressao, iqr | pca, svm, mahalanobis, grubbs, zscore |
| NAB | fuzzy | iqr, cblof, knn, grubbs, zscore | cusum, mahalanobis, autoencoder, iqr, pca |
| UCR | rígido | grubbs, zscore, cblof, arima, gmm | autoencoder, mahalanobis, pca, grubbs, isolation_forest |
| UCR | adaptativo | iqr, media_movel, svm, kmeans, arima | cusum, svm, iqr, regressao, grubbs |
| UCR | fuzzy | iqr, cblof, knn, arima, media_movel | cusum, iqr, regressao, mahalanobis, zscore |

Leitura: com a pontuação por ponto, ganhavam os métodos que **marcam pouco**
(grubbs e zscore, de corte teórico fixo, e iqr no fuzzy), porque cada
ponto marcado custava ≈ −0,11. Com alarmes, sobem métodos que detectam de
fato (mahalanobis, autoencoder, pca, cusum), e **NAB e UCR passam a
concordar** no rígido e no fuzzy. A conclusão anterior do README ("grubbs
e zscore lideram no rígido, iqr domina no fuzzy") deixa de valer.

### Passo 2. Seleção de finalistas (NAB-24)

Comando: `python selecionar_finalistas.py` (parâmetros padrão).

- Forma escolhida por método: igual à anterior, exceto `cusum` e `iqr`,
  que passaram de adaptativo para fuzzy.
- Eliminados como inferiores: antes 8 (media_movel, mahalanobis, iqr,
  regressao, histogram, autoencoder, pca, cusum); agora 2 (iqr,
  media_movel). Sobram 18 candidatos.
- **Pool final (k=6)**: antes, grubbs, regressao, isolation_forest,
  mahalanobis, kmeans, knn; **agora, grubbs, svm (adaptativo), zscore,
  autoencoder, lof, media_movel**. O cotovelo pela regra continua em k=8,
  com cobertura máxima alcançável de 92% (antes 96%).

### Passo 3. Base de conhecimento

Comando: `python construir_base_conhecimento.py`.

- 302 séries (52 NAB + 250 UCR), 241 informativas. Antes eram 299 séries
  e 68 informativas.
- Entraram as 3 séries *resperation2* que antes falhavam. Os perfis das
  299 séries antigas são **idênticos** (diferença máxima 0,0); só
  `desempenho.csv` mudou.

### Passo 4. Recomendador por similaridade

Cinco rodadas de `validar_recomendador.py`, cada uma com 6 a 9 min:

| comando | pasta de saída | papel |
|---|---|---|
| `--base informativas` | `base_informativas/` | principal (vizinhas só informativas) |
| `--base todas` | `base_todas/` | principal (configuração do README) |
| `--base todas --agrupamento familia` | `base_todas_grupo_familia/` | sensibilidade |
| `--base todas --agrupamento serie` | `base_todas_grupo_serie/` | diagnóstico (LOSO antigo) |
| `--base informativas --agrupamento serie` | `base_informativas_grupo_serie/` | diagnóstico |

A primeira tentativa usou `/usr/bin/time` para medir o tempo. Ele não
existe neste bash, então o script não chegou a rodar; refiz medindo com
`date`.

**Mudança adicional, decidida durante a execução.** O Wilcoxon de
`testes_wilcoxon.csv` usa um par por série (302), mas as séries formam só
146 grupos independentes, então os p-valores ficam otimistas. Acrescentei
a `validar_recomendador.py`:
- `unidade_independente(agrupamento)`, que devolve `base`, ou `familia` na
  pasta de sensibilidade (nunca `serie`);
- `grupo_por_serie(...)`;
- o parâmetro `grupo_de` em `testes_pareados`, que tira a média das
  diferenças dentro de cada grupo antes do teste.

A saída nova é `testes_wilcoxon_por_grupo.csv`. Ela foi aplicada às 5
pastas com `--so-resumo`, sem refazer a validação. 2 testes novos.

Resultados (recorte "todas", 302 séries):

| validação | regret@1 kNN | regret@1 baselines | regret@6 kNN | Spearman kNN | Spearman baselines |
|---|---|---|---|---|---|
| `serie` (LOSO antigo) | 34,4 | 41,7 (melhor) | 7,4 | 0,65 | 0,49 (melhor) |
| **`base`** | **38,3** | 48,6–50,3 | 9,4 | **0,61** | 0,36–0,49 |
| `familia` | 55,9 | 49,1–66,3 | 15,1 | 0,45 | 0,31–0,49 |

Configuração final (`base_todas/config_final.json`, usada pelo
`recomendar.py`): k = 15, peso por distância, 146 grupos.

Wilcoxon com 1 par por grupo:
- **`base` (146 grupos):** o kNN é melhor que todos os 4 baselines em
  regret@1 (p entre 0,0006 e 0,0244) e em Spearman (p < 10⁻⁴). Em regret@6
  não há diferença (p entre 0,185 e 0,897).
- **`familia` (74 grupos):** o kNN é **pior** que ranking global,
  vencedor frequente e pool da Fase C em regret@1 (p entre 0,0036 e
  0,0058); empata com o HGB em regret@1 (p = 0,13); em Spearman empata
  com todos, exceto o HGB, que ele supera (p = 0,002).

Leitura:
1. Com a validação correta, o recomendador **continua superando** os
   baselines no top-1 e na ordem completa. A inflação do LOSO era moderada
   (Spearman 0,65 → 0,61; regret@1 34,4 → 38,3).
2. **Limitação nova e importante:** a vantagem depende de existir na base
   uma série da mesma família. Para um tipo de sinal inédito, o
   recomendador é pior que simplesmente usar o ranking global.
3. Os regrets não são comparáveis com os de 30/09, porque a pontuação
   mudou.

### Passo 5. Meta-aprendiz

Comandos:
```
python treinar_meta_aprendiz.py
python treinar_meta_aprendiz.py --agrupamento serie --saida results/meta_aprendiz/diagnostico_loso
```

| forma | séries (NAB+UCR) | grupos | acurácia LOGO | classe majoritária | LOSO (diag.) | antigo |
|---|---|---|---|---|---|---|
| rígido | 211 (24+187) | 109 | 33,2% | 23,2% (mahalanobis) | 44,5% | 69,4% |
| adaptativo | 120 (23+97) | 70 | 40,8% | 30,0% (cusum) | 50,8% | 73,1% |
| fuzzy | 101 (23+78) | 63 | 45,5% | 53,5% (cusum) | 51,5% | 78,6% |

- As features mais importantes são `acf1`, `ruido_desvio_padrao`,
  `adf_estatistica` e `n_observacoes`; `origem_ucr` tem importância 0.
- No fuzzy, o modelo é **pior que a classe majoritária**.
- O LOSO infla ~10 pontos sozinho. O resto da queda em relação ao antigo
  vem da remoção da feature vazada e do novo rótulo; esses dois efeitos
  não foram separados.

### Passo 6. Documentação

- `results/etapa1/comparacao_estatistica/RESULTADOS.md`,
  `results/etapa1_ucr/comparacao_estatistica/RESULTADOS.md` e
  `results/meta_aprendiz/RESULTADOS.md` reescritos. Os números foram
  extraídos dos arquivos de saída por script, não digitados à mão.
- README: seções da Fase C, da seleção de finalistas, da Fase C do UCR, do
  recomendador e do meta-aprendiz, e os itens 1 a 3 dos próximos passos.
  Na revisão, corrigi números que eu tinha escrito errado na primeira
  versão da tabela do README (intervalos dos baselines e dois p-valores).

## 7. Conclusões para a monografia

1. **A pontuação por ponto distorcia o ranking dos métodos**, favorecendo
   os que marcam pouco (grubbs, zscore, iqr). Com alarmes, NAB e UCR
   concordam nos líderes (mahalanobis, autoencoder e pca no rígido; cusum
   no fuzzy).
2. **O recomendador por similaridade é a abordagem principal.** Sob
   validação por grupo, ele supera todos os baselines em regret@1 e
   Spearman e empata em regret@6.
3. **Ele não generaliza para tipos de sinal inéditos** (`familia`). Isso
   precisa aparecer como limitação.
4. **O meta-aprendiz por classificação é fraco** (no fuzzy, abaixo da
   classe majoritária) e deve ser apresentado como contraste.
5. As estatísticas que tratam as 250 séries do UCR como independentes
   (Friedman da Fase C, Wilcoxon por série) são otimistas. Nas
   comparações do recomendador, use os testes por grupo.

## 8. Pendências

- O Friedman da Fase C no UCR continua tratando as séries como
  independentes. A ordem dos ranks não muda, mas os p-valores são
  otimistas. Um Friedman sobre médias por grupo seria a versão correta;
  ainda não foi feito.
- O meta-aprendiz não usa o NAB extra (falta calcular as
  meta-características).
- `selecionar_finalistas.py` continua só no NAB-24, como antes.
- Os números do resumo do topo do README ("Resumo: onde estamos") e da
  seção "Relação com o TCC" ainda citam o estado antigo em alguns pontos;
  revisar junto com a escrita da monografia.


---

## 9. Fechamento técnico (passo 2, 08/10/2026)

Decisões confirmadas pelo Gabriel: o recomendador por similaridade é a
abordagem principal e o classificador é o contraste; a sequência é
fechar a parte técnica, deixar o recomendador funcionando, criar a
interface gráfica e escrever a monografia.

### 9.1 Friedman por grupo (`comparar_metodos.py`)

- Funções novas:
  - `agregar_por_grupo(matriz, origem, agrupamento)`: média do score de
    cada método entre as séries do mesmo grupo;
  - `origem_das_series(nab_scores)`: UCR se `categoria == "ucr"`, NAB nos
    demais casos.
- CLI `--agrupamento {base,serie}`, padrão `base`. `friedman_resumo.json`
  ganhou `agrupamento` e `n_blocos`; o diagrama mostra `n_blocos`.
- 3 testes novos em `tests/test_comparacao_estatistica.py`.
- Resultado: NAB-24 → 21 blocos (χ² 67,7 / 162,4 / 146,5); UCR → 100
  blocos (χ² 617 / 702 / 817, cerca de metade dos valores por série).
  Continua significativo em tudo, e **a ordem dos líderes não muda**. No
  UCR rígido, mahalanobis (5,15) e autoencoder (5,16) trocam de posição,
  praticamente empatados. `RESULTADOS.md` das duas bases e o README foram
  reescritos com os números por grupo.
- Não alterado: o Friedman interno de `selecionar_finalistas.py` (NAB-24,
  só 3 pares agrupáveis) continua por série.

### 9.2 `CLAUDE.md`

A seção de estado foi reescrita. Antes dizia que a Fase C e o
meta-aprendiz estavam pendentes e que o UCR não fora decidido. Agora
registra a pontuação por alarmes, a validação por grupo, as Fases C e D
concluídas, o recomendador como abordagem principal, o roteiro combinado
e o aviso de que as detecções do NAB-24 não se reproduzem nesta máquina.

### 9.3 Recomendador de ponta a ponta (`recomendar.py`)

Testado numa série do NAB (`realTweets__Twitter_volume_KO`) e numa do UCR
(`001_DISTORTED1sddb40`): roda com a base de 302 séries, k = 15 e peso
por distância.

Dois problemas encontrados:

1. **Série que já está na base "recomenda a si mesma".** Com peso por
   distância (`1/(d + 10⁻⁶)`), a própria série (d = 0) pesa um milhão de
   vezes mais que as outras, e a lista vira o ranking dela própria (ranks
   exatamente 1, 2, 3...). As variantes DISTORTED/NOISE também dominam.
   Para uma série realmente nova isso não acontece. **Fica para o plano da
   interface:** detectar distância ≈ 0 (série já presente) e oferecer a
   opção de excluir a série e o grupo dela, como na validação.
2. **Regressão minha: perda de `tempo_deteccao_s` na repontuação de
   08/10.** `repontuar_etapa1_nab.py` e a retomada do `run_etapa1_ucr.py`
   não repassavam o tempo de detecção. O rígido e o adaptativo do NAB-24 e
   do NAB extra ficaram 100% sem tempo; o UCR já estava 96% sem tempo
   desde a retomada de setembro e ficou 100%. Os scores não foram
   afetados; o filtro de custo da seleção de finalistas e a coluna de
   tempo do recomendador, sim.
   - **Código:** `run_etapa1.carregar_tempos` e
     `run_etapa1.preencher_tempos`. O `repontuar_etapa1_nab.py` (opção
     `--tempos-de`, cujo padrão é o `nab_scores.csv` existente) e a
     retomada do `run_etapa1_ucr.py` passaram a preservar os tempos já
     medidos. 3 testes novos.
   - **Dados:** tempos restaurados a partir do commit `c095ba0` (anterior
     à repontuação), preenchendo só os vazios. NAB-24: 912 → 0 linhas sem
     tempo; NAB extra: 1.064 → 0; UCR: 14.250 → 13.623 (os 96% de
     setembro são irrecuperáveis sem re-rodar detectores).
   - Verificação: fora a coluna de tempo, os três `nab_scores.csv` são
     idênticos ao commit, valor a valor. Na primeira tentativa, a releitura
     com o parser padrão do pandas mudava o último dígito de alguns floats
     (ex.: `...8957` → `...896`); refiz com
     `float_precision="round_trip"`. O `nab_scores_validas.csv` passou a
     ser cópia byte a byte do `nab_scores.csv` (a versão anterior tinha o
     mesmo arredondamento).
   - Refeitos: `selecionar_finalistas.py` (resumo idêntico, pool igual; só
     a tabela do filtro de custo ganhou os tempos) e
     `construir_base_conhecimento.py` (scores idênticos; tempos sem valor
     16.226 → 13.623). A validação do recomendador não usa tempo, então os
     resultados da seção 6 continuam valendo.

`pytest`: 236 testes passando.

### 9.4 Congelamento

Tag `resultados-v1` no commit final deste passo. Todo número da monografia
deve apontar para essa versão.


---

## 10. Interface gráfica do recomendador (09/10/2026)

Pedido: "minimalista, design semelhante ao Cursor/Apple, coisa clean, com
minha marca gm". Como o Gabriel disse "pode seguir", adotei as opções que
eu tinha recomendado: página no navegador, recomendação mais a execução do
método escolhido.

### Decisões

- **Sem dependências novas.** No ambiente não havia Flask, FastAPI nem
  Streamlit. O servidor usa só `http.server` (biblioteca padrão) e a
  página é HTML/CSS/JS próprio, sem CDN, para funcionar offline na defesa
  e dar controle total do visual. Ele escuta só em `127.0.0.1`.
- **O CSV é lido no navegador**, que envia os valores como JSON. Isso evita
  o upload multipart, cujo módulo `cgi` saiu do Python 3.13.
- **Visual:** tipografia do sistema (SF/Segoe), muito espaço em branco,
  bordas de 1 px, raio de 14 px, um único azul de destaque e um vermelho só
  para os alarmes. Tema claro e escuro automático
  (`prefers-color-scheme`). Monograma **gm** no topo, no favicon
  (`interface/gm.svg`) e no rodapé.
- **Série nova:** o segmento de ajuste segue `comprimento_ajuste(n, 0,15)`
  (protocolo do NAB), porque não há corte de treino conhecido.
  `contamination = 0,01`, `svm_max_treino = 5000` e `frac_refratario =
  0,01`, os mesmos valores da Etapa 1.
- **Série já presente na base** (problema da seção 9.3): se a distância
  até a série mais próxima é < 10⁻⁶ no espaço do recomendador, a interface
  avisa e oferece um interruptor para excluir a série e o grupo dela.

### Arquivos

- `src/servico_recomendacao.py`: `ServicoRecomendacao.recomendar`
  (perfil, 19 métodos, vizinhos, aviso de série já na base) e
  `.detectar` (um método numa forma, com alarmes); também
  `validar_valores` (mínimo de 50 pontos, série não constante) e
  `reduzir_para_grafico` (min/max por bloco, até 4.000 pontos).
- `app_recomendador.py`: servidor e API (`/api/info`, `/api/exemplo`,
  `/api/recomendar`, `/api/detectar`), com limite de 64 MB por envio e
  proteção contra acesso fora de `interface/`.
- `interface/index.html`, `app.css`, `app.js`, `gm.svg`. O gráfico é
  desenhado em canvas com min/max por coluna de pixel (aguenta séries de
  centenas de milhares de pontos). Link direto pela URL:
  `?exemplo=…&excluir=1&metodo=…&forma=…`.
- `tests/test_servico_recomendacao.py`: 9 testes (validação de entrada,
  redução do gráfico, recomendação de série nova, aviso e exclusão de
  série da base, detecção nas 3 formas, entradas inválidas, servidor
  ponta a ponta incluindo tentativa de sair da pasta).

### Verificação

- API testada com `curl`: tipos MIME corretos; `/../README.md` e
  `/..%2fREADME.md` devolvem 404; série com 2 pontos devolve mensagem
  clara.
- A extensão do Chrome não estava conectada, então a verificação visual
  foi feita com capturas do Chrome em modo headless (salvas em
  `docs/interface/`).
- A primeira captura mostrou que a linha "coluna" vazia e o aviso de série
  na base apareciam na tela inicial, porque o `display: flex` do CSS
  anulava o atributo `hidden`. Corrigi com `[hidden] { display: none
  !important; }`. Também encurtei o cabeçalho "Quase ótimo nos vizinhos",
  que quebrava em duas linhas, movendo a explicação para a dica do mouse.
- Exemplo NAB (`Twitter_volume_KO`, excluindo a própria série): 1º
  Mahalanobis (rígido), que gera 2 alarmes em 0,5 s. Exemplo UCR
  (`001_DISTORTED1sddb40`, excluindo as variantes): 1º Autoencoder
  (rígido). Os scores medianos dos vizinhos são negativos, e a interface
  mostra isso sem esconder.

`pytest`: 245 testes passando.


## 11. Refinamento visual da interface (11/10/2026)

Pedido: "deixar mais bonito, umas animações… nada chamativo, tudo mais
clean", bem organizado no computador e no celular. Foram aplicados os 5
itens planejados. Princípios seguidos: animações de 150 a 420 ms com a
curva `cubic-bezier(0.2, 0.8, 0.2, 1)`, sempre com uma função (mostrar de
onde algo veio ou o que mudou), sem bibliotecas (continua offline). Com
"reduzir movimento" ativado no sistema, tudo aparece sem animação.

### O que mudou (`interface/index.html`, `app.css`, `app.js`, reescritos)

1. **Gráfico.**
   - A linha se desenha da esquerda para a direita em 750 ms.
   - O segmento de ajuste aparece com fade.
   - Os alarmes surgem um a um (até 40 ms entre eles), com um leve excesso
     de escala e um pulso que se expande e some.
   - Ao trocar de método, os alarmes antigos somem em 200 ms antes dos
     novos aparecerem.
   - Uma mira (linha vertical, ponto e etiqueta de índice e valor)
     acompanha o mouse ou o dedo.
   - Desempenho: o traçado min/max por pixel é calculado uma vez por série
     ou tamanho e reaproveitado em cada quadro; o laço de animação para
     sozinho quando nada se move.
2. **Lista.**
   - Os itens entram em cascata (32 ms entre eles).
   - As barras crescem do zero até o valor, e os percentuais e scores
     contam junto.
   - O destaque azul desliza até o método ativo.
   - Enquanto calcula, aparecem linhas de esqueleto.
3. **Entrada e transições.**
   - O título, o texto e o cartão sobem com fade, em sequência.
   - Os painéis surgem com a mesma animação ao aparecer.
   - A área de soltar ganha um ícone de envio, que sobe ao passar o mouse
     e flutua ao arrastar um arquivo.
   - Os erros viram avisos flutuantes que somem em 6 s.
4. **Identidade e detalhes.**
   - Uma pequena série desenhada uma única vez (não em loop) acima do
     título, com o "alarme" vermelho no pico.
   - O cabeçalho ganha sombra só ao rolar a página.
   - Botões e linhas encolhem levemente ao clicar.
   - A troca de tema tem transição de cor.
5. **Modo apresentação.**
   - Botão "Apresentar" no topo, ou a tecla P; Esc sai.
   - Esconde a abertura, a entrada e o rodapé, e aumenta o gráfico
     (380 px) e a lista.
   - As setas ↑/↓ trocam de método e o rodam na hora; as setas também
     funcionam fora do modo apresentação.
   - Link direto com `&apresentar=1`.

**Celular (até 640 px):**
- os campos ficam empilhados;
- cada método ocupa duas linhas (nome e score em cima, barra e
  percentual embaixo);
- o gráfico tem 200 px de altura;
- os alvos de toque têm pelo menos 44 px;
- respeita as margens seguras do iPhone;
- "Clique" vira "Toque", e a dica de teclado some em telas de toque;
- o botão "Apresentar" é escondido.

### Verificação

- `node --check interface/app.js`: sintaxe ok. `pytest`: 245 testes
  passando (a lógica em Python não mudou).
- Capturas com o Chrome sem janela, em duas armadilhas encontradas:
  1. A captura animada pegava o meio da animação (alarmes ainda
     invisíveis). Com `--force-prefers-reduced-motion` (estado final), os
     alarmes aparecem corretamente.
  2. O Chrome sem janela não aceita viewport menor que 490 px, então a
     primeira captura "de celular" (390 px) parecia cortada. A 390 px
     reais (dentro de um iframe) a página cabe perfeitamente; o fluxo
     completo de celular foi verificado a 490 px, que já usa o layout de
     celular.
- Defeito real encontrado e corrigido: a série decorativa da abertura
  cruzava o título como um sublinhado torto. Ela foi movida para uma
  faixa de 26 px acima do título.
- Não verificado: a sensação das animações em movimento (as capturas são
  estáticas) e o uso em um celular de verdade. Isso precisa de teste
  manual do Gabriel.
