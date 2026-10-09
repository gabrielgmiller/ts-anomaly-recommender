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
