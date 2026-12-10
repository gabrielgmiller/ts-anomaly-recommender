# Contexto do projeto para o Claude Code

TCC-II de Gabriel Miller (Engenharia da Computação, UFOP) — recomendador de
método de detecção de anomalias em séries temporais. Este repositório é só
o código e os dados processados necessários pra rodar o pipeline; a
monografia (LaTeX/Overleaf), o diário de execução e as fontes brutas
(NAB completo, UCR Anomaly Archive) vivem num outro computador, fora
deste repo. Leia `README.md` primeiro — ele descreve a arquitetura e o
estado atual dos 19 métodos e das 3 formas de limiarização em detalhe;
este arquivo cobre só o que o README não cobre.

## Regra mais importante

**Antes de escrever ou rodar qualquer código, apresente o plano (o que vai
mudar, por quê, o que vai ser testado) e espere confirmação explícita do
Gabriel.** Não execute mudanças de pipeline (novo método, nova métrica,
novo loader de dados, alteração em `src/`) sem esse aval. Isso vale mesmo
que o pedido pareça pequeno — decisões de metodologia aqui têm efeito
direto no que vai pra monografia.

## Como rodar

```
python -m venv .venv && source .venv/bin/activate  # ou .venv\Scripts\activate no Windows
pip install -r requirements-dev.txt
pytest                      # suíte completa
python run_etapa1.py        # roda os 19 métodos × 24 séries do NAB, salva em results/etapa1/
```

## Separação ajuste/teste (importante entender antes de mexer em qualquer método)

Cada método que estima algo dos dados calibra exclusivamente sobre um
segmento inicial (`n_ajuste`, formula em `src/particao_ajuste.py`,
`train_fraction=0.15` por padrão) — nunca sobre a série inteira nem
usando rótulos de teste. Essa janela coincide de propósito com o período
de *probation* do NAB Score. Z-Score, CUSUM, Grubbs (corte teórico fixo)
e a média móvel (já causal) são as exceções — não usam essa partição.
Ver `src/thresholding.py` pras 3 formas de limiarização (rígido,
adaptativo/MAD, fuzzy), que são um eixo independente do método de
detecção.

## Estado atual / decisões em aberto (resumo — o diário completo está no
outro computador, em `Texto/diario_execucao_tcc2.md`)

Atualizado em 08/10/2026. Os registros detalhados deste computador estão
em `docs/registro_alarmes_2026-10-07.md` e
`docs/registro_fases_cd_2026-10-08.md`; ainda precisam ser copiados para
o diário do outro computador.

- **Etapa 1 concluída e repontuada** em NAB-24, NAB extra (28) e UCR (250,
  integração completa decidida em 20/09). Pontuação atual: decisões por
  ponto convertidas em **alarmes esparsos** (`src/alarmes.py`,
  `frac_refratario = 0,01`, decisão fixada); no UCR, janela de 10% de n e
  probation = `fim_treino`. 241/302 séries informativas.
- **Detecções do NAB-24 não são reprodutíveis bit a bit nesta máquina**
  (geradas noutro ambiente). Para mudar só a pontuação, usar
  `repontuar_etapa1_nab.py` (NAB) ou `run_etapa1_ucr.py`, que retoma do
  salvo (UCR), sem re-rodar detectores.
- **Validação por grupo:** séries não independentes (variantes
  DISTORTED/NOISE/original do UCR; mesma entidade no NAB) são agrupadas
  por `src/grupos_series.py`. Friedman, recomendador e meta-aprendiz usam
  grupos `base` por padrão. Não voltar para leave-one-series-out.
- **Fase C concluída** (Friedman + Nemenyi por grupo, seleção de
  finalistas).
- **Fase D concluída.** O recomendador por similaridade
  (`src/recomendador.py`, `validar_recomendador.py`, `recomendar.py`) é a
  **abordagem principal**; o classificador (`treinar_meta_aprendiz.py`) é
  contraste (decisão do Gabriel em 08/10/2026).
- **Interface gráfica pronta** (09/10/2026): `python app_recomendador.py`
  (`src/servico_recomendacao.py` + `interface/`, só biblioteca padrão,
  offline, marca gm). Ver a seção no README.
- **Interface, 09/12/2026:** recurso ao ranking global (τ fixo, de
  `calibrar_recurso_global.py` → `results/recomendador/base_todas/recurso_global.json`,
  q = 0,50, τ = 0,3725), chave "ver por vizinhos mesmo assim", mapa radial
  de distâncias, tela inicial nova e lançador `lancador/` (exe na pasta
  `TCC/`). Detalhes na seção da interface do README. Nada disso altera
  resultados da monografia, mas a seção "Interface de demonstração" e a
  figura dela ainda não citam o recurso nem o mapa.
- **Próximo passo combinado:** escrever a monografia. Não buscar novas
  bases nem métodos; resultados congelados na tag `resultados-v1` (a
  interface veio depois e não altera nenhum resultado).
- Repositório git iniciado em 19/09/2026; `Fontes/` (datasets brutos, PDFs)
  não está e não deve entrar aqui — só código e dados já processados.
