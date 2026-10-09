"""Grupos de séries que não podem ficar separadas entre treino e teste.

A validação leave-one-series-out (LOSO) supõe séries independentes. Não é o
caso aqui:

- **UCR:** as 250 séries vêm de só 100 séries-base. `DISTORTED1sddb40`,
  `NOISE1sddb40` e `1sddb40` são a mesma série com distorção ou ruído
  acrescentado (Wu & Keogh, PDF em `data/ucr_anomaly_archive/`). Com LOSO,
  ao avaliar uma delas as outras ficam no treino, e um recomendador por
  similaridade "acha a gêmea".
- **NAB:** alguns pares medem a mesma entidade: `exchange-N` cpc/cpm (mesma
  bolsa), `speed_X`/`occupancy_X` (mesmo sensor de tráfego) e
  `rogue_agent_key_hold`/`_updown` (mesmo experimento).

`grupo_da_serie` devolve o identificador do grupo para a validação
leave-one-group-out (LOGO). Níveis:

- ``"serie"``   cada série é o próprio grupo (= LOSO, comportamento antigo);
- ``"base"``    variantes da mesma série-base juntas (UCR: sem índice e sem
                prefixo DISTORTED/NOISE; NAB: mesma entidade). **Padrão.**
- ``"familia"`` mais rigoroso, só no UCR: séries-base da mesma fonte juntas
                (sem dígitos nas pontas e com a lista `PREFIXOS_FAMILIA_UCR`,
                ex.: `InternalBleeding4` e `InternalBleeding16`). No NAB,
                igual a ``"base"``. Heurístico: serve de análise de
                sensibilidade, não de definição principal.

Nenhum rótulo é usado: só o nome da série.
"""

import re

NIVEIS = ("serie", "base", "familia")

_PREFIXO_UCR = re.compile(r"^\d+_(?:DISTORTED|NOISE)?")

# Séries-base da mesma fonte cujos nomes não diferem só por dígitos nas
# pontas (conferido na lista dos 100 nomes-base em 08/10/2026).
PREFIXOS_FAMILIA_UCR = {
    "Tkeep": "TkeepMARS",
    "CHARIS": "CHARIS",
    "ltstdbs30791": "ltstdbs30791",
    "mit1": "mitlongtermecg",
    "s20101m": "s20101m",
    "qtdbSel": "qtdbSel",
    "tilt": "tilt",
    "gait": "gait",
}

# NAB: (padrão sobre o nome sem a categoria, grupo).
_ENTIDADES_NAB = [
    (re.compile(r"^(exchange-\d+)_(?:cpc|cpm)_results$"), r"\1"),
    (re.compile(r"^(?:speed|occupancy)_(\w+)$"), r"sensor_\1"),
    (re.compile(r"^(rogue_agent_key)_(?:hold|updown)$"), r"\1"),
]


def base_ucr(slug: str) -> str:
    """`'001_DISTORTED1sddb40'` -> `'1sddb40'`."""
    return _PREFIXO_UCR.sub("", slug)


def familia_ucr(slug: str) -> str:
    base = base_ucr(slug)
    for prefixo, familia in PREFIXOS_FAMILIA_UCR.items():
        if base.startswith(prefixo):
            return familia
    return re.sub(r"^\d+|\d+$", "", base)


def entidade_nab(slug: str) -> str:
    """`'realAdExchange__exchange-2_cpm_results'` -> `'realAdExchange__exchange-2'`."""
    categoria, _, nome = slug.partition("__")
    for padrao, grupo in _ENTIDADES_NAB:
        if padrao.match(nome):
            return f"{categoria}__{padrao.sub(grupo, nome)}"
    return slug


def grupo_da_serie(slug: str, origem: str, nivel: str = "base") -> str:
    """Identificador do grupo de `slug` (prefixado pela origem)."""
    if nivel not in NIVEIS:
        raise ValueError(f"nivel deve ser um de {NIVEIS}, não {nivel!r}.")
    if origem not in ("NAB", "UCR"):
        raise ValueError(f"origem deve ser 'NAB' ou 'UCR', não {origem!r}.")
    if nivel == "serie":
        return f"{origem}:{slug}"
    if origem == "UCR":
        return f"UCR:{base_ucr(slug) if nivel == 'base' else familia_ucr(slug)}"
    return f"NAB:{entidade_nab(slug)}"


def grupos(slugs, origens, nivel: str = "base") -> list[str]:
    """Vetoriza `grupo_da_serie` (mesma ordem de `slugs`)."""
    return [grupo_da_serie(s, o, nivel) for s, o in zip(slugs, origens)]
