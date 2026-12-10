"""Calibra, sobre a base inteira, o recurso ao ranking global usado pela
interface (`src/servico_recomendacao.py`).

Regra (monografia, seção "Recurso ao ranking global"; mesma do laço interno
de `analises_extras.py`): se a distância da série nova ao vizinho mais
próximo, no perfil padronizado, exceder tau, ela recebe o ranking global em
vez da recomendação por vizinhos. tau = quantil q das distâncias de cada
série da base ao seu vizinho mais próximo fora do próprio grupo; q vem da
grade QUANTIS (ou "nunca") e é escolhido pelo menor regret@1 médio
(desempate regret@6), com o ranking global de cada série calculado sem o
seu grupo. É o análogo de `validar_recomendador.config_final` para (k, peso):
a validação já foi feita por fold em `analises_extras.py`; aqui só se fixa o
valor usado em produção. k e peso vêm de `config_final.json`.

Uso:
    python calibrar_recurso_global.py
Saída: results/recomendador/base_todas/recurso_global.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

import validar_recomendador as vr
from analises_extras import QUANTIS
from recomendar import carregar_recomendador

SAIDA = Path("results/recomendador/base_todas/recurso_global.json")


def main() -> None:
    rec = carregar_recomendador()
    base = rec.base
    n, n_met = len(base), len(base.metodos)
    g = vr.grupos_da_base(base, "base")
    S, R = base.scores.to_numpy(), base.ranks.to_numpy()
    U = np.clip(S, vr.PISO, vr.TETO)
    todos = np.arange(n)
    j_k = vr.K_GRADE.index(rec.k_vizinhos)

    # mesmo espaço z do recomendador em produção (escala ajustada na base inteira)
    D = cdist(rec._z, rec._z)
    soma_R = R.sum(axis=0)
    dnn = np.empty(n)
    reg_rec = np.empty((n, 2))   # regret@1, regret@6
    reg_glob = np.empty((n, 2))
    for a in range(n):
        ov = vr.vizinhos_fora_do_grupo(np.argsort(D[a], kind="stable"), todos, g, g[a])
        dnn[a] = D[a, ov[0]]
        reg = vr.metricas_ordens(a, vr.ordens_knn(D[a, ov], ov, R, rec.peso, n_met), S, U, n_met,
                                 False)["regret"][j_k]
        reg_rec[a] = [reg[0], reg[vr.K_ALVO - 1]]
        do_grupo = g == g[a]
        rg = (soma_R - R[do_grupo].sum(axis=0)) / (n - do_grupo.sum())
        reg = vr.metricas_ordens(a, vr.ordem_por_chave(rg, n_met)[None, :], S, U, n_met, False)["regret"][0]
        reg_glob[a] = [reg[0], reg[vr.K_ALVO - 1]]

    grade = []
    for q in QUANTIS:
        usa = np.zeros(n, bool) if q is None else dnn > np.quantile(dnn, q)
        r = np.where(usa[:, None], reg_glob, reg_rec)
        grade.append({"q": q, "regret@1": float(r[:, 0].mean()), "regret@6": float(r[:, 1].mean()),
                      "frac_usou_global": float(usa.mean())})
    melhor = min(grade, key=lambda c: (c["regret@1"], c["regret@6"]))
    q = melhor["q"]
    resultado = {
        "q": q,
        "tau": None if q is None else float(np.quantile(dnn, q)),
        "k_vizinhos": rec.k_vizinhos,
        "peso": rec.peso,
        "agrupamento": "base",
        "n_series_base": n,
        "grade": grade,
    }
    SAIDA.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    for c in grade:
        print(f"q={c['q']}: regret@1={c['regret@1']:.2f} regret@6={c['regret@6']:.2f} "
              f"usou_global={c['frac_usou_global']:.0%}")
    print(f"escolhido q={q}, tau={resultado['tau']} -> {SAIDA}")


if __name__ == "__main__":
    main()
