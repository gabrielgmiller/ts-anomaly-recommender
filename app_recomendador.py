"""Interface gráfica do recomendador (gm): servidor local + página em
`interface/`.

Só biblioteca padrão do Python (`http.server`): nada a instalar além do
`requirements.txt`, e nada vem da internet (funciona offline). Escuta
apenas em 127.0.0.1.

Uso:
    python app_recomendador.py                 # abre http://127.0.0.1:8765
    python app_recomendador.py --porta 9000 --sem-navegador

API (JSON):
    GET  /api/info                 base de conhecimento + exemplos disponíveis
    GET  /api/exemplo?nome=<slug>  valores de uma série de exemplo
    POST /api/recomendar           {"valores": [...], "excluir_mesma_serie": bool, "forcar_vizinhos": bool}
    POST /api/detectar             {"valores": [...], "metodo": str, "forma": str}
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

from recomendar import carregar_recomendador
from src.servico_recomendacao import ServicoRecomendacao

RAIZ = Path(__file__).resolve().parent
PASTA_INTERFACE = RAIZ / "interface"
LIMITE_CORPO = 64 * 1024 * 1024  # 64 MB

FONTES_EXEMPLOS = [
    ("NAB", RAIZ / "data/processed", "dataset_manifest.csv"),
    ("NAB", RAIZ / "data/processed_nab_extra", "dataset_manifest.csv"),
    ("UCR", RAIZ / "data/processed_ucr", "dataset_manifest_ucr.csv"),  # não versionado
]


def listar_exemplos() -> dict[str, dict]:
    exemplos = {}
    for origem, pasta, manifesto in FONTES_EXEMPLOS:
        caminho = pasta / manifesto
        if not caminho.is_file():
            continue
        for slug in pd.read_csv(caminho)["slug"]:
            arquivo = pasta / f"{slug}.csv"
            if arquivo.is_file():
                exemplos[slug] = {"origem": origem, "arquivo": arquivo}
    return exemplos


class Aplicacao:
    def __init__(self):
        arquivo_recurso = RAIZ / "results/recomendador/base_todas/recurso_global.json"
        recurso = json.loads(arquivo_recurso.read_text(encoding="utf-8")) if arquivo_recurso.exists() else None
        self.servico = ServicoRecomendacao(carregar_recomendador(), recurso)
        self.exemplos = listar_exemplos()

    def info(self) -> dict:
        return {
            "base": self.servico.resumo_base(),
            "exemplos": [{"nome": s, "origem": e["origem"]} for s, e in self.exemplos.items()],
        }

    def exemplo(self, nome: str) -> dict:
        if nome not in self.exemplos:
            raise ValueError(f"Exemplo desconhecido: {nome!r}.")
        valores = pd.read_csv(self.exemplos[nome]["arquivo"])["value"]
        return {"nome": nome, "valores": valores.astype(float).tolist()}


def criar_handler(app: Aplicacao):
    class Handler(BaseHTTPRequestHandler):
        server_version = "gm-recomendador/1.0"

        def log_message(self, formato, *args):  # silencioso
            pass

        def _json(self, status: int, corpo: dict) -> None:
            dados = json.dumps(corpo, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(dados)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(dados)

        def _estatico(self, rota: str) -> None:
            relativo = "index.html" if rota in ("", "/") else rota.lstrip("/")
            arquivo = (PASTA_INTERFACE / relativo).resolve()
            if PASTA_INTERFACE not in arquivo.parents or not arquivo.is_file():
                self.send_error(404)
                return
            dados = arquivo.read_bytes()
            tipo = mimetypes.guess_type(arquivo.name)[0] or "application/octet-stream"
            if tipo.startswith("text/") or tipo in ("application/javascript", "image/svg+xml"):
                tipo += "; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(dados)))
            self.end_headers()
            self.wfile.write(dados)

        def do_GET(self):  # noqa: N802
            url = urlparse(self.path)
            try:
                if url.path == "/api/info":
                    self._json(200, app.info())
                elif url.path == "/api/exemplo":
                    nome = parse_qs(url.query).get("nome", [""])[0]
                    self._json(200, app.exemplo(nome))
                else:
                    self._estatico(url.path)
            except ValueError as exc:
                self._json(400, {"erro": str(exc)})

        def do_POST(self):  # noqa: N802
            tamanho = int(self.headers.get("Content-Length", 0))
            if tamanho > LIMITE_CORPO:
                self._json(413, {"erro": "Série grande demais (limite de 64 MB)."})
                return
            try:
                corpo = json.loads(self.rfile.read(tamanho) or b"{}")
                if self.path == "/api/recomendar":
                    self._json(200, app.servico.recomendar(
                        corpo.get("valores", []), bool(corpo.get("excluir_mesma_serie", False)),
                        bool(corpo.get("forcar_vizinhos", False))))
                elif self.path == "/api/detectar":
                    self._json(200, app.servico.detectar(
                        corpo.get("valores", []), corpo.get("metodo", ""), corpo.get("forma", "")))
                else:
                    self._json(404, {"erro": "Rota desconhecida."})
            except (ValueError, KeyError) as exc:
                self._json(400, {"erro": str(exc)})
            except Exception as exc:  # noqa: BLE001 — mostrar o erro na interface
                self._json(500, {"erro": f"{type(exc).__name__}: {exc}"})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--porta", type=int, default=8765)
    parser.add_argument("--sem-navegador", action="store_true")
    args = parser.parse_args()

    print("Carregando a base de conhecimento...")
    app = Aplicacao()
    servidor = ThreadingHTTPServer(("127.0.0.1", args.porta), criar_handler(app))
    endereco = f"http://127.0.0.1:{args.porta}"
    print(f"gm · recomendador em {endereco}  (Ctrl+C para sair)")
    if not args.sem_navegador:
        threading.Timer(0.8, lambda: webbrowser.open(endereco)).start()
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        servidor.server_close()


if __name__ == "__main__":
    main()
