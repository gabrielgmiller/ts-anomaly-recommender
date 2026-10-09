"use strict";

const $ = (id) => document.getElementById(id);
const fmt = new Intl.NumberFormat("pt-BR");
const fmt1 = new Intl.NumberFormat("pt-BR", { maximumFractionDigits: 1, minimumFractionDigits: 1 });

const estado = {
  valores: null,       // série atual (números)
  nome: "",
  colunas: null,       // { nome: [valores] } quando o CSV tem várias colunas numéricas
  recomendacao: null,
  deteccao: null,
  ativo: null,         // "metodo|forma" selecionado
  todos: false,
  base: null,
};

// ---------------------------------------------------------------- API

async function api(rota, corpo) {
  const opcoes = corpo === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(corpo),
  };
  const resp = await fetch(rota, opcoes);
  const dados = await resp.json().catch(() => ({ erro: `Erro ${resp.status}` }));
  if (!resp.ok) throw new Error(dados.erro || `Erro ${resp.status}`);
  return dados;
}

function mostrarErro(msg) {
  const el = $("erro");
  el.textContent = msg || "";
  el.hidden = !msg;
}

function carregando(el, sim) { el.classList.toggle("carregando", sim); }

// ---------------------------------------------------------------- CSV

function lerCSV(texto) {
  const linhas = texto.replace(/\r/g, "").split("\n").filter((l) => l.trim() !== "");
  if (!linhas.length) throw new Error("O arquivo está vazio.");
  const primeira = linhas[0];
  const sep = [",", ";", "\t"].reduce((a, b) => (primeira.split(b).length > primeira.split(a).length ? b : a), ",");
  const virgulaDecimal = sep === ";" || sep === "\t";
  const numero = (t) => {
    let s = t.trim().replace(/^"|"$/g, "");
    if (virgulaDecimal) s = s.replace(",", ".");
    if (s === "") return NaN;
    return Number(s);
  };
  const celulas = linhas.map((l) => l.split(sep));
  const temCabecalho = celulas[0].some((c) => c.trim() !== "" && Number.isNaN(numero(c)));
  const nomes = temCabecalho
    ? celulas[0].map((c, i) => c.trim().replace(/^"|"$/g, "") || `coluna ${i + 1}`)
    : celulas[0].map((_, i) => `coluna ${i + 1}`);
  const corpo = temCabecalho ? celulas.slice(1) : celulas;

  const colunas = {};
  nomes.forEach((nome, i) => {
    const vals = corpo.map((c) => numero(c[i] ?? ""));
    const validos = vals.filter((v) => Number.isFinite(v));
    if (validos.length >= 0.9 * corpo.length && validos.length > 0) colunas[nome] = validos;
  });
  if (!Object.keys(colunas).length) throw new Error("Nenhuma coluna numérica encontrada no arquivo.");
  return colunas;
}

function escolherColunaPadrao(colunas) {
  const nomes = Object.keys(colunas);
  return nomes.find((n) => n.toLowerCase() === "value")
    || nomes.find((n) => !/^(timestamp|time|data|date|index|indice|label|anomalia.*)$/i.test(n))
    || nomes[0];
}

// ---------------------------------------------------------------- gráfico

const grafico = { pontos: null, escala: null };

function corVar(nome) { return getComputedStyle(document.documentElement).getPropertyValue(nome).trim(); }

function desenhar() {
  const canvas = $("grafico");
  const v = estado.valores;
  if (!v) return;
  const dpr = window.devicePixelRatio || 1;
  const largura = canvas.clientWidth;
  const altura = canvas.clientHeight;
  canvas.width = Math.round(largura * dpr);
  canvas.height = Math.round(altura * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, largura, altura);

  const n = v.length;
  let min = Infinity, max = -Infinity;
  for (const x of v) { if (x < min) min = x; if (x > max) max = x; }
  const folga = (max - min) * 0.08 || 1;
  min -= folga; max += folga;
  const margem = { esq: 2, dir: 2, topo: 8, base: 8 };
  const w = largura - margem.esq - margem.dir;
  const h = altura - margem.topo - margem.base;
  const X = (i) => margem.esq + (n === 1 ? 0 : (i / (n - 1)) * w);
  const Y = (y) => margem.topo + (1 - (y - min) / (max - min)) * h;
  grafico.escala = { X, Y, n, w, margem };

  // segmento de ajuste
  const det = estado.deteccao;
  if (det) {
    ctx.fillStyle = corVar("--ajuste");
    ctx.fillRect(margem.esq, 0, X(det.n_ajuste) - margem.esq, altura);
  }

  // linha: min/max por coluna de pixel
  ctx.strokeStyle = corVar("--linha");
  ctx.lineWidth = 1;
  ctx.lineJoin = "round";
  ctx.beginPath();
  const colunas = Math.max(1, Math.floor(w));
  if (n <= colunas * 2) {
    for (let i = 0; i < n; i++) (i ? ctx.lineTo : ctx.moveTo).call(ctx, X(i), Y(v[i]));
  } else {
    const porColuna = n / colunas;
    for (let c = 0; c < colunas; c++) {
      const a = Math.floor(c * porColuna), b = Math.min(n, Math.floor((c + 1) * porColuna));
      let lo = Infinity, hi = -Infinity;
      for (let i = a; i < b; i++) { if (v[i] < lo) lo = v[i]; if (v[i] > hi) hi = v[i]; }
      const x = margem.esq + c + 0.5;
      if (c === 0) ctx.moveTo(x, Y(lo)); else ctx.lineTo(x, Y(lo));
      ctx.lineTo(x, Y(hi));
    }
  }
  ctx.stroke();

  // alarmes
  if (det && det.alarmes.length) {
    const vermelho = corVar("--alarme");
    ctx.strokeStyle = vermelho;
    ctx.globalAlpha = 0.25;
    for (const i of det.alarmes) {
      ctx.beginPath(); ctx.moveTo(X(i), 0); ctx.lineTo(X(i), altura); ctx.stroke();
    }
    ctx.globalAlpha = 1;
    ctx.fillStyle = vermelho;
    det.alarmes.forEach((i, k) => {
      ctx.beginPath(); ctx.arc(X(i), Y(det.valores_alarmes[k]), 3.5, 0, Math.PI * 2); ctx.fill();
    });
  }
}

function dicaGrafico(evento) {
  const e = grafico.escala;
  const v = estado.valores;
  const dica = $("dica-grafico");
  if (!e || !v) return;
  const ret = $("grafico").getBoundingClientRect();
  const frac = (evento.clientX - ret.left - e.margem.esq) / e.w;
  const i = Math.max(0, Math.min(e.n - 1, Math.round(frac * (e.n - 1))));
  dica.textContent = `#${fmt.format(i)}  ${fmt.format(Number(v[i].toPrecision(6)))}`;
  dica.hidden = false;
}

// ---------------------------------------------------------------- fluxo

async function definirSerie(valores, nome, excluir = false) {
  mostrarErro("");
  estado.valores = valores;
  estado.nome = nome;
  estado.deteccao = null;
  estado.ativo = null;
  estado.todos = false;
  $("excluir").checked = excluir;
  $("painel-serie").hidden = false;
  $("nome-serie").textContent = nome;
  $("meta-serie").textContent = `${fmt.format(valores.length)} pontos`;
  $("meta-deteccao").textContent = "";
  $("legenda").hidden = true;
  desenhar();
  await recomendar();
}

async function recomendar() {
  const painel = $("painel-recomendacoes");
  painel.hidden = false;
  carregando(painel, true);
  try {
    estado.recomendacao = await api("/api/recomendar", {
      valores: estado.valores,
      excluir_mesma_serie: $("excluir").checked,
    });
    renderizarRecomendacoes();
  } catch (erro) {
    mostrarErro(erro.message);
    painel.hidden = true;
  } finally {
    carregando(painel, false);
  }
}

function renderizarRecomendacoes() {
  const r = estado.recomendacao;
  const k = r.vizinhos.length;
  $("meta-recomendacoes").textContent =
    `Pelas ${k} séries mais parecidas da base · ${fmt1.format(r.tempo_s)} s`;

  // aviso de série já presente na base
  const aviso = $("aviso-base");
  if (r.ja_na_base) {
    const nVar = r.ja_na_base.series_do_grupo.length;
    $("aviso-texto").textContent = r.excluiu_mesma_serie
      ? `Recomendação feita sem ela e sem as ${nVar - 1 > 0 ? `${nVar - 1} variante(s)` : "variantes"}, como numa série nova.`
      : `É a série ${r.ja_na_base.serie}; sem excluí-la, a recomendação tende a repetir o próprio resultado dela.`;
    aviso.hidden = false;
  } else {
    aviso.hidden = true;
  }

  const lista = $("lista");
  lista.innerHTML = "";
  const cab = document.createElement("li");
  cab.className = "cab-lista";
  cab.innerHTML = '<span>#</span><span>Método</span>' +
    '<span title="Fração ponderada dos vizinhos em que o método ficou a até 5 pontos do melhor">Quase ótimo</span>' +
    '<span title="NAB Score normalizado mediano nos vizinhos (0 = não detectar nada, 100 = perfeito)">Score</span>';
  lista.appendChild(cab);

  const itens = estado.todos ? r.recomendacoes : r.recomendacoes.slice(0, 6);
  for (const rec of itens) {
    const chave = `${rec.metodo}|${rec.forma}`;
    const li = document.createElement("li");
    li.className = "item" + (estado.ativo === chave ? " ativo" : "");
    li.tabIndex = 0;
    li.setAttribute("role", "button");
    li.title = `Vizinhos que mais favorecem: ${rec.vizinhos_favoraveis.join(", ")}`;
    const pct = Math.round(rec.confianca * 100);
    li.innerHTML = `
      <span class="pos">${String(rec.posicao).padStart(2, "0")}</span>
      <span><span class="nome"></span><span class="forma"></span></span>
      <span class="confianca"><span class="barra"><span style="width:${pct}%"></span></span><span class="pct">${pct}%</span></span>
      <span class="score">${fmt1.format(rec.score_mediano_vizinhos)}</span>`;
    li.querySelector(".nome").textContent = rec.nome;
    li.querySelector(".forma").textContent = rec.nome_forma;
    li.addEventListener("click", () => detectar(rec, li));
    li.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); detectar(rec, li); } });
    lista.appendChild(li);
  }
  $("mostrar-todos").textContent = estado.todos ? "Mostrar só os 6 primeiros" : "Mostrar os 19";

  const viz = $("lista-vizinhos");
  viz.innerHTML = "";
  for (const s of r.vizinhos) {
    const li = document.createElement("li");
    const nome = document.createElement("span");
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = s.origem;
    nome.append(tag, s.serie);
    const d = document.createElement("span");
    d.textContent = `d = ${s.distancia.toFixed(3)}`;
    li.append(nome, d);
    viz.appendChild(li);
  }
  $("painel-vizinhos").hidden = false;
}

async function detectar(rec, li) {
  const chave = `${rec.metodo}|${rec.forma}`;
  estado.ativo = chave;
  document.querySelectorAll(".item.ativo").forEach((el) => el.classList.remove("ativo"));
  li.classList.add("ativo");
  const painel = $("painel-serie");
  carregando(painel, true);
  $("meta-deteccao").textContent = `Rodando ${rec.nome} (${rec.nome_forma.toLowerCase()})…`;
  try {
    const det = await api("/api/detectar", { valores: estado.valores, metodo: rec.metodo, forma: rec.forma });
    if (estado.ativo !== chave) return;  // o usuário já escolheu outro
    estado.deteccao = det;
    $("legenda").hidden = false;
    const alarmes = det.alarmes.length;
    $("meta-deteccao").textContent =
      `${det.nome} · ${det.nome_forma.toLowerCase()} — ${fmt.format(alarmes)} ${alarmes === 1 ? "alarme" : "alarmes"}` +
      ` (${fmt.format(det.n_pontos_marcados)} pontos marcados) · ajuste nos primeiros ${fmt.format(det.n_ajuste)} pontos · ${fmt1.format(det.tempo_s)} s`;
    desenhar();
  } catch (erro) {
    mostrarErro(erro.message);
    $("meta-deteccao").textContent = "";
  } finally {
    carregando(painel, false);
  }
}

// ---------------------------------------------------------------- entrada

async function abrirArquivo(arquivo) {
  if (!arquivo) return;
  mostrarErro("");
  try {
    const colunas = lerCSV(await arquivo.text());
    estado.colunas = colunas;
    const nomes = Object.keys(colunas);
    const padrao = escolherColunaPadrao(colunas);
    const sel = $("coluna");
    sel.innerHTML = "";
    for (const n of nomes) sel.add(new Option(n, n, false, n === padrao));
    $("linha-coluna").hidden = nomes.length < 2;
    $("exemplos").value = "";
    await definirSerie(colunas[padrao], arquivo.name);
  } catch (erro) {
    mostrarErro(erro.message);
  }
}

async function abrirExemplo(nome, excluir = false) {
  if (!nome) return;
  mostrarErro("");
  $("linha-coluna").hidden = true;
  estado.colunas = null;
  const entrada = $("entrada");
  carregando(entrada, true);
  try {
    const dados = await api(`/api/exemplo?nome=${encodeURIComponent(nome)}`);
    await definirSerie(dados.valores, nome, excluir);
  } catch (erro) {
    mostrarErro(erro.message);
  } finally {
    carregando(entrada, false);
  }
}

async function iniciar() {
  try {
    const info = await api("/api/info");
    estado.base = info.base;
    const b = info.base;
    const partes = Object.entries(b.por_origem).map(([o, q]) => `${q} ${o}`).join(" + ");
    $("base-info").textContent = `${fmt.format(b.n_series)} séries na base`;
    $("rodape-config").textContent = `Base: ${partes} · k = ${b.k_vizinhos} vizinhos · validação por grupo`;

    const sel = $("exemplos");
    const grupos = {};
    for (const ex of info.exemplos) {
      if (!grupos[ex.origem]) {
        grupos[ex.origem] = document.createElement("optgroup");
        grupos[ex.origem].label = ex.origem;
        sel.appendChild(grupos[ex.origem]);
      }
      grupos[ex.origem].appendChild(new Option(ex.nome.replace("__", " / "), ex.nome));
    }
  } catch (erro) {
    mostrarErro(`Não foi possível carregar a base: ${erro.message}`);
    return;
  }

  // Link direto: ?exemplo=<serie>[&metodo=<metodo>&forma=<forma>][&excluir=1]
  const params = new URLSearchParams(location.search);
  const exemplo = params.get("exemplo");
  if (exemplo) {
    $("exemplos").value = exemplo;
    $("excluir").checked = params.get("excluir") === "1";
    await abrirExemplo(exemplo, params.get("excluir") === "1");
    const metodo = params.get("metodo"), forma = params.get("forma");
    if (metodo && forma && estado.recomendacao) {
      const rec = estado.recomendacao.recomendacoes.find((r) => r.metodo === metodo && r.forma === forma);
      const li = [...document.querySelectorAll(".item")].find((el) => el.querySelector(".nome")?.textContent === rec?.nome);
      if (rec && li) await detectar(rec, li);
    }
  }
}

// ---------------------------------------------------------------- eventos

const soltar = $("soltar");
$("arquivo").addEventListener("change", (e) => abrirArquivo(e.target.files[0]));
["dragenter", "dragover"].forEach((t) => soltar.addEventListener(t, (e) => { e.preventDefault(); soltar.classList.add("arrastando"); }));
["dragleave", "drop"].forEach((t) => soltar.addEventListener(t, (e) => { e.preventDefault(); soltar.classList.remove("arrastando"); }));
soltar.addEventListener("drop", (e) => abrirArquivo(e.dataTransfer.files[0]));
$("exemplos").addEventListener("change", (e) => abrirExemplo(e.target.value));
$("coluna").addEventListener("change", (e) => definirSerie(estado.colunas[e.target.value], `${estado.nome.split(" · ")[0]} · ${e.target.value}`));
$("excluir").addEventListener("change", () => { estado.deteccao = null; estado.ativo = null; desenhar(); $("meta-deteccao").textContent = ""; $("legenda").hidden = true; recomendar(); });
$("mostrar-todos").addEventListener("click", () => { estado.todos = !estado.todos; renderizarRecomendacoes(); });
$("grafico").addEventListener("mousemove", dicaGrafico);
$("grafico").addEventListener("mouseleave", () => { $("dica-grafico").hidden = true; });
window.addEventListener("resize", () => desenhar());
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => desenhar());

iniciar();
