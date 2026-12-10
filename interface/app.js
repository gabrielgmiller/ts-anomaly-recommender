"use strict";

/* =====================================================================
   gm. · recomendador de detectores — interface
   ===================================================================== */

const $ = (id) => document.getElementById(id);
const fmt = new Intl.NumberFormat("pt-BR");
const fmt1 = new Intl.NumberFormat("pt-BR", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const fmt2 = new Intl.NumberFormat("pt-BR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

const SEM_MOVIMENTO = window.matchMedia("(prefers-reduced-motion: reduce)");
const duracao = (ms) => (SEM_MOVIMENTO.matches ? 0 : ms);
const suavizar = (t) => 1 - Math.pow(1 - Math.min(Math.max(t, 0), 1), 3);
const proximoQuadro = () => new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)));

const estado = {
  valores: null,       // série atual
  nome: "",
  arquivo: "",
  colunas: null,       // { nome: [valores] } quando o CSV tem várias colunas numéricas
  recomendacao: null,
  deteccao: null,
  ativo: null,         // "metodo|forma" selecionado
  todos: false,
  temSerie: false,
};

/* =====================================================================
   API e avisos
   ===================================================================== */

async function api(rota, corpo) {
  const opcoes = corpo === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(corpo),
  };
  const resposta = await fetch(rota, opcoes);
  const dados = await resposta.json().catch(() => ({ erro: `Erro ${resposta.status}` }));
  if (!resposta.ok) throw new Error(dados.erro || `Erro ${resposta.status}`);
  return dados;
}

function mostrarErro(mensagem) {
  const toast = document.createElement("div");
  toast.className = "toast";
  toast.setAttribute("role", "alert");
  const texto = document.createElement("span");
  texto.textContent = mensagem;
  const fechar = document.createElement("button");
  fechar.type = "button";
  fechar.setAttribute("aria-label", "Fechar");
  fechar.textContent = "×";
  toast.append(texto, fechar);
  $("toasts").appendChild(toast);

  const remover = () => {
    toast.classList.add("saindo");
    setTimeout(() => toast.remove(), duracao(280));
  };
  fechar.addEventListener("click", remover);
  setTimeout(remover, 6000);
}

function carregando(elemento, ativo) {
  elemento.classList.toggle("carregando", ativo);
}

function revelar(elemento) {
  if (!elemento.hidden) return;
  elemento.hidden = false;
  elemento.classList.remove("surgir");
  void elemento.offsetWidth;  // reinicia a animação
  elemento.classList.add("surgir");
}

/* =====================================================================
   leitura de CSV
   ===================================================================== */

function lerCSV(texto) {
  const linhas = texto.replace(/\r/g, "").split("\n").filter((l) => l.trim() !== "");
  if (!linhas.length) throw new Error("O arquivo está vazio.");

  const primeira = linhas[0];
  const separador = [",", ";", "\t"].reduce(
    (a, b) => (primeira.split(b).length > primeira.split(a).length ? b : a), ",");
  const virgulaDecimal = separador !== ",";
  const numero = (t) => {
    let s = String(t).trim().replace(/^"|"$/g, "");
    if (virgulaDecimal) s = s.replace(",", ".");
    return s === "" ? NaN : Number(s);
  };

  const celulas = linhas.map((l) => l.split(separador));
  const temCabecalho = celulas[0].some((c) => c.trim() !== "" && Number.isNaN(numero(c)));
  const nomes = temCabecalho
    ? celulas[0].map((c, i) => c.trim().replace(/^"|"$/g, "") || `coluna ${i + 1}`)
    : celulas[0].map((_, i) => `coluna ${i + 1}`);
  const corpo = temCabecalho ? celulas.slice(1) : celulas;

  const colunas = {};
  nomes.forEach((nome, i) => {
    const validos = corpo.map((c) => numero(c[i] ?? "")).filter(Number.isFinite);
    if (validos.length > 0 && validos.length >= 0.9 * corpo.length) colunas[nome] = validos;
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

/* =====================================================================
   gráfico
   ===================================================================== */

const grafico = {
  tracado: null,       // geometria da série, recalculada só quando muda o tamanho ou a série
  linhaInicio: 0,      // instante em que a linha começou a se desenhar
  ajusteInicio: 0,
  alarmesInicio: 0,
  antigos: null,       // alarmes do método anterior, saindo de cena
  hover: null,         // índice sob o cursor
  quadro: 0,
};

const DUR_LINHA = 750;
const DUR_AJUSTE = 320;
const DUR_ALARME = 260;
const DUR_PULSO = 700;
const DUR_SAIDA = 200;

function corVar(nome) {
  return getComputedStyle(document.documentElement).getPropertyValue(nome).trim();
}

function progresso(inicio, dur, agora) {
  const d = duracao(dur);
  return d ? (agora - inicio) / d : 1;
}

function prepararTracado() {
  const canvas = $("grafico");
  const v = estado.valores;
  if (!v) return;

  const largura = canvas.clientWidth;
  const altura = canvas.clientHeight;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(largura * dpr);
  canvas.height = Math.round(altura * dpr);

  const n = v.length;
  let min = Infinity, max = -Infinity;
  for (const y of v) { if (y < min) min = y; if (y > max) max = y; }
  const folga = (max - min) * 0.1 || 1;
  min -= folga;
  max += folga;

  const margem = { esq: 2, dir: 2, topo: 10, base: 10 };
  const w = largura - margem.esq - margem.dir;
  const h = altura - margem.topo - margem.base;
  const X = (i) => margem.esq + (n === 1 ? 0 : (i / (n - 1)) * w);
  const Y = (y) => margem.topo + (1 - (y - min) / (max - min)) * h;

  // pontos do traçado: a série inteira ou, se for longa, min/max por coluna de pixel
  const xs = [], ys = [];
  const colunas = Math.max(1, Math.floor(w));
  if (n <= colunas * 2) {
    for (let i = 0; i < n; i++) { xs.push(X(i)); ys.push(Y(v[i])); }
  } else {
    const porColuna = n / colunas;
    for (let c = 0; c < colunas; c++) {
      const a = Math.floor(c * porColuna);
      const b = Math.min(n, Math.floor((c + 1) * porColuna));
      let lo = Infinity, hi = -Infinity;
      for (let i = a; i < b; i++) { if (v[i] < lo) lo = v[i]; if (v[i] > hi) hi = v[i]; }
      const x = margem.esq + c + 0.5;
      xs.push(x, x);
      ys.push(Y(lo), Y(hi));
    }
  }

  grafico.tracado = { largura, altura, dpr, n, w, margem, X, Y, xs, ys };
}

function pedirQuadro() {
  if (!grafico.quadro) grafico.quadro = requestAnimationFrame(quadro);
}

function quadro(agora) {
  grafico.quadro = 0;
  if (desenhar(agora)) pedirQuadro();
}

/** Desenha um quadro. @return true enquanto houver animação em andamento. */
function desenhar(agora) {
  const t = grafico.tracado;
  if (!t) return false;
  const ctx = $("grafico").getContext("2d");
  ctx.setTransform(t.dpr, 0, 0, t.dpr, 0, 0);
  ctx.clearRect(0, 0, t.largura, t.altura);
  let animando = false;

  const det = estado.deteccao;
  const antigos = grafico.antigos;

  // segmento de ajuste: aparece com fade e permanece ao trocar de método
  const ajuste = det || antigos;
  if (ajuste) {
    const p = det ? suavizar(progresso(grafico.ajusteInicio, DUR_AJUSTE, agora)) : 1;
    if (p < 1) animando = true;
    ctx.globalAlpha = p;
    ctx.fillStyle = corVar("--ajuste");
    ctx.fillRect(t.margem.esq, 0, t.X(ajuste.n_ajuste) - t.margem.esq, t.altura);
    ctx.globalAlpha = 1;
  }

  // linha da série, desenhada da esquerda para a direita
  const pLinha = suavizar(progresso(grafico.linhaInicio, DUR_LINHA, agora));
  if (pLinha < 1) animando = true;
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, t.margem.esq + t.w * pLinha, t.altura);
  ctx.clip();
  ctx.strokeStyle = corVar("--linha");
  ctx.lineWidth = 1;
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(t.xs[0], t.ys[0]);
  for (let k = 1; k < t.xs.length; k++) ctx.lineTo(t.xs[k], t.ys[k]);
  ctx.stroke();
  ctx.restore();

  const vermelho = corVar("--alarme");

  // alarmes do método anterior saindo
  if (antigos && antigos.alarmes.length) {
    const p = progresso(antigos.inicio, DUR_SAIDA, agora);
    if (p < 1) {
      animando = true;
      ctx.globalAlpha = 1 - suavizar(p);
      desenharAlarmes(ctx, t, antigos.alarmes, antigos.valores, vermelho, () => 1);
      ctx.globalAlpha = 1;
    }
  }

  // alarmes novos surgindo um a um, depois que a linha terminou
  if (det && det.alarmes.length) {
    if (pLinha < 1) {
      animando = true;
    } else {
      const passo = Math.min(40, 600 / det.alarmes.length);
      const pAlarme = (j) => progresso(grafico.alarmesInicio + j * duracao(passo), DUR_ALARME, agora);
      desenharAlarmes(ctx, t, det.alarmes, det.valores_alarmes, vermelho, (j) => {
        const p = pAlarme(j);
        if (p < 1) animando = true;
        return p;
      });
      det.alarmes.forEach((i, j) => {
        const p = progresso(grafico.alarmesInicio + j * duracao(passo), DUR_PULSO, agora);
        if (!(p > 0 && p < 1)) return;
        animando = true;
        const e = suavizar(p);
        ctx.globalAlpha = 0.35 * (1 - e);
        ctx.strokeStyle = vermelho;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(t.X(i), t.Y(det.valores_alarmes[j]), 3.5 + 10 * e, 0, Math.PI * 2);
        ctx.stroke();
        ctx.globalAlpha = 1;
      });
    }
  }

  // mira do cursor ou do dedo
  if (grafico.hover !== null) {
    const i = grafico.hover;
    const x = t.X(i);
    const y = t.Y(estado.valores[i]);
    ctx.strokeStyle = corVar("--muted");
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, t.altura);
    ctx.stroke();
    ctx.fillStyle = corVar("--surface");
    ctx.strokeStyle = corVar("--linha");
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(x, y, 3.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  return animando;
}

function desenharAlarmes(ctx, t, indices, valores, cor, progressoDe) {
  const alfaBase = ctx.globalAlpha;
  indices.forEach((i, j) => {
    const p = progressoDe(j);
    if (p <= 0) return;
    const e = suavizar(p);
    const x = t.X(i);

    // linha vertical discreta
    ctx.globalAlpha = alfaBase * 0.22 * e;
    ctx.strokeStyle = cor;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, t.altura);
    ctx.stroke();

    // ponto, com um leve excesso no fim da entrada
    ctx.globalAlpha = alfaBase;
    const escala = p >= 1 ? 1 : e * (1 + 0.35 * Math.sin(Math.PI * p));
    ctx.fillStyle = cor;
    ctx.beginPath();
    ctx.arc(x, t.Y(valores[j]), 3.5 * escala, 0, Math.PI * 2);
    ctx.fill();
  });
  ctx.globalAlpha = alfaBase;
}

function atualizarMira(evento) {
  const t = grafico.tracado;
  if (!t) return;
  const caixa = $("grafico").getBoundingClientRect();
  const fracao = (evento.clientX - caixa.left - t.margem.esq) / t.w;
  const i = Math.max(0, Math.min(t.n - 1, Math.round(fracao * (t.n - 1))));
  grafico.hover = i;

  const etiqueta = $("etiqueta");
  etiqueta.textContent = `#${fmt.format(i)}  ${fmt.format(Number(estado.valores[i].toPrecision(6)))}`;
  etiqueta.hidden = false;
  const metade = etiqueta.offsetWidth / 2;
  etiqueta.style.left = `${Math.max(metade, Math.min(t.largura - metade, t.X(i)))}px`;
  pedirQuadro();
}

function esconderMira() {
  grafico.hover = null;
  $("etiqueta").hidden = true;
  pedirQuadro();
}

/* =====================================================================
   recomendações
   ===================================================================== */

function contar(elemento, alvo, formatador, ms = 600) {
  const dur = duracao(ms);
  const inicio = performance.now();
  const passo = (agora) => {
    const p = dur ? suavizar((agora - inicio) / dur) : 1;
    elemento.textContent = formatador(alvo * p);
    if (p < 1) requestAnimationFrame(passo);
  };
  requestAnimationFrame(passo);
}

function mostrarEsqueleto() {
  const lista = $("lista");
  lista.innerHTML = "";
  esconderRealce();
  for (let k = 0; k < 6; k++) {
    const li = document.createElement("li");
    li.className = "item esqueleto";
    li.innerHTML = `
      <span class="osso pos" style="width: 12px"></span>
      <span class="osso metodo-linha" style="width: ${40 + ((k * 23) % 35)}%"></span>
      <span class="osso rank" style="width: 32px; justify-self: end"></span>
      <span class="osso barra"></span>
      <span class="osso pct" style="width: 28px; justify-self: end"></span>
      <span class="osso score" style="width: 32px; justify-self: end"></span>`;
    lista.appendChild(li);
  }
}

async function recomendar() {
  mostrarEsqueleto();
  $("meta-recomendacoes").textContent = "Comparando o perfil com as séries da base…";
  try {
    estado.recomendacao = await api("/api/recomendar", {
      valores: estado.valores,
      excluir_mesma_serie: $("excluir").checked,
      forcar_vizinhos: $("forcar-vizinhos").checked,
    });
    renderizarRecomendacoes(true);
  } catch (erro) {
    mostrarErro(erro.message);
    $("lista").innerHTML = "";
    $("meta-recomendacoes").textContent = "Não foi possível recomendar para esta série.";
  }
}

function renderizarRecomendacoes(animarNumeros = false) {
  const r = estado.recomendacao;
  const visiveis = estado.todos ? r.recomendacoes : r.recomendacoes.slice(0, 6);
  const formas = new Set(visiveis.map((x) => x.forma));
  const formaUnica = formas.size === 1 ? visiveis[0].nome_forma.toLowerCase() : null;
  // recurso ao ranking global: série longe demais da base (distância ao vizinho mais próximo > tau)
  const recurso = r.recurso_global;
  const global = Boolean(recurso?.usou);
  const forcado = Boolean(recurso?.longe_da_base) && !global;
  $("linha-forcar").hidden = !recurso?.longe_da_base;
  const modo = $("modo-ranking");
  if (recurso?.tau != null) {
    const d = fmt2.format(recurso.distancia_vizinho_mais_proximo);
    const tau = fmt2.format(recurso.tau);
    modo.textContent = global ? "ranking global em uso" : forcado ? "por vizinhos · série longe da base" : "por vizinhos";
    modo.classList.toggle("global", global);
    modo.classList.toggle("forcado", forcado);
    modo.title = global
      ? `Série longe da base: distância ao vizinho mais próximo ${d} > τ = ${tau}. Os vizinhos não são confiáveis, então vale a ordem média da base inteira.`
      : forcado
        ? `Distância ao vizinho mais próximo ${d} > τ = ${tau}: pela regra valeria o ranking global; os vizinhos estão sendo mostrados a pedido.`
        : `Distância ao vizinho mais próximo ${d} ≤ τ = ${tau}: há séries parecidas na base.`;
    modo.hidden = false;
  } else {
    modo.hidden = true;
  }
  $("cab-quase-otimo").innerHTML = global ? "base<br>quase ótimo" : "vizinhos<br>quase ótimo";
  $("cab-quase-otimo").title = global
    ? "Fração das séries da base em que o método ficou a até 5 pontos do melhor"
    : "Fração ponderada dos vizinhos em que o método ficou a até 5 pontos do melhor";

  const nBase = estado.nBase - (r.excluiu_mesma_serie ? r.ja_na_base.series_do_grupo.length : 0);
  $("meta-recomendacoes").textContent =
    (global
      ? `Série longe da base (distância ${fmt2.format(recurso.distancia_vizinho_mais_proximo)} > τ = ${fmt2.format(recurso.tau)}), ` +
        `então usamos o ranking global: posição média de cada método nas ${fmt.format(nBase)} séries da base`
      : (forcado
        ? `Série longe da base (distância ${fmt2.format(recurso.distancia_vizinho_mais_proximo)} > τ = ${fmt2.format(recurso.tau)}): ` +
          `pela regra valeria o ranking global, mas aqui estão os vizinhos, a pedido. `
        : "") +
        `Ordem: posição média do método nas ${r.vizinhos.length} séries vizinhas, com mais peso para as mais próximas`) +
    (formaUnica ? `. Limiarização indicada: ${formaUnica} em todos.` : ". Ao lado do nome, a limiarização indicada.") +
    ` Calculado em ${fmt1.format(r.tempo_s)} s.`;

  // aviso de série já presente na base
  const aviso = $("aviso-base");
  if (r.ja_na_base) {
    const variantes = r.ja_na_base.series_do_grupo.length - 1;
    const semVariantes = variantes <= 0 ? ""
      : ` e ${variantes === 1 ? "a variante saem" : `as ${variantes} variantes saem`}`;
    $("aviso-texto").textContent = r.excluiu_mesma_serie
      ? `Para recomendar como numa série nova, ela${semVariantes || " sai"} da base.`
      : `Sem excluí-la, a recomendação tende a repetir o próprio resultado dela.`;
    revelar(aviso);
  } else {
    aviso.hidden = true;
  }

  const lista = $("lista");
  lista.innerHTML = "";
  const itens = estado.todos ? r.recomendacoes : r.recomendacoes.slice(0, 6);
  itens.forEach((rec, k) => {
    const chave = `${rec.metodo}|${rec.forma}`;
    const pct = Math.round(rec.confianca * 100);
    const li = document.createElement("li");
    li.className = "item" + (estado.ativo === chave ? " ativo" : "");
    li.style.setProperty("--i", k);
    li.tabIndex = 0;
    li.dataset.chave = chave;
    li.setAttribute("role", "button");
    li.title = `${global ? "Séries da base" : "Vizinhos"} que mais favorecem: ${rec.vizinhos_favoraveis.join(", ")}`;
    li.innerHTML = `
      <span class="pos">${rec.posicao}</span>
      <span class="metodo-linha"><span class="nome"></span><span class="forma"></span></span>
      <span class="rank"></span>
      <span class="barra"><span></span></span>
      <span class="pct"></span>
      <span class="score"></span>`;
    li.querySelector(".nome").textContent = rec.nome;
    li.querySelector(".forma").textContent = formaUnica ? "" : rec.nome_forma.toLowerCase();
    li.querySelector(".rank").textContent = fmt1.format(rec.rank_esperado);

    const elPct = li.querySelector(".pct");
    const elScore = li.querySelector(".score");
    if (animarNumeros) {
      contar(elPct, pct, (x) => `${Math.round(x)}%`);
      contar(elScore, rec.score_mediano_vizinhos, (x) => fmt1.format(x));
    } else {
      elPct.textContent = `${pct}%`;
      elScore.textContent = fmt1.format(rec.score_mediano_vizinhos);
    }

    li.addEventListener("click", () => detectar(rec));
    li.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); detectar(rec); }
    });
    lista.appendChild(li);
  });

  // barras crescem a partir de zero
  proximoQuadro().then(() => {
    lista.querySelectorAll(".item").forEach((li, k) => {
      li.querySelector(".barra > span").style.width = `${Math.round(itens[k].confianca * 100)}%`;
    });
  });

  $("mostrar-todos").textContent = estado.todos ? "ver só os 6 primeiros" : "ver os 19";
  moverRealce();
  renderizarVizinhos(r.vizinhos);
}

function renderizarVizinhos(vizinhos) {
  const ul = $("lista-vizinhos");
  ul.innerHTML = "";
  $("n-vizinhos").textContent = vizinhos.length;
  for (const s of vizinhos) {
    const li = document.createElement("li");
    const nome = document.createElement("span");
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = s.origem;
    nome.append(tag, s.serie);
    const distancia = document.createElement("span");
    distancia.textContent = `d = ${s.distancia.toFixed(3)}`;
    li.append(nome, distancia);
    ul.appendChild(li);
  }
  revelar($("painel-vizinhos"));
}

function esconderRealce() {
  $("realce").classList.remove("visivel");
}

function moverRealce() {
  const realce = $("realce");
  const ativo = estado.ativo && document.querySelector(`.item[data-chave="${estado.ativo}"]`);
  if (!ativo) { esconderRealce(); return; }
  const primeiraVez = !realce.classList.contains("visivel");
  if (primeiraVez) realce.style.transition = "none";
  realce.style.transform = `translateY(${ativo.offsetTop}px)`;
  realce.style.height = `${ativo.offsetHeight}px`;
  realce.classList.add("visivel");
  if (primeiraVez) {
    void realce.offsetWidth;
    realce.style.transition = "";
  }
}

/* =====================================================================
   detecção
   ===================================================================== */

function guardarAlarmesAntigos() {
  if (!estado.deteccao) return;
  grafico.antigos = {
    alarmes: estado.deteccao.alarmes,
    valores: estado.deteccao.valores_alarmes,
    n_ajuste: estado.deteccao.n_ajuste,
    inicio: performance.now(),
  };
  estado.deteccao = null;
  pedirQuadro();
}

async function detectar(rec) {
  const chave = `${rec.metodo}|${rec.forma}`;
  if (estado.ativo === chave && estado.deteccao) return;
  estado.ativo = chave;
  document.querySelectorAll(".item").forEach((li) => li.classList.toggle("ativo", li.dataset.chave === chave));
  moverRealce();
  guardarAlarmesAntigos();  // saem de cena enquanto o novo método roda

  const painel = $("painel-serie");
  const meta = $("meta-deteccao");
  carregando(painel, true);
  $("resumo-deteccao").textContent = "";
  meta.textContent = `Rodando ${rec.nome} (${rec.nome_forma.toLowerCase()})…`;
  try {
    const det = await api("/api/detectar", { valores: estado.valores, metodo: rec.metodo, forma: rec.forma });
    if (estado.ativo !== chave) return;  // outro método já foi escolhido
    const agora = performance.now();
    if (!grafico.antigos) grafico.ajusteInicio = agora;
    grafico.alarmesInicio = agora;
    estado.deteccao = det;
    const n = det.alarmes.length;
    const resumo = $("resumo-deteccao");
    resumo.textContent = `${det.nome} · ${det.nome_forma.toLowerCase()} · `;
    const forte = document.createElement("strong");
    forte.textContent = `${fmt.format(n)} ${n === 1 ? "alarme" : "alarmes"}`;
    resumo.appendChild(forte);
    $("x-ajuste").textContent = `ajuste: pontos 0–${fmt.format(det.n_ajuste)}`;
    meta.textContent =
      `Faixa cinza: janela de ajuste, sem alarmes. ` +
      (n ? `Linhas azuis: alarmes (${fmt.format(det.n_pontos_marcados)} pontos marcados). ` : "Nenhum alarme nesta série. ") +
      `Executado em ${fmt1.format(det.tempo_s)} s.`;
    $("grafico").setAttribute("aria-label",
      `Série ${estado.nome} com ${n} ${n === 1 ? "alarme" : "alarmes"} de ${det.nome}`);
    pedirQuadro();
  } catch (erro) {
    mostrarErro(erro.message);
    meta.textContent = "";
  } finally {
    carregando(painel, false);
  }
}

/* =====================================================================
   fluxo principal
   ===================================================================== */

async function definirSerie(valores, nome, excluir = false) {
  estado.valores = valores;
  estado.nome = nome;
  estado.deteccao = null;
  estado.ativo = null;
  estado.todos = false;
  estado.temSerie = true;
  grafico.antigos = null;
  grafico.hover = null;
  $("excluir").checked = excluir;
  $("forcar-vizinhos").checked = false;

  $("vazio").hidden = true;
  document.body.classList.remove("inicial");
  revelar($("grade"));
  const [grupo, serie] = nome.includes("__") ? nome.split("__") : ["", nome];
  $("nome-serie").textContent = serie;
  $("nome-serie").title = nome;
  $("meta-serie").textContent = `${grupo ? `${grupo} · ` : ""}${fmt.format(valores.length)} pontos`;
  $("meta-deteccao").textContent = "Clique num método do ranking para rodá-lo nesta série.";
  $("resumo-deteccao").textContent = "";
  $("etiqueta").hidden = true;
  let min = Infinity, max = -Infinity;
  for (const y of valores) { if (y < min) min = y; if (y > max) max = y; }
  const curto = (x) => fmt.format(Number(x.toPrecision(4)));
  $("y-max").textContent = curto(max);
  $("y-min").textContent = curto(min);
  $("x-ajuste").textContent = "";
  $("x-fim").textContent = fmt.format(valores.length - 1);

  prepararTracado();
  grafico.linhaInicio = performance.now();
  pedirQuadro();
  await recomendar();
}

async function abrirArquivo(arquivo) {
  if (!arquivo) return;
  try {
    const colunas = lerCSV(await arquivo.text());
    estado.colunas = colunas;
    estado.arquivo = arquivo.name;
    const nomes = Object.keys(colunas);
    const padrao = escolherColunaPadrao(colunas);
    const seletor = $("coluna");
    seletor.innerHTML = "";
    for (const n of nomes) seletor.add(new Option(n, n, false, n === padrao));
    $("linha-coluna").hidden = nomes.length < 2;
    $("exemplos").value = "";
    await definirSerie(colunas[padrao], arquivo.name);
  } catch (erro) {
    mostrarErro(erro.message);
  }
}

async function abrirExemplo(nome, excluir = false) {
  if (!nome) return;
  $("linha-coluna").hidden = true;
  estado.colunas = null;
  const entrada = document.body.classList.contains("inicial") ? $("vazio") : $("entrada");
  carregando(entrada, true);
  try {
    const dados = await api(`/api/exemplo?nome=${encodeURIComponent(nome)}`);
    carregando(entrada, false);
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
    const b = info.base;
    const partes = Object.entries(b.por_origem).map(([o, q]) => `${q} ${o}`).join(" + ");
    $("base-info").textContent = `base ${partes} · k = ${b.k_vizinhos}`;
    $("k-texto").textContent = b.k_vizinhos;
    estado.nBase = b.n_series;
    $("n-base").textContent = `${fmt.format(b.n_series)} séries`;
    $("rodape-config").textContent = `${fmt.format(b.n_series)} séries · validação por grupo (LOGO aninhado)`;

    const seletor = $("exemplos");
    const grupos = {};
    for (const ex of info.exemplos) {
      if (!grupos[ex.origem]) {
        grupos[ex.origem] = document.createElement("optgroup");
        grupos[ex.origem].label = ex.origem;
        seletor.appendChild(grupos[ex.origem]);
      }
      grupos[ex.origem].appendChild(new Option(ex.nome.replace("__", " / "), ex.nome));
    }
    // o seletor da tela inicial é uma cópia do seletor do topo
    for (const g of seletor.querySelectorAll("optgroup")) $("exemplos-inicio").appendChild(g.cloneNode(true));
  } catch (erro) {
    mostrarErro(`Não foi possível carregar a base: ${erro.message}`);
    return;
  }

  // link direto: ?exemplo=<serie>[&excluir=1][&metodo=<metodo>&forma=<forma>][&apresentar=1]
  const params = new URLSearchParams(location.search);
  const exemplo = params.get("exemplo");
  if (!exemplo) return;
  $("exemplos").value = exemplo;
  await abrirExemplo(exemplo, params.get("excluir") === "1");

  const metodo = params.get("metodo");
  const forma = params.get("forma");
  const rec = estado.recomendacao?.recomendacoes.find((r) => r.metodo === metodo && r.forma === forma);
  if (rec) {
    if (!document.querySelector(`.item[data-chave="${metodo}|${forma}"]`)) {
      estado.todos = true;
      renderizarRecomendacoes();
    }
    await detectar(rec);
  }
  if (params.get("apresentar") === "1") alternarApresentacao(true);
  if (params.get("mapa") === "1") abrirMapa();
}

/* =====================================================================
   mapa de distâncias (grafo radial: raio = distância real, ângulo = direção aproximada)
   ===================================================================== */

const SVG_NS = "http://www.w3.org/2000/svg";

function elSvg(tag, attrs, pai) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (pai) pai.appendChild(el);
  return el;
}

function abrirMapa() {
  const r = estado.recomendacao;
  if (!r?.mapa) return;
  const { pontos, arestas } = r.mapa;
  const recurso = r.recurso_global;
  const tau = recurso?.tau ?? null;
  const svg = $("mapa");
  svg.innerHTML = "";

  // escala log; a referência é tau (ou a menor distância, sem recurso), o teto é o 95º percentil
  const dists = pontos.map((p) => p.distancia).sort((a, b) => a - b);
  const ref = tau ?? Math.max(dists[0], 1e-3);
  const teto = Math.max(dists[Math.floor(0.95 * (dists.length - 1))], ref * 2);
  const raio = (d) => Math.min(Math.log1p(d / ref) / Math.log1p(teto / ref), 1.06);
  const xy = (p) => [raio(p.distancia) * Math.cos(p.angulo), raio(p.distancia) * Math.sin(p.angulo)];

  // anéis de referência
  for (const d of [0.1, 1, 10, 100, 1000]) {
    if (d >= teto) break;
    const rr = raio(d);
    if (rr < 0.04) continue;
    elSvg("circle", { cx: 0, cy: 0, r: rr, class: "anel" }, svg);
    elSvg("text", { x: 0.012, y: -rr - 0.012, class: "anel-rotulo" }, svg).textContent = fmt.format(d);
  }
  elSvg("circle", { cx: 0, cy: 0, r: 1.06, class: "anel-borda" }, svg);
  if (tau != null) {
    elSvg("circle", { cx: 0, cy: 0, r: raio(tau), class: "anel-tau" }, svg);
    elSvg("text", { x: raio(tau) * 0.72 + 0.02, y: raio(tau) * 0.72 + 0.05, class: "tau-rotulo" }, svg).textContent = "τ";
  }

  const porNome = Object.fromEntries(pontos.map((p) => [p.serie, p]));
  for (const [a, b] of arestas) {
    const [x1, y1] = xy(porNome[a]);
    const [x2, y2] = xy(porNome[b]);
    elSvg("line", { x1, y1, x2, y2, class: "aresta-viz" }, svg);
  }
  for (const p of pontos.filter((q) => q.vizinho)) {
    const [x, y] = xy(p);
    elSvg("line", { x1: 0, y1: 0, x2: x, y2: y, class: "aresta-centro" }, svg);
  }

  // outros primeiro, vizinhos por cima
  const ordem = [...pontos].sort((a, b) => a.vizinho - b.vizinho);
  const etiqueta = $("etiqueta-mapa");
  for (const p of ordem) {
    const [x, y] = xy(p);
    const classe = p.vizinho ? "no-vizinho" : p.origem === "NAB" ? "no-nab" : "no-ucr";
    const no = elSvg("circle", { cx: x, cy: y, r: p.vizinho ? 0.022 : 0.012, class: classe }, svg);
    no.addEventListener("pointerenter", () => {
      etiqueta.textContent = `${p.serie.replace("__", " / ")} · ${p.origem} · d = ${fmt2.format(p.distancia)}`;
      etiqueta.hidden = false;
    });
    no.addEventListener("pointerleave", () => { etiqueta.hidden = true; });
  }
  elSvg("circle", { cx: 0, cy: 0, r: 0.032, class: "no-centro" }, svg);

  const viz = pontos.filter((p) => p.vizinho).map((p) => p.distancia);
  $("meta-mapa").textContent =
    `${fmt.format(pontos.length)} séries da base · vizinho mais próximo a ${fmt2.format(Math.min(...viz))}` +
    (tau != null ? ` · τ = ${fmt2.format(tau)} · ${recurso.longe_da_base ? "fora do limiar: série longe da base" : "dentro do limiar"}` : "");
  $("janela-mapa").showModal();
}

/* =====================================================================
   modo apresentação e teclado
   ===================================================================== */

function alternarApresentacao(ligar = !document.body.classList.contains("apresentacao")) {
  if (ligar && !estado.temSerie) {
    mostrarErro("Carregue uma série antes de entrar no modo apresentação.");
    return;
  }
  document.body.classList.toggle("apresentacao", ligar);
  $("apresentar").setAttribute("aria-pressed", String(ligar));
  window.scrollTo({ top: 0, behavior: SEM_MOVIMENTO.matches ? "auto" : "smooth" });
  requestAnimationFrame(moverRealce);  // o gráfico se ajusta pelo ResizeObserver
}

function navegarMetodos(direcao) {
  const itens = [...document.querySelectorAll(".item:not(.esqueleto)")];
  if (!itens.length) return;
  const atual = itens.findIndex((li) => li.dataset.chave === estado.ativo);
  const proximo = atual === -1 ? 0 : Math.max(0, Math.min(itens.length - 1, atual + direcao));
  const li = itens[proximo];
  const [metodo, forma] = li.dataset.chave.split("|");
  const rec = estado.recomendacao.recomendacoes.find((r) => r.metodo === metodo && r.forma === forma);
  li.focus({ preventScroll: true });
  li.scrollIntoView({ block: "nearest", behavior: SEM_MOVIMENTO.matches ? "auto" : "smooth" });
  detectar(rec);
}

document.addEventListener("keydown", (e) => {
  if (e.target.closest("select, input, textarea") || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "p" || e.key === "P") {
    alternarApresentacao();
  } else if (e.key === "Escape" && document.body.classList.contains("apresentacao")) {
    alternarApresentacao(false);
  } else if ((e.key === "ArrowDown" || e.key === "ArrowUp") && estado.recomendacao) {
    e.preventDefault();
    navegarMetodos(e.key === "ArrowDown" ? 1 : -1);
  }
});

/* =====================================================================
   eventos
   ===================================================================== */

$("arquivo").addEventListener("change", (e) => {
  abrirArquivo(e.target.files[0]);
  e.target.value = "";  // permite reenviar o mesmo arquivo
});
// soltar o CSV em qualquer lugar da página
let arrastos = 0;
const temArquivo = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
document.addEventListener("dragenter", (e) => {
  if (!temArquivo(e)) return;
  e.preventDefault();
  arrastos += 1;
  document.body.classList.add("arrastando");
});
document.addEventListener("dragover", (e) => { if (temArquivo(e)) e.preventDefault(); });
document.addEventListener("dragleave", () => {
  arrastos = Math.max(0, arrastos - 1);
  if (!arrastos) document.body.classList.remove("arrastando");
});
document.addEventListener("drop", (e) => {
  if (!temArquivo(e)) return;
  e.preventDefault();
  arrastos = 0;
  document.body.classList.remove("arrastando");
  abrirArquivo(e.dataTransfer.files[0]);
});

$("exemplos").addEventListener("change", (e) => abrirExemplo(e.target.value));
$("exemplos-inicio").addEventListener("change", (e) => {
  $("exemplos").value = e.target.value;
  abrirExemplo(e.target.value);
});
$("coluna").addEventListener("change", (e) =>
  definirSerie(estado.colunas[e.target.value], `${estado.arquivo} · ${e.target.value}`));
$("excluir").addEventListener("change", () => {
  guardarAlarmesAntigos();
  estado.ativo = null;
  $("meta-deteccao").textContent = "Clique num método do ranking para rodá-lo nesta série.";
  $("resumo-deteccao").textContent = "";
  recomendar();
});
$("forcar-vizinhos").addEventListener("change", () => {
  guardarAlarmesAntigos();
  estado.ativo = null;
  $("meta-deteccao").textContent = "Clique num método do ranking para rodá-lo nesta série.";
  $("resumo-deteccao").textContent = "";
  recomendar();
});
$("abrir-mapa").addEventListener("click", abrirMapa);
$("fechar-mapa").addEventListener("click", () => $("janela-mapa").close());
$("janela-mapa").addEventListener("click", (e) => { if (e.target === e.currentTarget) e.currentTarget.close(); });
$("mostrar-todos").addEventListener("click", () => {
  estado.todos = !estado.todos;
  renderizarRecomendacoes();
});
$("apresentar").addEventListener("click", () => alternarApresentacao());

const canvas = $("grafico");
canvas.addEventListener("pointermove", atualizarMira);
canvas.addEventListener("pointerdown", atualizarMira);
canvas.addEventListener("pointerleave", esconderMira);

// recalcula o traçado sempre que o canvas muda de tamanho (janela, rotação do
// celular, modo apresentação, barra de rolagem)
new ResizeObserver(() => {
  if (!estado.valores) return;
  prepararTracado();
  pedirQuadro();
}).observe(canvas);
window.addEventListener("resize", () => requestAnimationFrame(moverRealce));

iniciar();
