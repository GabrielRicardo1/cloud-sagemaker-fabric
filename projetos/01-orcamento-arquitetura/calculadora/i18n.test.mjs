// Checagem do i18n da calculadora: node --test projetos/01-orcamento-arquitetura/calculadora/
// Paridade de chaves, valores vazios, chaves do HTML e do JS, texto visível sem chave, números iguais
// nos dois idiomas, tradução de todo texto vindo dos dados e index.html gerado a partir do modelo atual.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const CONFIG = {
  // caminhos relativos a esta pasta
  dicionarios: ['i18n/pt-BR.js', 'i18n/en.js'],
  paginas: ['modelo.html'],
  scripts: [],
  // montadas no código com a unidade da AWS: t(`unidade.${u}`)
  chavesDinamicas: ['unidade.'],
  // textos que não se traduzem: nomes dos idiomas no seletor
  permitidos: ['PT-BR', 'EN', 'Português (Brasil)', 'English'],
  numerosDiferentes: [],
};

// ---- leitor de HTML mínimo, sem dependências
// textos e o trecho bruto de cada elemento (para comparar com data-i18n-html).
const VAZIOS = new Set(['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'source', 'track', 'wbr']);
const ENTIDADES = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: '\u00a0', '#39': "'" };

const decodificar = (s) => s.replace(/&(#\d+|#x[0-9a-f]+|[a-z]+);/gi, (m, e) => {
  if (e[0] === '#') return String.fromCodePoint(e[1] === 'x' ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10));
  return ENTIDADES[e] ?? m;
});
const normalizar = (s) => s.replace(/\s+/g, ' ').trim();

function lerAtributos(fonte) {
  const attrs = {};
  for (const m of fonte.matchAll(/([^\s=\/>]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+)))?/g)) {
    attrs[m[1].toLowerCase()] = decodificar(m[2] ?? m[3] ?? m[4] ?? '');
  }
  return attrs;
}

function analisar(html) {
  const raiz = { tag: '#raiz', attrs: {}, filhos: [], pai: null };
  const scripts = [];
  let atual = raiz;
  const re = /<!--[\s\S]*?-->|<!DOCTYPE[^>]*>|<(script|style)\b([^>]*)>([\s\S]*?)<\/\1\s*>|<\/([a-zA-Z][a-zA-Z0-9-]*)\s*>|<([a-zA-Z][a-zA-Z0-9-]*)((?:\s+[^\s=>\/]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+))?)*)\s*(\/?)>|([^<]+)|(<)/gi;
  let m;
  while ((m = re.exec(html))) {
    if (m[1]) {
      const el = { tag: m[1].toLowerCase(), attrs: lerAtributos(m[2]), filhos: [], pai: atual, bruto: m[3] };
      atual.filhos.push(el);
      if (el.tag === 'script') scripts.push(el);
    } else if (m[4]) {
      const tag = m[4].toLowerCase();
      let n = atual;
      while (n && n.tag !== tag) n = n.pai;
      if (n) { n.fim = m.index; n.bruto = html.slice(n.inicio, n.fim); atual = n.pai; }
    } else if (m[5]) {
      const el = { tag: m[5].toLowerCase(), attrs: lerAtributos(m[6]), filhos: [], pai: atual, inicio: re.lastIndex };
      atual.filhos.push(el);
      if (!VAZIOS.has(el.tag) && !m[7]) atual = el;
    } else if (m[8] || m[9]) {
      atual.filhos.push({ texto: decodificar(m[8] || m[9]), pai: atual });
    }
  }
  return { raiz, scripts };
}

function* percorrer(no) {
  for (const f of no.filhos || []) { yield f; if (f.filhos) yield* percorrer(f); }
}

const textoDe = (el) => normalizar([...percorrer(el)].filter((n) => 'texto' in n).map((n) => n.texto).join(''));

// "alt:chave; aria-label:outra" -> [["alt","chave"], ["aria-label","outra"]]
const paresAttr = (v) => v.split(';').map((p) => p.trim()).filter(Boolean).map((p) => p.split(':').map((x) => x.trim()));

// Números de um texto, com milhar e decimal de cada idioma e "mil"/"milhões" multiplicados.
function numeros(texto, idioma) {
  const escala = { mil: 1e3, thousand: 1e3, 'milhão': 1e6, 'milhões': 1e6, million: 1e6, 'bilhão': 1e9, 'bilhões': 1e9, billion: 1e9 };
  const re = idioma === 'en'
    ? /(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?:\s+(thousand|million|billion)\b)?/g
    : /(\d{1,3}(?:\.\d{3})+(?!\d)|\d+)([,.]\d+)?(?:\s+(mil|milhão|milhões|bilhão|bilhões)(?![a-zà-ú]))?/gi;
  const saida = [];
  // sem as tags (links com números na URL) e com "4.0" de versão lido como decimal nos dois idiomas
  for (const m of texto.replace(/<[^>]+>/g, ' ').matchAll(re)) {
    const inteiro = m[1].replace(idioma === 'en' ? /,/g : /\./g, '');
    const dec = m[2] ? '.' + m[2].slice(1) : '';
    let v = parseFloat(inteiro + dec);
    if (m[3]) v *= escala[m[3].toLowerCase()];
    saida.push(Math.round(v * 1e6) / 1e6);
  }
  return saida.sort((a, b) => a - b);
}

// ---- testes
const raiz = path.dirname(fileURLToPath(import.meta.url));
const ler = (rel) => fs.readFileSync(path.join(raiz, rel), 'utf8');

function carregarDicionarios() {
  const janela = {};
  for (const rel of CONFIG.dicionarios) vm.runInNewContext(ler(rel), { window: janela }, { filename: rel });
  return janela.I18N;
}

const DIC = carregarDicionarios();
const PT = DIC['pt-BR'];
const EN = DIC.en;
const paginas = CONFIG.paginas.map((rel) => ({ rel, ...analisar(ler(rel)) }));

function chavesDoHtml() {
  const usos = [];
  for (const { rel, raiz: r } of paginas) {
    for (const el of percorrer(r)) {
      if (!el.attrs) continue;
      if (el.attrs['data-i18n']) usos.push({ rel, chave: el.attrs['data-i18n'], valor: textoDe(el) });
      if (el.attrs['data-i18n-html']) usos.push({ rel, chave: el.attrs['data-i18n-html'], valor: normalizar(el.bruto) });
      if (el.attrs['data-i18n-attr']) {
        for (const [a, chave] of paresAttr(el.attrs['data-i18n-attr'])) usos.push({ rel, chave, valor: el.attrs[a] ?? '' });
      }
    }
  }
  return usos;
}

function chavesDoJs() {
  const fontes = [...CONFIG.scripts.map(ler), ...paginas.flatMap((p) => p.scripts.map((s) => s.bruto))];
  const chaves = new Set();
  for (const f of fontes) for (const m of f.matchAll(/\bt\(\s*(['"`])([^'"`$]+)\1/g)) chaves.add(m[2]);
  return chaves;
}

test('os dois dicionários têm as mesmas chaves', () => {
  const pt = Object.keys(PT), en = Object.keys(EN);
  assert.deepEqual(pt.filter((k) => !(k in EN)), [], 'faltam em en');
  assert.deepEqual(en.filter((k) => !(k in PT)), [], 'faltam em pt-BR');
});

test('nenhum valor vazio', () => {
  for (const [nome, d] of Object.entries(DIC)) {
    for (const [k, v] of Object.entries(d)) assert.ok(typeof v === 'string' && v.trim(), `${nome}: ${k} vazio`);
  }
});

test('variáveis {x} iguais nos dois idiomas', () => {
  const vars = (s) => [...s.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort().join(',');
  for (const k of Object.keys(PT)) assert.equal(vars(EN[k] ?? ''), vars(PT[k]), k);
});

test('toda chave usada no HTML existe nos dois dicionários e o HTML é igual ao pt-BR', () => {
  for (const { rel, chave, valor } of chavesDoHtml()) {
    assert.ok(chave in PT, `${rel}: ${chave} não está em pt-BR`);
    assert.ok(chave in EN, `${rel}: ${chave} não está em en`);
    assert.equal(normalizar(valor), PT[chave], `${rel}: texto do HTML difere de pt-BR em ${chave}`);
  }
});

test('toda chave usada no JS existe nos dois dicionários', () => {
  for (const chave of chavesDoJs()) {
    assert.ok(chave in PT && chave in EN, `${chave} usada no JS e ausente de um dicionário`);
  }
});

test('nenhuma chave sobrando nos dicionários', () => {
  const usadas = new Set([...chavesDoHtml().map((u) => u.chave), ...chavesDoJs()]);
  const sobra = Object.keys(PT).filter((k) => !usadas.has(k) && !CONFIG.chavesDinamicas.some((p) => k.startsWith(p)));
  assert.deepEqual(sobra, []);
});

test('nenhum texto visível do HTML fora dos dicionários', () => {
  const soltos = [];
  const ignorado = (s) => CONFIG.permitidos.includes(s) || /^[\d\s.,:;%/×x+\-–()|]*$/.test(s);
  for (const { rel, raiz: r } of paginas) {
    for (const no of percorrer(r)) {
      if ('texto' in no) {
        const s = normalizar(no.texto);
        if (!s || ignorado(s)) continue;
        let p = no.pai, coberto = false;
        while (p) {
          if (['script', 'style'].includes(p.tag)) { coberto = true; break; }
          if (p.attrs && (p.attrs['data-i18n'] || p.attrs['data-i18n-html'] || 'data-i18n-js' in p.attrs)) { coberto = true; break; }
          p = p.pai;
        }
        if (!coberto) soltos.push(`${rel}: "${s}"`);
      } else if (no.attrs) {
        const traduzidos = new Set(no.attrs['data-i18n-attr'] ? paresAttr(no.attrs['data-i18n-attr']).map(([a]) => a) : []);
        for (const a of ['alt', 'title', 'aria-label', 'placeholder']) {
          const v = no.attrs[a];
          if (v && !traduzidos.has(a) && !('data-i18n-js' in no.attrs) && !ignorado(v) && !CONFIG.permitidos.includes(v)) soltos.push(`${rel}: ${a}="${v}"`);
        }
        if (no.tag === 'meta' && no.attrs.name === 'description' && !traduzidos.has('content')) soltos.push(`${rel}: meta description`);
      }
    }
  }
  assert.deepEqual(soltos, []);
});

test('os números do texto em pt-BR aparecem iguais em en', () => {
  for (const k of Object.keys(PT)) {
    if (CONFIG.numerosDiferentes.includes(k)) continue;
    assert.deepEqual(numeros(EN[k] ?? '', 'en'), numeros(PT[k], 'pt-BR'), `números diferentes em ${k}`);
  }
});

test('textos em inglês sem travessão nem emoji', () => {
  for (const [k, v] of Object.entries(EN)) {
    assert.ok(!/[\u2013\u2014]/.test(v), `travessão em ${k}`);
    assert.ok(!/\p{Extended_Pictographic}/u.test(v), `emoji em ${k}`);
  }
});

// ---- específicos da calculadora
const pai = path.join(raiz, '..');
const lerJson = (rel) => JSON.parse(fs.readFileSync(path.join(pai, rel), 'utf8'));

function textosDosDados() {
  const cen = lerJson('cenarios.json');
  const pre = lerJson('dados/precos_aws.json');
  const s = new Set(cen.camadas);
  for (const c of Object.values(cen.cenarios)) {
    [c.titulo, c.escala, c.contexto, c.unidade_negocio.rotulo].forEach((x) => s.add(x));
    for (const p of Object.values(c.parametros)) [p.rotulo, p.unidade, p.grupo].forEach((x) => s.add(x));
    for (const o of Object.values(c.opcoes || {})) { s.add(o.rotulo); Object.values(o.escolhas).forEach((x) => s.add(x)); }
    for (const l of c.linhas) { s.add(l.item); s.add(l.camada); }
  }
  Object.values(pre.regioes).forEach((x) => s.add(x));
  if (pre.cambio) s.add(pre.cambio.fonte);
  return { textos: s, unidades: new Set(Object.values(pre.itens).map((i) => i.unidade)) };
}

const DADOS_EN = (() => {
  const janela = {};
  vm.runInNewContext(ler('i18n/dados.en.js'), { window: janela }, { filename: 'dados.en.js' });
  return janela.I18N_DADOS.en;
})();

test('todo texto dos cenários e dos preços tem tradução, sem sobras', () => {
  const { textos } = textosDosDados();
  const faltam = [...textos].filter((s) => !(typeof DADOS_EN[s] === 'string' && DADOS_EN[s].trim()));
  assert.deepEqual(faltam, [], 'faltam em i18n/dados.en.js');
  assert.deepEqual(Object.keys(DADOS_EN).filter((s) => !textos.has(s)), [], 'sobram em i18n/dados.en.js');
  for (const [pt, en] of Object.entries(DADOS_EN)) {
    assert.deepEqual(numeros(en, 'en'), numeros(pt, 'pt-BR'), `números diferentes em "${pt.slice(0, 40)}"`);
    assert.ok(!/[\u2013\u2014]/.test(en), `travessão em "${en}"`);
  }
});

test('toda unidade da AWS nos preços tem chave ou é mostrada como está', () => {
  const { unidades } = textosDosDados();
  const semChave = [...unidades].filter((u) => !(`unidade.${u}` in PT));
  // sem chave, a página mostra a sigla da AWS (GB, por exemplo), igual nos dois idiomas
  assert.deepEqual(semChave.filter((u) => !/^[A-Z]{1,4}$/.test(u)), []);
  const sobra = Object.keys(PT).filter((k) => k.startsWith('unidade.') && !unidades.has(k.slice(8)));
  assert.deepEqual(sobra, []);
});

test('index.html foi gerado a partir do modelo.html atual (python gerar_calculadora.py)', () => {
  const semCr = (s) => s.replace(/\r\n/g, '\n');
  const modelo = semCr(ler('modelo.html'));
  const pagina = semCr(ler('index.html'));
  let pos = 0;
  for (const trecho of modelo.split(/\/\*__CUSTO_JS__\*\/|\/\*__PRECOS__\*\/null|\/\*__CENARIOS__\*\/null/)) {
    const achado = pagina.indexOf(trecho, pos);
    assert.ok(achado >= pos, `trecho do modelo ausente do index.html: ${trecho.slice(0, 60)}`);
    pos = achado + trecho.length;
  }
});
