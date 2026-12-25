// Calculator i18n checks: node --test projects/01-architecture-budget/calculator/
// Key parity, empty values, keys used in the HTML and JS, visible text without a key, same numbers in
// both languages, a translation for every text that comes from the data, and index.html built from the
// current template.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const CONFIG = {
  // paths relative to this folder
  dictionaries: ['i18n/pt-BR.js', 'i18n/en.js'],
  pages: ['template.html'],
  scripts: [],
  // built in the code from the AWS unit: t(`unidade.${u}`)
  dynamicKeys: ['unidade.'],
  // text that is not translated: the language names in the switch and the GR monogram
  allowed: ['PT-BR', 'EN', 'Português (Brasil)', 'English', 'G', 'R'],
  differentNumbers: [],
};

// ---- minimal HTML reader, no dependencies:
// text nodes and the raw source of each element (to compare with data-i18n-html).
const VOID = new Set(['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'source', 'track', 'wbr']);
const ENTITIES = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: '\u00a0', '#39': "'" };

const decode = (s) => s.replace(/&(#\d+|#x[0-9a-f]+|[a-z]+);/gi, (m, e) => {
  if (e[0] === '#') return String.fromCodePoint(e[1] === 'x' ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10));
  return ENTITIES[e] ?? m;
});
const normalize = (s) => s.replace(/\s+/g, ' ').trim();

function readAttributes(source) {
  const attrs = {};
  for (const m of source.matchAll(/([^\s=\/>]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+)))?/g)) {
    attrs[m[1].toLowerCase()] = decode(m[2] ?? m[3] ?? m[4] ?? '');
  }
  return attrs;
}

function parse(html) {
  const root = { tag: '#root', attrs: {}, children: [], parent: null };
  const scripts = [];
  let current = root;
  const re = /<!--[\s\S]*?-->|<!DOCTYPE[^>]*>|<(script|style)\b([^>]*)>([\s\S]*?)<\/\1\s*>|<\/([a-zA-Z][a-zA-Z0-9-]*)\s*>|<([a-zA-Z][a-zA-Z0-9-]*)((?:\s+[^\s=>\/]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+))?)*)\s*(\/?)>|([^<]+)|(<)/gi;
  let m;
  while ((m = re.exec(html))) {
    if (m[1]) {
      const el = { tag: m[1].toLowerCase(), attrs: readAttributes(m[2]), children: [], parent: current, raw: m[3] };
      current.children.push(el);
      if (el.tag === 'script') scripts.push(el);
    } else if (m[4]) {
      const tag = m[4].toLowerCase();
      let n = current;
      while (n && n.tag !== tag) n = n.parent;
      if (n) { n.end = m.index; n.raw = html.slice(n.start, n.end); current = n.parent; }
    } else if (m[5]) {
      const el = { tag: m[5].toLowerCase(), attrs: readAttributes(m[6]), children: [], parent: current, start: re.lastIndex };
      current.children.push(el);
      if (!VOID.has(el.tag) && !m[7]) current = el;
    } else if (m[8] || m[9]) {
      current.children.push({ text: decode(m[8] || m[9]), parent: current });
    }
  }
  return { root, scripts };
}

function* walk(node) {
  for (const c of node.children || []) { yield c; if (c.children) yield* walk(c); }
}

const textOf = (el) => normalize([...walk(el)].filter((n) => 'text' in n).map((n) => n.text).join(''));

// "alt:key; aria-label:other" -> [["alt","key"], ["aria-label","other"]]
const attrPairs = (v) => v.split(';').map((p) => p.trim()).filter(Boolean).map((p) => p.split(':').map((x) => x.trim()));

// Numbers in a text, with each language's thousands and decimal marks and "mil"/"million" multiplied out.
function numbers(text, lang) {
  const scale = { mil: 1e3, thousand: 1e3, 'milhão': 1e6, 'milhões': 1e6, million: 1e6, 'bilhão': 1e9, 'bilhões': 1e9, billion: 1e9 };
  const re = lang === 'en'
    ? /(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?:\s+(thousand|million|billion)\b)?/g
    : /(\d{1,3}(?:\.\d{3})+(?!\d)|\d+)([,.]\d+)?(?:\s+(mil|milhão|milhões|bilhão|bilhões)(?![a-zà-ú]))?/gi;
  const out = [];
  // tags removed (links carry numbers in the URL); "4.0" read as a decimal in both languages
  for (const m of text.replace(/<[^>]+>/g, ' ').matchAll(re)) {
    const whole = m[1].replace(lang === 'en' ? /,/g : /\./g, '');
    const dec = m[2] ? '.' + m[2].slice(1) : '';
    let v = parseFloat(whole + dec);
    if (m[3]) v *= scale[m[3].toLowerCase()];
    out.push(Math.round(v * 1e6) / 1e6);
  }
  return out.sort((a, b) => a - b);
}

// ---- tests
const here = path.dirname(fileURLToPath(import.meta.url));
const read = (rel) => fs.readFileSync(path.join(here, rel), 'utf8');

function loadDictionaries() {
  const win = {};
  for (const rel of CONFIG.dictionaries) vm.runInNewContext(read(rel), { window: win }, { filename: rel });
  return win.I18N;
}

const DICT = loadDictionaries();
const PT = DICT['pt-BR'];
const EN = DICT.en;
const pages = CONFIG.pages.map((rel) => ({ rel, ...parse(read(rel)) }));

function htmlKeys() {
  const uses = [];
  for (const { rel, root: r } of pages) {
    for (const el of walk(r)) {
      if (!el.attrs) continue;
      if (el.attrs['data-i18n']) uses.push({ rel, key: el.attrs['data-i18n'], value: textOf(el) });
      if (el.attrs['data-i18n-html']) uses.push({ rel, key: el.attrs['data-i18n-html'], value: normalize(el.raw) });
      if (el.attrs['data-i18n-attr']) {
        for (const [a, key] of attrPairs(el.attrs['data-i18n-attr'])) uses.push({ rel, key, value: el.attrs[a] ?? '' });
      }
    }
  }
  return uses;
}

function jsKeys() {
  const sources = [...CONFIG.scripts.map(read), ...pages.flatMap((p) => p.scripts.map((s) => s.raw))];
  const keys = new Set();
  for (const s of sources) for (const m of s.matchAll(/\bt\(\s*(['"`])([^'"`$]+)\1/g)) keys.add(m[2]);
  return keys;
}

test('both dictionaries have the same keys', () => {
  const pt = Object.keys(PT), en = Object.keys(EN);
  assert.deepEqual(pt.filter((k) => !(k in EN)), [], 'missing in en');
  assert.deepEqual(en.filter((k) => !(k in PT)), [], 'missing in pt-BR');
});

test('no empty values', () => {
  for (const [name, d] of Object.entries(DICT)) {
    for (const [k, v] of Object.entries(d)) assert.ok(typeof v === 'string' && v.trim(), `${name}: ${k} is empty`);
  }
});

test('same {placeholders} in both languages', () => {
  const vars = (s) => [...s.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort().join(',');
  for (const k of Object.keys(PT)) assert.equal(vars(EN[k] ?? ''), vars(PT[k]), k);
});

test('every key in the HTML exists in both dictionaries and the HTML text equals pt-BR', () => {
  for (const { rel, key, value } of htmlKeys()) {
    assert.ok(key in PT, `${rel}: ${key} not in pt-BR`);
    assert.ok(key in EN, `${rel}: ${key} not in en`);
    assert.equal(normalize(value), PT[key], `${rel}: HTML text differs from pt-BR in ${key}`);
  }
});

test('every key used in the JS exists in both dictionaries', () => {
  for (const key of jsKeys()) {
    assert.ok(key in PT && key in EN, `${key} used in the JS and missing from a dictionary`);
  }
});

test('no unused keys', () => {
  const used = new Set([...htmlKeys().map((u) => u.key), ...jsKeys()]);
  const left = Object.keys(PT).filter((k) => !used.has(k) && !CONFIG.dynamicKeys.some((p) => k.startsWith(p)));
  assert.deepEqual(left, []);
});

test('no visible HTML text outside the dictionaries', () => {
  const loose = [];
  const ignored = (s) => CONFIG.allowed.includes(s) || /^[\d\s.,:;%/×x+\-–()|]*$/.test(s);
  for (const { rel, root: r } of pages) {
    for (const node of walk(r)) {
      if ('text' in node) {
        const s = normalize(node.text);
        if (!s || ignored(s)) continue;
        let p = node.parent, covered = false;
        while (p) {
          if (['script', 'style'].includes(p.tag)) { covered = true; break; }
          if (p.attrs && (p.attrs['data-i18n'] || p.attrs['data-i18n-html'] || 'data-i18n-js' in p.attrs)) { covered = true; break; }
          p = p.parent;
        }
        if (!covered) loose.push(`${rel}: "${s}"`);
      } else if (node.attrs) {
        const translated = new Set(node.attrs['data-i18n-attr'] ? attrPairs(node.attrs['data-i18n-attr']).map(([a]) => a) : []);
        for (const a of ['alt', 'title', 'aria-label', 'placeholder']) {
          const v = node.attrs[a];
          if (v && !translated.has(a) && !('data-i18n-js' in node.attrs) && !ignored(v) && !CONFIG.allowed.includes(v)) loose.push(`${rel}: ${a}="${v}"`);
        }
        if (node.tag === 'meta' && node.attrs.name === 'description' && !translated.has('content')) loose.push(`${rel}: meta description`);
      }
    }
  }
  assert.deepEqual(loose, []);
});

test('numbers in the pt-BR text appear unchanged in en', () => {
  for (const k of Object.keys(PT)) {
    if (CONFIG.differentNumbers.includes(k)) continue;
    assert.deepEqual(numbers(EN[k] ?? '', 'en'), numbers(PT[k], 'pt-BR'), `different numbers in ${k}`);
  }
});

test('no dashes or emoji in the English texts', () => {
  for (const [k, v] of Object.entries(EN)) {
    assert.ok(!/[\u2013\u2014]/.test(v), `dash in ${k}`);
    assert.ok(!/\p{Extended_Pictographic}/u.test(v), `emoji in ${k}`);
  }
});

// ---- calculator specifics
const parent = path.join(here, '..');
const readJson = (rel) => JSON.parse(fs.readFileSync(path.join(parent, rel), 'utf8'));

// scenarios.json and aws_prices.json keep their Portuguese schema (cenarios, rotulo, regioes...)
function dataTexts() {
  const scen = readJson('scenarios.json');
  const prices = readJson('data/aws_prices.json');
  const s = new Set(scen.camadas);
  for (const c of Object.values(scen.cenarios)) {
    [c.titulo, c.escala, c.contexto, c.unidade_negocio.rotulo].forEach((x) => s.add(x));
    for (const p of Object.values(c.parametros)) [p.rotulo, p.unidade, p.grupo].forEach((x) => s.add(x));
    for (const o of Object.values(c.opcoes || {})) { s.add(o.rotulo); Object.values(o.escolhas).forEach((x) => s.add(x)); }
    for (const l of c.linhas) { s.add(l.item); s.add(l.camada); }
  }
  Object.values(prices.regioes).forEach((x) => s.add(x));
  if (prices.cambio) s.add(prices.cambio.fonte);
  return { texts: s, units: new Set(Object.values(prices.itens).map((i) => i.unidade)) };
}

const DATA_EN = (() => {
  const win = {};
  vm.runInNewContext(read('i18n/data.en.js'), { window: win }, { filename: 'data.en.js' });
  return win.I18N_DATA.en;
})();

test('every text from the scenarios and the prices has a translation, with nothing left over', () => {
  const { texts } = dataTexts();
  const missing = [...texts].filter((s) => !(typeof DATA_EN[s] === 'string' && DATA_EN[s].trim()));
  assert.deepEqual(missing, [], 'missing in i18n/data.en.js');
  assert.deepEqual(Object.keys(DATA_EN).filter((s) => !texts.has(s)), [], 'left over in i18n/data.en.js');
  for (const [pt, en] of Object.entries(DATA_EN)) {
    assert.deepEqual(numbers(en, 'en'), numbers(pt, 'pt-BR'), `different numbers in "${pt.slice(0, 40)}"`);
    assert.ok(!/[\u2013\u2014]/.test(en), `dash in "${en}"`);
  }
});

test('every AWS unit in the prices has a key or is shown as is', () => {
  const { units } = dataTexts();
  const noKey = [...units].filter((u) => !(`unidade.${u}` in PT));
  // with no key, the page shows the AWS abbreviation (GB, for example), the same in both languages
  assert.deepEqual(noKey.filter((u) => !/^[A-Z]{1,4}$/.test(u)), []);
  const left = Object.keys(PT).filter((k) => k.startsWith('unidade.') && !units.has(k.slice(8)));
  assert.deepEqual(left, []);
});

test('index.html was built from the current template.html (python build_calculator.py)', () => {
  const noCr = (s) => s.replace(/\r\n/g, '\n');
  const template = noCr(read('template.html'));
  const page = noCr(read('index.html'));
  let pos = 0;
  for (const piece of template.split(/\/\*__COST_JS__\*\/|\/\*__PRICES__\*\/null|\/\*__SCENARIOS__\*\/null/)) {
    const found = page.indexOf(piece, pos);
    assert.ok(found >= pos, `template piece missing from index.html: ${piece.slice(0, 60)}`);
    pos = found + piece.length;
  }
});
