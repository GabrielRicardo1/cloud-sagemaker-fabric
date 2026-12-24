// Page language: PT-BR by default, EN only when chosen (stored in localStorage "lang").
// Texts live in i18n/pt-BR.js and i18n/en.js, loaded before this file.
// In the HTML: data-i18n="key" (text), data-i18n-html="key" (with markup) and
// data-i18n-attr="alt:key; aria-label:other" (attributes).
(function () {
  const DICTIONARIES = window.I18N || {};
  const DEFAULT = 'pt-BR';
  const LOCALES = { 'pt-BR': 'pt-BR', en: 'en-US' };
  const root = document.documentElement;
  const listeners = [];

  function readChoice() {
    try {
      const v = localStorage.getItem('lang');
      return v in LOCALES ? v : DEFAULT;
    } catch (e) {
      return DEFAULT;
    }
  }

  let lang = readChoice();

  function t(key, vars) {
    const dict = DICTIONARIES[lang] || {};
    let text = key in dict ? dict[key] : (DICTIONARIES[DEFAULT] || {})[key];
    if (text === undefined) return key;
    if (vars) text = text.replace(/\{(\w+)\}/g, (m, k) => (k in vars ? vars[k] : m));
    return text;
  }

  function apply(base) {
    const r = base || document;
    r.querySelectorAll('[data-i18n]').forEach((el) => { el.textContent = t(el.dataset.i18n); });
    r.querySelectorAll('[data-i18n-html]').forEach((el) => { el.innerHTML = t(el.dataset.i18nHtml); });
    r.querySelectorAll('[data-i18n-attr]').forEach((el) => {
      el.dataset.i18nAttr.split(';').forEach((pair) => {
        const [attr, key] = pair.split(':').map((s) => s.trim());
        if (attr && key) el.setAttribute(attr, t(key));
      });
    });
    document.querySelectorAll('[data-lang]').forEach((b) => {
      b.setAttribute('aria-pressed', String(b.dataset.lang === lang));
    });
  }

  function set(next) {
    if (!(next in LOCALES) || next === lang) return;
    lang = next;
    try { localStorage.setItem('lang', next); } catch (e) { /* private mode: this page only */ }
    root.lang = next;
    apply();
    listeners.forEach((fn) => fn(next));
  }

  const locale = () => LOCALES[lang];

  window.i18n = {
    t,
    apply,
    set,
    lang: () => lang,
    locale,
    onChange: (fn) => listeners.push(fn),
    number: (x, options) => new Intl.NumberFormat(locale(), options).format(x),
    date: (d, options) => new Intl.DateTimeFormat(locale(), options).format(d),
  };

  document.addEventListener('click', (e) => {
    const button = e.target.closest('[data-lang]');
    if (button) set(button.dataset.lang);
  });

  root.lang = lang;
  apply();
  root.classList.remove('i18n-pending');
})();
