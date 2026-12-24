// Idioma da página: PT-BR por padrão, EN só por escolha explícita (guardada em localStorage "lang").
// Os textos ficam em i18n/pt-BR.js e i18n/en.js, carregados antes deste arquivo.
// No HTML: data-i18n="chave" (texto), data-i18n-html="chave" (com marcação) e
// data-i18n-attr="alt:chave; aria-label:outra" (atributos).
(function () {
  const DICIONARIOS = window.I18N || {};
  const PADRAO = 'pt-BR';
  const LOCALES = { 'pt-BR': 'pt-BR', en: 'en-US' };
  const raiz = document.documentElement;
  const ouvintes = [];

  function lerEscolha() {
    try {
      const v = localStorage.getItem('lang');
      return v in LOCALES ? v : PADRAO;
    } catch (e) {
      return PADRAO;
    }
  }

  let idioma = lerEscolha();

  function t(chave, vars) {
    const dic = DICIONARIOS[idioma] || {};
    let texto = chave in dic ? dic[chave] : (DICIONARIOS[PADRAO] || {})[chave];
    if (texto === undefined) return chave;
    if (vars) texto = texto.replace(/\{(\w+)\}/g, (m, k) => (k in vars ? vars[k] : m));
    return texto;
  }

  function aplicar(base) {
    const r = base || document;
    r.querySelectorAll('[data-i18n]').forEach((el) => { el.textContent = t(el.dataset.i18n); });
    r.querySelectorAll('[data-i18n-html]').forEach((el) => { el.innerHTML = t(el.dataset.i18nHtml); });
    r.querySelectorAll('[data-i18n-attr]').forEach((el) => {
      el.dataset.i18nAttr.split(';').forEach((par) => {
        const [attr, chave] = par.split(':').map((s) => s.trim());
        if (attr && chave) el.setAttribute(attr, t(chave));
      });
    });
    document.querySelectorAll('[data-lang]').forEach((b) => {
      b.setAttribute('aria-pressed', String(b.dataset.lang === idioma));
    });
  }

  function definir(novo) {
    if (!(novo in LOCALES) || novo === idioma) return;
    idioma = novo;
    try { localStorage.setItem('lang', novo); } catch (e) { /* modo privado: vale só nesta página */ }
    raiz.lang = novo;
    aplicar();
    ouvintes.forEach((fn) => fn(novo));
  }

  const locale = () => LOCALES[idioma];

  window.i18n = {
    t,
    aplicar,
    definir,
    idioma: () => idioma,
    locale,
    aoMudar: (fn) => ouvintes.push(fn),
    numero: (x, opcoes) => new Intl.NumberFormat(locale(), opcoes).format(x),
    data: (d, opcoes) => new Intl.DateTimeFormat(locale(), opcoes).format(d),
  };

  document.addEventListener('click', (e) => {
    const botao = e.target.closest('[data-lang]');
    if (botao) definir(botao.dataset.lang);
  });

  raiz.lang = idioma;
  aplicar();
  raiz.classList.remove('i18n-pendente');
})();
