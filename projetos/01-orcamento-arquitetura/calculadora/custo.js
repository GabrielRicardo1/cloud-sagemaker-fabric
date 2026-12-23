// Mesma conta de orcamento.py, para a calculadora no navegador.
// test_orcamento.py roda este arquivo no Node e compara com o Python.
(function (raiz) {
  function custoFaixas(faixas, qtd) {
    let total = 0;
    for (const [ini, fim, preco] of faixas) {
      if (qtd <= ini) break;
      const topo = fim === null ? qtd : Math.min(qtd, fim);
      total += (topo - ini) * preco;
    }
    return total;
  }

  const produto = (v, nomes) => nomes.reduce((acc, n) => acc * v[n], 1);

  function valores(cen, ajustes) {
    const v = {};
    for (const [k, p] of Object.entries(cen.parametros)) v[k] = p.valor;
    for (const [k, o] of Object.entries(cen.opcoes || {})) v[k] = o.valor;
    Object.assign(v, ajustes || {});
    for (const [k, d] of Object.entries(cen.derivados || {})) v[k] = (d.fator ?? 1) * produto(v, d.qtd);
    return v;
  }

  function orcar(cen, precos, regiao, compromisso, ajustes) {
    const v = valores(cen, ajustes);
    const linhas = [];
    for (const ln of cen.linhas) {
      const quando = ln.quando || {};
      if (Object.keys(quando).some((k) => v[k] !== quando[k])) continue;
      const qtd = (ln.fator ?? 1) * produto(v, ln.qtd);
      const item = precos.itens[ln.preco];
      const p = item[regiao];
      let custo = NaN;
      if (p) {
        const plano = (p.savings_plan || {})[compromisso];
        custo = custoFaixas(plano !== undefined ? [[0, null, plano]] : p.faixas, qtd);
      }
      linhas.push({ servico: ln.servico, item: ln.item, camada: ln.camada, quantidade: qtd,
        unidade: item.unidade, custo, disponivel: !!p, sku: p ? p.sku : null });
    }
    const disponivel = linhas.every((l) => l.disponivel);
    const total = disponivel ? linhas.reduce((s, l) => s + l.custo, 0) : NaN;
    return { linhas, total, disponivel, valores: v };
  }

  const api = { custoFaixas, valores, orcar };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else raiz.Custo = api;
})(this);
