// Same math as budget.py, for the calculator in the browser.
// test_budget.py runs this file in Node and compares it with Python.
// The scenario and price objects keep the Portuguese schema of scenarios.json and aws_prices.json.
(function (root) {
  function tieredCost(tiers, qty) {
    let total = 0;
    for (const [start, end, price] of tiers) {
      if (qty <= start) break;
      const top = end === null ? qty : Math.min(qty, end);
      total += (top - start) * price;
    }
    return total;
  }

  const product = (v, names) => names.reduce((acc, n) => acc * v[n], 1);

  function assumptions(scen, overrides) {
    const v = {};
    for (const [k, p] of Object.entries(scen.parametros)) v[k] = p.valor;
    for (const [k, o] of Object.entries(scen.opcoes || {})) v[k] = o.valor;
    Object.assign(v, overrides || {});
    for (const [k, d] of Object.entries(scen.derivados || {})) v[k] = (d.fator ?? 1) * product(v, d.qtd);
    return v;
  }

  function estimate(scen, prices, region, commitment, overrides) {
    const v = assumptions(scen, overrides);
    const lines = [];
    for (const ln of scen.linhas) {
      const when = ln.quando || {};
      if (Object.keys(when).some((k) => v[k] !== when[k])) continue;
      const qty = (ln.fator ?? 1) * product(v, ln.qtd);
      const item = prices.itens[ln.preco];
      const p = item[region];
      let cost = NaN;
      if (p) {
        const plan = (p.savings_plan || {})[commitment];
        cost = tieredCost(plan !== undefined ? [[0, null, plan]] : p.faixas, qty);
      }
      lines.push({ service: ln.servico, item: ln.item, layer: ln.camada, quantity: qty,
        unit: item.unidade, cost, available: !!p, sku: p ? p.sku : null });
    }
    const available = lines.every((l) => l.available);
    const total = available ? lines.reduce((s, l) => s + l.cost, 0) : NaN;
    return { lines, total, available, values: v };
  }

  const api = { tieredCost, assumptions, estimate };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Cost = api;
})(this);
