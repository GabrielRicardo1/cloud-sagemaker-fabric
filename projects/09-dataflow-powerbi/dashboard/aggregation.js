// Same math as measures() and group_by() in sales_flow.py, over the rows from dashboard_data():
// [category, store, region, product, quantity, value], the first four as indexes into the lists.
(function (root) {
  const COL = { Categoria: 0, Loja: 1, Regiao: 2, Produto: 3 };
  const QTY = 4;
  const VALUE = 5;

  // filters: { Column: [indexes] }; an empty list does not filter. `ignore` drops the filter on the axis itself.
  function filterRows(rows, filters, ignore) {
    const active = Object.entries(filters || {}).filter(([c, v]) => c !== ignore && v && v.length);
    return rows.filter((r) => active.every(([c, v]) => v.includes(r[COL[c]])));
  }

  function measures(rows) {
    let quantity = 0;
    let value = 0;
    for (const r of rows) { quantity += r[QTY]; value += r[VALUE]; }
    const sales = rows.length;
    return {
      quantity,
      value,
      sales,
      avg_unit_price: quantity ? value / quantity : null,
      avg_sale_value: sales ? value / sales : null,
    };
  }

  // One entry per value present in the column, from the largest value to the smallest, with share and dense rank.
  function groupBy(rows, by, filters) {
    const base = filterRows(rows, filters, by);
    const groups = new Map();
    for (const r of base) {
      const k = r[COL[by]];
      if (!groups.has(k)) groups.set(k, []);
      groups.get(k).push(r);
    }
    const out = [...groups].map(([key, rs]) => ({ key, ...measures(rs) }));
    const total = out.reduce((s, g) => s + g.value, 0);
    out.sort((a, b) => b.value - a.value || a.key - b.key);
    let position = 0;
    let previous = null;
    for (const g of out) {
      g.avg_unit_price = g.value / g.quantity;
      g.value_share = total ? g.value / total : null;
      if (g.value !== previous) { position += 1; previous = g.value; }
      g.rank = position;
    }
    return out;
  }

  const api = { filterRows, measures, groupBy, COL, QTY, VALUE };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.Aggregation = api;
})(this);
