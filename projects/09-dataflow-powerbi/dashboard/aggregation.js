// Mesmas contas de medidas() e agrupar() em fluxo_vendas.py, sobre as linhas de dados_painel():
// [categoria, loja, regiao, produto, quantidade, valor], os quatro primeiros como índice nas listas.
(function (raiz) {
  const COL = { Categoria: 0, Loja: 1, Regiao: 2, Produto: 3 };
  const QTD = 4;
  const VALOR = 5;

  // filtros: { Coluna: [índices] }; lista vazia não filtra. `ignorar` tira o filtro do próprio eixo.
  function filtrar(linhas, filtros, ignorar) {
    const ativos = Object.entries(filtros || {}).filter(([c, v]) => c !== ignorar && v && v.length);
    return linhas.filter((l) => ativos.every(([c, v]) => v.includes(l[COL[c]])));
  }

  function medidas(linhas) {
    let quantidade = 0;
    let valor = 0;
    for (const l of linhas) { quantidade += l[QTD]; valor += l[VALOR]; }
    const vendas = linhas.length;
    return {
      quantidade,
      valor,
      vendas,
      preco_medio_unidade: quantidade ? valor / quantidade : null,
      valor_medio_venda: vendas ? valor / vendas : null,
    };
  }

  // Uma entrada por valor presente da coluna, do maior valor para o menor, com % e ranking denso.
  function agrupar(linhas, por, filtros) {
    const base = filtrar(linhas, filtros, por);
    const grupos = new Map();
    for (const l of base) {
      const k = l[COL[por]];
      if (!grupos.has(k)) grupos.set(k, []);
      grupos.get(k).push(l);
    }
    const saida = [...grupos].map(([chave, ls]) => ({ chave, ...medidas(ls) }));
    const total = saida.reduce((s, g) => s + g.valor, 0);
    saida.sort((a, b) => b.valor - a.valor || a.chave - b.chave);
    let posicao = 0;
    let anterior = null;
    for (const g of saida) {
      g.preco_medio_unidade = g.valor / g.quantidade;
      g.pct_valor = total ? g.valor / total : null;
      if (g.valor !== anterior) { posicao += 1; anterior = g.valor; }
      g.ranking = posicao;
    }
    return saida;
  }

  const api = { filtrar, medidas, agrupar, COL, QTD, VALOR };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else raiz.Agregacao = api;
})(this);
