// Consulta "Dados" do Dataflow Gen2 (editor avançado do Power Query).
// A planilha fica numa pasta da máquina onde roda o gateway de dados local;
// o caminho abaixo é o da máquina do gateway, não o do navegador.
// Os mesmos passos, na mesma ordem, estão em fluxo_vendas.py.
let
    Fonte = Excel.Workbook(File.Contents("C:\dataflow\Dados_Vendas.xlsx"), null, true),
    Aba = Fonte{[Item = "Dados", Kind = "Sheet"]}[Data],
    Cabecalho = Table.PromoteHeaders(Aba, [PromoteAllScalars = true]),
    Colunas = Table.SelectColumns(
        Cabecalho,
        {"Categoria", "Produto", "Loja", "Regiao", "Quantidade", "Valor Total"}
    ),
    Aparado = Table.TransformColumns(
        Colunas,
        {
            {"Categoria", Text.Trim, type text},
            {"Produto", Text.Trim, type text},
            {"Loja", Text.Trim, type text},
            {"Regiao", Text.Trim, type text}
        }
    ),
    Numeros = Table.TransformColumnTypes(
        Aparado,
        {{"Quantidade", type number}, {"Valor Total", type number}},
        "pt-BR"
    ),
    SemErros = Table.RemoveRowsWithErrors(Numeros, {"Quantidade", "Valor Total"}),
    Validas = Table.SelectRows(
        SemErros,
        each
            List.NonNullCount({[Categoria], [Produto], [Loja], [Regiao], [Quantidade], [Valor Total]}) = 6
            and [Categoria] <> "" and [Produto] <> "" and [Loja] <> "" and [Regiao] <> ""
            and [Quantidade] > 0
            and Number.Mod([Quantidade], 1) = 0
            and [Valor Total] > 0
    ),
    Tipos = Table.TransformColumnTypes(
        Validas,
        {{"Quantidade", Int64.Type}, {"Valor Total", Currency.Type}}
    ),
    PrecoUnitario = Table.AddColumn(
        Tipos,
        "Preco Unitario",
        each Number.Round([Valor Total] / [Quantidade], 4),
        Currency.Type
    )
in
    PrecoUnitario
